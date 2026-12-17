// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "capture_mode.hpp"

#include "capture_writer.hpp"
#include "checkpoint_files.hpp"
#include "hook_spec.hpp"
#include "infer_runtime.hpp"
#include "interp_events.hpp"
#include "next_token_logits.hpp"
#include "residual_hooks.hpp"
#include <litnicelm_utils/log.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::string> read_prompts(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("capture: cannot read " + path);
  }
  std::vector<std::string> prompts;
  for (std::string line; std::getline(in, line);) {
    prompts.push_back(unescape_line(line));
  }
  return prompts;
}

std::optional<OverrideFile> load_overrides(const CaptureOptions &options,
                                           const Config &cfg, size_t n_prompts) {
  if (options.override_file.empty()) {
    return std::nullopt;
  }
  OverrideFile file =
      OverrideFile::load(options.override_file, cfg.model.d_model,
                         static_cast<int>(cfg.model.n_layers));
  for (const OverrideEntry &e : file.entries()) {
    if (e.prompt != OverrideEntry::kAllPrompts &&
        e.prompt >= static_cast<int64_t>(n_prompts)) {
      throw std::runtime_error("capture: override for prompt " +
                               std::to_string(e.prompt) + ", but " +
                               options.prompts_file + " has " +
                               std::to_string(n_prompts) + " prompts");
    }
  }
  return file;
}

// The k most likely next tokens (ties: lower id first), with softmax
// probabilities over the whole vocabulary.
std::vector<TopToken> top_k_tokens(const std::vector<float> &logits, uint32_t k,
                                   const Tokenizer &tokenizer) {
  std::vector<int32_t> order(logits.size());
  std::iota(order.begin(), order.end(), 0);
  const size_t n = std::min<size_t>(k, order.size());
  std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n),
                    order.end(), [&](int32_t a, int32_t b) {
                      const float la = logits[static_cast<size_t>(a)];
                      const float lb = logits[static_cast<size_t>(b)];
                      return la != lb ? la > lb : a < b;
                    });
  const float max_logit = *std::max_element(logits.begin(), logits.end());
  double sum = 0.0;
  for (const float l : logits) {
    sum += std::exp(static_cast<double>(l - max_logit));
  }
  std::vector<TopToken> out;
  for (size_t i = 0; i < n; ++i) {
    const int32_t id = order[i];
    const float l = logits[static_cast<size_t>(id)];
    out.push_back({id, decode_token_safe(tokenizer, id), l,
                   std::exp(static_cast<double>(l - max_logit)) / sum});
  }
  return out;
}

HashedFile hashed(const std::string &path) {
  return {path, checkpoint_files::sha256(path)};
}

CaptureManifest build_manifest(const InferRuntime &rt, const CaptureOptions &options,
                               const std::vector<int> &points,
                               const std::vector<int64_t> &positions,
                               const std::optional<OverrideFile> &overrides) {
  CaptureManifest m;
  m.layers = points;
  m.positions = positions;
  m.d_model = rt.cfg.model.d_model;
  m.n_layers = rt.cfg.model.n_layers;
  m.vocab_size = rt.cfg.model.vocab_size;
  m.position_encoding = rt.cfg.model_algo.position_encoding;
  m.precision = rt.cfg.precision == Precision::Bf16Mixed ? "bf16_mixed" : "fp32";
  m.config = hashed(options.config_path);
  m.checkpoint = hashed(rt.cfg.checkpoint.best);
  m.binary = hashed(std::filesystem::read_symlink("/proc/self/exe").string());
  if (!rt.cfg.backend.library.empty()) {
    m.backend_plugin = hashed(rt.cfg.backend.library);
  }
  if (overrides) {
    m.override_file = hashed(options.override_file);
    m.override_entries = overrides->entries().size();
  }
  m.prompts_file = options.prompts_file;
  return m;
}

} // namespace

int run_capture_mode(const Config &cfg, const CaptureOptions &options) {
  const std::vector<std::string> prompts = read_prompts(options.prompts_file);
  Config run_cfg = cfg;
  if (!options.checkpoint.empty()) {
    run_cfg.checkpoint.best = options.checkpoint;
  }
  InferRuntime rt(run_cfg);
  load_weights_or_throw(rt);

  const std::vector<int> points = hook_spec::parse_points(
      options.layers, static_cast<int>(rt.cfg.model.n_layers));
  const std::vector<int64_t> positions = hook_spec::parse_positions(options.positions);
  const std::optional<OverrideFile> overrides =
      load_overrides(options, rt.cfg, prompts.size());
  CaptureWriter writer(options.out_dir);
  ResidualHooks hooks(*rt.backend, rt.ops, rt.cfg.model.d_model, points, positions,
                      overrides ? overrides->max_per_prompt(prompts.size()) : 0);
  FullWindowLogits logits(*rt.model, rt.memory_manager->tensor_store(), *rt.backend,
                          trained_context(rt));

  std::ostringstream start;
  start << "prompts=" << prompts.size() << " layers=" << options.layers
        << " positions=" << options.positions << " overrides="
        << (overrides ? overrides->entries().size() : 0) << " out=" << options.out_dir;
  logger().log(interp_events::kCaptureStart, start.str());
  const auto t0 = std::chrono::steady_clock::now();

  rt.model->set_forward_hooks(&hooks);
  for (size_t i = 0; i < prompts.size(); ++i) {
    const std::string what = "capture: prompt " + std::to_string(i);
    const std::vector<int32_t> ids = prompt_ids(*rt.tokenizer, prompts[i]);
    if (ids.size() > trained_context(rt)) {
      throw std::runtime_error(what + " has " + std::to_string(ids.size()) +
                               " tokens, over the trained context of " +
                               std::to_string(trained_context(rt)));
    }
    hooks.begin_prompt(static_cast<int64_t>(ids.size()),
                       overrides ? overrides->for_prompt(i)
                                 : std::vector<const OverrideEntry *>{},
                       what);
    const std::vector<float> row = logits.next_logits(ids);
    writer.add_prompt(hooks.read_capture(),
                      {ids, hooks.resolved_positions(),
                       top_k_tokens(row, options.logits_top_k, *rt.tokenizer)});
  }
  rt.model->set_forward_hooks(nullptr);
  writer.finish(build_manifest(rt, options, points, positions, overrides));

  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::ostringstream end;
  end << std::fixed << std::setprecision(3) << "prompts=" << prompts.size()
      << " seconds=" << secs;
  logger().log(interp_events::kCaptureEnd, end.str());
  return 0;
}
