// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// The interp forward-hook plugin (docs/HOOKS.md): captures the residual
// stream at chosen points and positions of each prompt's full-prompt forward
// pass, with the next-token top-k logits, into a hook-run output directory
// (hook_run.json, hook_run.f32, vocab.json; format litnicelm-hook-run-v2).
//
// Options (--hooks_config, flat YAML):
//   out           output directory (required; must not exist or be empty)
//   layers        points, e.g. "all", "0-8", "0,2,4" (required)
//   positions     "all", or e.g. "0,3,-1" (required; -1 = last token)
//   logits_top_k  top logits recorded per prompt (default 10)
//   max_bytes     refuse a run whose data would exceed this (default 2GiB;
//                 an integer, optionally with KiB, MiB or GiB)
// Unknown keys are refused. The run must use --max_new 1: one forward pass
// per prompt. The data size is computed and logged before the first prompt.

#include "hooks_plugin_api.h"

#include "capture_writer.hpp"
#include "hook_spec.hpp"
#include "interp_events.hpp"
#include "residual_capture.hpp"
#include <litnicelm_utils/dtype.hpp>
#include <litnicelm_utils/plugin_log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <exception>
#include <iomanip>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string out;
  std::string layers;
  std::string positions;
  uint32_t logits_top_k = 10;
  uint64_t max_bytes = 2ull << 30;
  std::vector<std::pair<std::string, std::string>> given; // as passed, for the record
};

Options parse_options(const HooksOption *options, uint32_t n) {
  Options o;
  std::map<std::string, std::string> given;
  for (uint32_t i = 0; i < n; ++i) {
    given[options[i].key] = options[i].value;
    o.given.emplace_back(options[i].key, options[i].value);
  }
  for (const auto &[key, value] : given) {
    if (key == "out") {
      o.out = value;
    } else if (key == "layers") {
      o.layers = value;
    } else if (key == "positions") {
      o.positions = value;
    } else if (key == "logits_top_k") {
      char *end = nullptr;
      const long v = std::strtol(value.c_str(), &end, 10);
      if (value.empty() || *end != '\0' || v <= 0 || v > 1000000) {
        throw std::runtime_error("logits_top_k must be a positive integer, got " +
                                 value);
      }
      o.logits_top_k = static_cast<uint32_t>(v);
    } else if (key == "max_bytes") {
      o.max_bytes = hook_spec::parse_byte_size(value, "max_bytes");
    } else {
      throw std::runtime_error("unknown option " + key +
                               " (known: out, layers, positions, logits_top_k, max_bytes)");
    }
  }
  if (o.out.empty() || o.layers.empty() || o.positions.empty()) {
    throw std::runtime_error("options out, layers and positions are required");
  }
  return o;
}

// The k most likely next tokens (ties: lower id first), with softmax
// probabilities over the whole vocabulary.
std::vector<TopToken> top_k_tokens(const float *logits, uint32_t n_vocab, uint32_t k,
                                   const char *const *vocab) {
  std::vector<int32_t> order(n_vocab);
  std::iota(order.begin(), order.end(), 0);
  const size_t n = std::min<size_t>(k, order.size());
  std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n),
                    order.end(), [&](int32_t a, int32_t b) {
                      const float la = logits[a];
                      const float lb = logits[b];
                      return la != lb ? la > lb : a < b;
                    });
  const float max_logit = *std::max_element(logits, logits + n_vocab);
  double sum = 0.0;
  for (uint32_t i = 0; i < n_vocab; ++i) {
    sum += std::exp(static_cast<double>(logits[i] - max_logit));
  }
  std::vector<TopToken> out;
  for (size_t i = 0; i < n; ++i) {
    const int32_t id = order[i];
    out.push_back({id, vocab[id], logits[id],
                   std::exp(static_cast<double>(logits[id] - max_logit)) / sum});
  }
  return out;
}

// The current time as ISO-8601 UTC, to the second.
std::string utc_now() {
  const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm tm{};
  gmtime_r(&t, &tm);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return buf;
}

class InterpCapture {
public:
  InterpCapture(const HooksContextV2 &ctx, const LitniceCoreGatewayV1 &gateway,
                const Options &options)
      : ctx_(ctx), options_(options),
        points_(hook_spec::parse_points(options.layers,
                                        static_cast<int>(ctx.n_layers))),
        positions_(hook_spec::parse_positions(options.positions)),
        prompt_tokens_(ctx.prompt_tokens, ctx.prompt_tokens + ctx.n_prompts),
        started_utc_(utc_now()) {
    if (ctx.max_new != 1) {
      throw std::runtime_error("needs --max_new 1 (one forward pass per prompt), got " +
                               std::to_string(ctx.max_new));
    }
    // The data size, before anything is allocated or written.
    const hook_spec::CapturePlan plan =
        hook_spec::plan_capture(positions_, points_.size(), ctx.d_model, prompt_tokens_);
    const std::string size = std::to_string(plan.bytes) + " bytes (" +
                             std::to_string(plan.rows) + " rows x " +
                             std::to_string(points_.size()) + " points x d_model " +
                             std::to_string(ctx.d_model) + " x 4)";
    if (plan.bytes > options.max_bytes) {
      throw std::runtime_error("expected data " + size + " is over max_bytes " +
                               std::to_string(options.max_bytes) +
                               "; capture fewer points or positions, or raise max_bytes");
    }
    writer_ = std::make_unique<CaptureWriter>(options.out);
    capture_ = std::make_unique<ResidualCapture>(gateway, ctx.activation_dtype, ctx.d_model,
                                                 points_, positions_, plan.max_prompt_rows);
    plugin_log(interp_events::kCaptureStart,
               "layers=" + options.layers + " positions=" + options.positions +
                   " prompts=" + std::to_string(prompt_tokens_.size()) +
                   " expected data " + size + " out=" + options.out);
    t0_ = std::chrono::steady_clock::now();
  }

  void pass_begin(uint32_t prompt, uint32_t pass, const int32_t *ids, uint32_t n) {
    if (pass != 0) {
      return; // later generation steps: not captured
    }
    if (prompt != writer_->prompts()) {
      throw std::runtime_error("prompt " + std::to_string(prompt) + " out of order");
    }
    if (prompt >= prompt_tokens_.size() || n != prompt_tokens_[prompt]) {
      throw std::runtime_error(
          "prompt " + std::to_string(prompt) + " has " + std::to_string(n) +
          " tokens, not the planned " +
          (prompt < prompt_tokens_.size() ? std::to_string(prompt_tokens_[prompt])
                                          : std::string("none (more prompts than planned)")));
    }
    capture_->begin_prompt(n, "prompt " + std::to_string(prompt));
    ids_.assign(ids, ids + n);
    active_ = true;
  }

  void residual(int point, const TensorViewStruct &x) {
    if (active_) {
      capture_->after_residual(point, x);
    }
  }

  void pass_end(const float *logits, uint32_t n_vocab) {
    if (!active_) {
      return;
    }
    active_ = false;
    writer_->add_prompt(capture_->read(),
                        {ids_, capture_->resolved_positions(),
                         static_cast<int64_t>(ids_.size()) - 1,
                         top_k_tokens(logits, n_vocab, options_.logits_top_k,
                                      ctx_.vocab)});
  }

  void finish() {
    const size_t prompts = writer_->prompts();
    const double secs = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0_)
                            .count();
    writer_->finish(record(secs),
                    std::vector<std::string>(ctx_.vocab, ctx_.vocab + ctx_.vocab_size));
    std::ostringstream end;
    end << std::fixed << std::setprecision(3) << "prompts=" << prompts
        << " seconds=" << secs;
    plugin_log(interp_events::kCaptureEnd, end.str());
  }

private:
  HookRunRecord record(double seconds) const {
    HookRunRecord m;
    m.plugin = "interp";
    m.plugin_file = {ctx_.plugin_path, ctx_.plugin_sha256};
    m.command = ctx_.command;
    m.options = options_.given;
    m.started_utc = started_utc_;
    m.seconds = seconds;
    m.points = points_;
    m.positions = options_.positions;
    m.activation_dtype =
        ctx_.activation_dtype == static_cast<uint32_t>(DType::F32) ? "f32" : "bf16";
    m.d_model = ctx_.d_model;
    m.n_layers = ctx_.n_layers;
    m.vocab_size = ctx_.vocab_size;
    m.position_encoding = ctx_.position_encoding;
    m.precision = ctx_.precision;
    m.config = {ctx_.config_path, ctx_.config_sha256};
    m.checkpoint = {ctx_.checkpoint_path, ctx_.checkpoint_sha256};
    m.binary = {ctx_.binary_path, ctx_.binary_sha256};
    if (ctx_.backend_path[0] != '\0') {
      m.backend_plugin = HashedFile{ctx_.backend_path, ctx_.backend_sha256};
    }
    m.prompts_file = ctx_.prompts_file;
    return m;
  }

  const HooksContextV2 ctx_;
  const Options options_;
  const std::vector<int> points_;
  const hook_spec::PositionSpec positions_;
  const std::vector<uint32_t> prompt_tokens_;
  const std::string started_utc_;
  // capture_ before writer_ in destruction order does not matter; the
  // writer removes its partial directory unless finished.
  std::unique_ptr<CaptureWriter> writer_;
  std::unique_ptr<ResidualCapture> capture_;
  std::vector<int32_t> ids_;
  bool active_ = false;
  std::chrono::steady_clock::time_point t0_;
};

void set_err(char *err, uint32_t err_len, const char *msg) {
  if (err != nullptr && err_len > 0) {
    std::snprintf(err, err_len, "%s", msg);
  }
}

template <typename Fn> int guarded(char *err, uint32_t err_len, Fn &&fn) {
  try {
    fn();
    return 0;
  } catch (const std::exception &e) {
    set_err(err, err_len, e.what());
  } catch (...) {
    set_err(err, err_len, "unknown error");
  }
  return 1;
}

InterpCapture &self(void *instance) { return *static_cast<InterpCapture *>(instance); }

void *interp_create(const HooksContextV2 *context, const LitniceCoreGatewayV1 *gateway,
                    const HooksOption *options, uint32_t n_options, char *err,
                    uint32_t err_len) {
  InterpCapture *out = nullptr;
  guarded(err, err_len, [&] {
    out = new InterpCapture(*context, *gateway, parse_options(options, n_options));
  });
  return out;
}

int interp_pass_begin(void *instance, uint32_t prompt_index, uint32_t pass,
                      const int32_t *ids, uint32_t n_ids, char *err, uint32_t err_len) {
  return guarded(err, err_len,
                 [&] { self(instance).pass_begin(prompt_index, pass, ids, n_ids); });
}

int interp_after_residual(void *instance, int32_t point, const TensorViewStruct *x,
                          char *err, uint32_t err_len) {
  return guarded(err, err_len, [&] { self(instance).residual(point, *x); });
}

int interp_pass_end(void *instance, const float *logits, uint32_t n_vocab, char *err,
                    uint32_t err_len) {
  return guarded(err, err_len, [&] { self(instance).pass_end(logits, n_vocab); });
}

int interp_finish(void *instance, char *err, uint32_t err_len) {
  return guarded(err, err_len, [&] { self(instance).finish(); });
}

void interp_destroy(void *instance) {
  try {
    delete static_cast<InterpCapture *>(instance);
  } catch (...) {
  }
}

const HooksPluginApiV2 kApi = {
    LITNICE_HOOKS_ABI_VERSION, "interp",           interp_create,
    interp_pass_begin,         interp_after_residual, interp_pass_end,
    interp_finish,             interp_destroy,
};

} // namespace

extern "C" const HooksPluginApiV2 *litnice_hooks_get_api() { return &kApi; }
