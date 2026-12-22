// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "hook_plugin_host.hpp"

#include "backend/device_backend.hpp"
#include "checkpoint_files.hpp"
#include "infer_runtime.hpp"
#include "memory/precision_policy.hpp"
#include "memory/tensor_store.hpp"
#include "yaml_parser.hpp"
#include <litnicelm_utils/log.hpp>

#include <dlfcn.h>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <utility>

namespace {

constexpr uint32_t kErrLen = 1024;

inline constexpr EventDef kHooksLoaded{"hooks.loaded", EventType::Info,
                                       "[Hooks] loaded"};


// How gateway errors name the backend: its library file, or the built-in CPU.
std::string backend_name(const Config &cfg) {
  return cfg.backend.library.empty()
             ? std::string("built-in cpu")
             : std::filesystem::path(cfg.backend.library).filename().string();
}

std::string sha256_or_empty(const std::string &path) {
  return path.empty() ? std::string() : checkpoint_files::sha256(path);
}

} // namespace

HookPluginHost::HookPluginHost(InferRuntime &rt, const HookPluginOptions &options)
    : tensor_store_(rt.memory_manager->tensor_store()), library_(options.library) {
  const std::vector<std::pair<std::string, std::string>> entries =
      read_options(options.config_file);
  build_context(rt, options);
  load(options.library);

  gateway_ = std::make_unique<CoreGateway>(*rt.backend, backend_name(rt.cfg));
  std::vector<HooksOption> plugin_options;
  plugin_options.reserve(entries.size());
  for (const auto &[key, value] : entries) {
    plugin_options.push_back(HooksOption{key.c_str(), value.c_str()});
  }
  char err[kErrLen] = {};
  instance_ = api_->create(&context_, gateway_->c_api(), plugin_options.data(),
                           static_cast<uint32_t>(plugin_options.size()), err,
                           kErrLen);
  if (instance_ == nullptr) {
    throw std::runtime_error("hooks plugin " + std::string(api_->name) + ": " +
                             (err[0] != '\0' ? err : "create failed"));
  }
  logger().log(kHooksLoaded, std::string(api_->name) + " from " + library_ +
                                 " (options " + options.config_file + ")");
}

HookPluginHost::~HookPluginHost() {
  if (instance_ != nullptr) {
    api_->destroy(instance_);
  }
  gateway_.reset();
  // handle_ closes the library as the last member to go.
}

void HookPluginHost::LibraryCloser::operator()(void *handle) const {
  if (handle != nullptr) {
    dlclose(handle);
  }
}

void HookPluginHost::load(const std::string &library) {
  if (!std::filesystem::exists(library)) {
    throw std::runtime_error("hooks: plugin not found: " + library);
  }
  handle_.reset(dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL));
  if (handle_ == nullptr) {
    const char *e = dlerror();
    throw std::runtime_error("hooks: failed to load " + library + ": " +
                             (e != nullptr ? e : "?"));
  }
  auto *get_api =
      reinterpret_cast<HooksGetApiFn>(dlsym(handle_.get(), "litnice_hooks_get_api"));
  if (get_api == nullptr) {
    throw std::runtime_error("hooks: " + library +
                             " does not export litnice_hooks_get_api");
  }
  api_ = get_api();
  if (api_ == nullptr || api_->abi_version != LITNICE_HOOKS_ABI_VERSION) {
    throw std::runtime_error(
        "hooks: ABI mismatch in " + library + " (expected " +
        std::to_string(LITNICE_HOOKS_ABI_VERSION) + ", got " +
        (api_ == nullptr ? std::string("none") : std::to_string(api_->abi_version)) +
        ")");
  }
  if (api_->create == nullptr || api_->on_pass_begin == nullptr ||
      api_->after_residual == nullptr || api_->on_pass_end == nullptr ||
      api_->finish == nullptr || api_->destroy == nullptr || api_->name == nullptr) {
    throw std::runtime_error("hooks: " + library + " has an incomplete API table");
  }
}

std::vector<std::pair<std::string, std::string>>
HookPluginHost::read_options(const std::string &config_file) const {
  if (!std::filesystem::exists(config_file)) {
    throw std::runtime_error("hooks: --hooks_config not found: " + config_file);
  }
  std::vector<std::pair<std::string, std::string>> out;
  std::set<std::string> seen;
  for (const YamlEntry &e : parse_yaml_file_flat(config_file)) {
    if (!seen.insert(e.key).second) {
      throw std::runtime_error("hooks: " + config_file + ":" +
                               std::to_string(e.lineno) + ": key " + e.key +
                               " given twice");
    }
    out.emplace_back(e.key, e.value);
  }
  return out;
}

void HookPluginHost::build_context(InferRuntime &rt,
                                   const HookPluginOptions &options) {
  const Config &cfg = rt.cfg;
  const char *root = std::getenv("LITNICELM_WORK_ROOT");
  const std::string binary =
      std::filesystem::read_symlink("/proc/self/exe").string();
  // Every string first, then the pointers: strings_ does not grow after this.
  strings_ = {cfg.precision == Precision::Bf16Mixed ? "bf16_mixed" : "fp32",
              cfg.model_algo.position_encoding,
              options.command,
              options.prompts_file,
              root != nullptr ? root : "",
              options.config_path,
              sha256_or_empty(options.config_path),
              cfg.checkpoint.best,
              sha256_or_empty(cfg.checkpoint.best),
              binary,
              sha256_or_empty(binary),
              cfg.backend.library,
              sha256_or_empty(cfg.backend.library),
              options.library,
              // load() refuses a missing library with its own message.
              std::filesystem::exists(options.library) ? sha256_or_empty(options.library)
                                                       : std::string()};
  const uint32_t vocab = cfg.model.vocab_size;
  vocab_.reserve(vocab);
  for (uint32_t id = 0; id < vocab; ++id) {
    vocab_.push_back(decode_token_safe(*rt.tokenizer, static_cast<int32_t>(id)));
  }
  for (const std::string &token : vocab_) {
    vocab_ptrs_.push_back(token.c_str());
  }

  context_.d_model = cfg.model.d_model;
  context_.n_layers = cfg.model.n_layers;
  context_.vocab_size = vocab;
  context_.trained_context = ::trained_context(rt);
  context_.activation_dtype =
      static_cast<uint32_t>(rt.precision.dtype(ItemType::Activation));
  context_.precision = strings_[0].c_str();
  context_.position_encoding = strings_[1].c_str();
  context_.command = strings_[2].c_str();
  context_.max_new = cfg.inference.max_new;
  context_.kv_cache = cfg.inference.kv_cache ? 1u : 0u;
  context_.prompts_file = strings_[3].c_str();
  context_.work_root = strings_[4].c_str();
  context_.config_path = strings_[5].c_str();
  context_.config_sha256 = strings_[6].c_str();
  context_.checkpoint_path = strings_[7].c_str();
  context_.checkpoint_sha256 = strings_[8].c_str();
  context_.binary_path = strings_[9].c_str();
  context_.binary_sha256 = strings_[10].c_str();
  context_.backend_path = strings_[11].c_str();
  context_.backend_sha256 = strings_[12].c_str();
  context_.vocab = vocab_ptrs_.data();
  context_.plugin_path = strings_[13].c_str();
  context_.plugin_sha256 = strings_[14].c_str();
  prompt_tokens_ = prompt_lengths(rt, options);
  context_.n_prompts = static_cast<uint32_t>(prompt_tokens_.size());
  context_.prompt_tokens = prompt_tokens_.data();
}

std::vector<uint32_t> HookPluginHost::prompt_lengths(const InferRuntime &rt,
                                                     const HookPluginOptions &options) const {
  std::vector<std::string> prompts;
  if (options.command == "infer_batch") {
    std::ifstream in(options.prompts_file, std::ios::binary);
    if (!in) {
      throw std::runtime_error("hooks: cannot read " + options.prompts_file);
    }
    // As run_infer_batch_mode reads them.
    for (std::string line; std::getline(in, line);) {
      prompts.push_back(unescape_line(line));
    }
  } else {
    prompts.push_back(rt.cfg.inference.prompt);
  }
  std::vector<uint32_t> out;
  out.reserve(prompts.size());
  for (const std::string &p : prompts) {
    out.push_back(static_cast<uint32_t>(prompt_ids(*rt.tokenizer, p).size()));
  }
  return out;
}

void HookPluginHost::check(int rc, const char *err, const char *call) const {
  if (rc != 0) {
    throw std::runtime_error("hooks plugin " + std::string(api_->name) + ": " +
                             (err[0] != '\0' ? std::string(err)
                                             : std::string(call) + " failed"));
  }
}

void HookPluginHost::begin_pass(uint32_t prompt_index, uint32_t pass,
                                const std::vector<int32_t> &ids) {
  char err[kErrLen] = {};
  check(api_->on_pass_begin(instance_, prompt_index, pass, ids.data(),
                            static_cast<uint32_t>(ids.size()), err, kErrLen),
        err, "on_pass_begin");
  in_pass_ = true;
}

void HookPluginHost::end_pass(const std::vector<float> &logits) {
  in_pass_ = false;
  char err[kErrLen] = {};
  check(api_->on_pass_end(instance_, logits.data(),
                          static_cast<uint32_t>(logits.size()), err, kErrLen),
        err, "on_pass_end");
}

void HookPluginHost::finish() {
  char err[kErrLen] = {};
  check(api_->finish(instance_, err, kErrLen), err, "finish");
}

void HookPluginHost::residual(int point, const TensorView &x) {
  char err[kErrLen] = {};
  check(api_->after_residual(instance_, point, &x, err, kErrLen), err,
        "after_residual");
}

void HookPluginHost::init_tensors_xy_ready(const TensorView &X, const TensorView &,
                                           const TensorView &) {
  if (!in_pass_) {
    return;
  }
  batch_ = X.dim(0);
  seq_ = X.dim(1);
  residual(0, X);
}

void HookPluginHost::on_layer_end(int layer_idx) {
  if (!in_pass_) {
    return;
  }
  // The buffer Transformer::forward gave block layer_idx as its output.
  residual(layer_idx + 1, tensor_store_.temp_layer_hidden(layer_idx, batch_, seq_));
}
