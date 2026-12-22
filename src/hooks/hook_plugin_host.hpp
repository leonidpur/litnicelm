// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "core_gateway.hpp"
#include "hook_plugin_options.hpp"
#include "hooks_plugin_api.h"
#include "training_observer.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class TensorStore;
class TensorView;
struct InferRuntime;

// The core side of a forward-hook plugin (docs/HOOKS.md): loads the .so,
// hands it a read-only context and a CoreGateway (its only way to the
// backend; include/litnice_core_gateway.h), and feeds it the
// residual stream. It is the model's observer during inference (attached by
// InferRuntime, the only place that builds one): point 0 comes from
// init_tensors_xy_ready, point l+1 from on_layer_end(l), read from
// tensor_store.temp_layer_hidden(l, B, S), the buffer Transformer::forward
// hands block l as its output. The pass bracket (ids, logits) comes from the
// runtime through HookedNextTokenLogits.
class HookPluginHost final : public ITrainingObserver {
public:
  // Throws std::runtime_error, naming the library, when it cannot be
  // loaded, lacks litnice_hooks_get_api, has another ABI version, or its
  // create() fails.
  HookPluginHost(InferRuntime &rt, const HookPluginOptions &options);
  ~HookPluginHost() override;
  HookPluginHost(const HookPluginHost &) = delete;
  HookPluginHost &operator=(const HookPluginHost &) = delete;

  // A new prompt begins: its index (0, 1, ...).
  uint32_t next_prompt_index() { return prompts_++; }
  uint32_t trained_context() const { return context_.trained_context; }

  void begin_pass(uint32_t prompt_index, uint32_t pass,
                  const std::vector<int32_t> &ids);
  void end_pass(const std::vector<float> &logits);
  // The run completed.
  void finish();

  void init_tensors_xy_ready(const TensorView &X, const TensorView &Y,
                             const TensorView &tok_emb) override;
  void on_layer_end(int layer_idx) override;

private:
  void load(const std::string &library);
  void build_context(InferRuntime &rt, const HookPluginOptions &options);
  // Each prompt's token count, tokenized as inference will: the --prompt of
  // infer, or every line of infer_batch's prompts file.
  std::vector<uint32_t> prompt_lengths(const InferRuntime &rt,
                                       const HookPluginOptions &options) const;
  std::vector<std::pair<std::string, std::string>>
  read_options(const std::string &config_file) const;
  void residual(int point, const TensorView &x);
  // Throws "hooks plugin <name>: <err>" when rc is nonzero.
  void check(int rc, const char *err, const char *call) const;

  TensorStore &tensor_store_;
  // Closes the library (dlclose).
  struct LibraryCloser {
    void operator()(void *handle) const;
  };

  std::string library_;
  // Declared before everything the plugin's code touches, so it is closed
  // last; as a member it is also closed when the constructor throws after
  // dlopen (a failing create(), a missing symbol, an ABI mismatch).
  std::unique_ptr<void, LibraryCloser> handle_;
  const HooksPluginApiV2 *api_ = nullptr;
  void *instance_ = nullptr;
  // The plugin's way to the backend; outlives the plugin instance (see the
  // destructor), so allocations the plugin left are freed after destroy().
  std::unique_ptr<CoreGateway> gateway_;
  HooksContextV2 context_{};
  // Storage behind context_'s strings.
  std::vector<std::string> strings_;
  std::vector<std::string> vocab_;
  std::vector<const char *> vocab_ptrs_;
  std::vector<uint32_t> prompt_tokens_;
  bool in_pass_ = false;
  int64_t batch_ = 0;
  int64_t seq_ = 0;
  uint32_t prompts_ = 0;
};
