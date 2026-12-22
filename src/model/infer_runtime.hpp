// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "backend/device_backend.hpp"
#include <config.hpp>
#include "memory/inference_memory_manager.hpp"
#include "memory/precision_policy.hpp"
#include "ops.hpp"
#include <tokenizer.hpp>
#include "algo/transformer.hpp"
#include "composition/model_algo_factory.hpp"
#include "next_token_logits.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class HookPluginHost;
struct HookPluginOptions;

// The model built for inference: backend, tokenizer, memory and Transformer
// (no gradient store), for the commands that run prompts through it.
struct InferRuntime {
  Config cfg;
  std::unique_ptr<DeviceBackend> backend;
  // Dtypes of every tensor the memory manager lays out.
  const PrecisionPolicy precision;
  std::unique_ptr<Tokenizer> tokenizer;
  // Model algorithm choices; memory and model are built with it.
  ModelAlgoFactory algo;
  std::unique_ptr<InferenceMemoryManager> memory_manager;
  const Ops ops;
  std::unique_ptr<Transformer> model;

  // The forward-hook plugin (docs/HOOKS.md), the model's observer; null
  // without --hooks.
  std::unique_ptr<HookPluginHost> hooks;

  // hook_options: load that plugin and attach it to the model.
  explicit InferRuntime(const Config &base_cfg,
                        const HookPluginOptions *hook_options = nullptr);
  ~InferRuntime();

  // A fresh next-token source for one prompt; with hooks, every forward
  // pass is reported to the plugin.
  std::unique_ptr<INextTokenLogits> next_token_logits();
  // The run completed: lets the plugin write its outputs (no-op without hooks).
  void finish_hooks();
};

void load_weights_or_throw(InferRuntime &rt);

std::vector<int32_t> prompt_ids(const Tokenizer &tokenizer,
                                const std::string &prompt);

uint32_t trained_context(const InferRuntime &rt);

std::string decode_token_safe(const Tokenizer &tokenizer, int32_t id);

// infer_batch line format: \n \r \t and \\ escaped, so one prompt or one
// continuation is one line.
std::string unescape_line(const std::string &v);

std::string escape_line(const std::string &v);
