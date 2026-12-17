// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <config.hpp>
#include "gradient_store.hpp"
#include "i_forward_hooks.hpp"
#include "position_encoding/i_position_encoding.hpp"
#include "composition/model_algo_config.hpp"
#include "composition/model_algo_factory.hpp"
#include "output_head/i_output_head.hpp"
#include "training_observer.hpp"
#include "ops.hpp"
#include "tensor_store.hpp"
#include "transformer_layer.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class TrainingDiagnosticsController;

// Decoder-only GPT-style transformer:
//
//  X = tok_embed(ids[B,S]); position_encoding.apply_to_input(X)
//  for l in layers: X = layer_l(X)
//  X = LN_f(X)
//  logits = X * lm_head_w            // [B, S, V]
//
// Notes:
// - This is "pure math": no CPU/GPU branching here.
// - Device-specific checks belong inside Ops / TensorStore.
// - Parameter names assumed from the named parameter layout:
//     tok_embedding  [V, D]
//     lnf_gamma      [1, D]
//     lnf_beta       [1, D]
//     lm_head_w      [D, V]
class Transformer {
public:
  // Creates its attention, FFN and position-encoding objects with algo.
  Transformer(const Config &cfg, const ModelAlgoFactory &algo,
              TensorStore &tensor_store, GradientStore *gradient_store,
              const Ops &ops);
  void set_observer(ITrainingObserver *observer);
  void set_diagnostics(TrainingDiagnosticsController *diagnostics);
  // Residual-stream hooks for inference (nullptr: off, the default).
  // Refused for a model built with a gradient store (training). While set,
  // forward() refuses first_position != 0 (KV-cache decode steps).
  void set_forward_hooks(IForwardHooks *hooks);

  // ids: [B, S] semantically. Inference may use batch size 1.
  // logits: [B, S, V]
  // last_hidden (optional): receives final normalized hidden [B, S, D].
  // first_position: absolute position of ids' first column; nonzero only for
  // a KV-cached decode step (inference.kv_cache), which then attends to the
  // positions cached by the calls before it.
  void forward(const TensorView &ids, TensorView &logits,
               TensorView *last_hidden = nullptr, int64_t first_position = 0);
  void backward(const TensorView &ids, const TensorView &dlogits,
                const RuntimeFlags::ProbeFlags &probe);

private:
  void check_contract() const;

  const Config &cfg_;
  // Declared before layers_, which hold references to it.
  std::unique_ptr<IPositionEncoding> positionEncoding_;
  TensorStore &tensorStore_;
  GradientStore *gradientStore_ = nullptr;
  const Ops &ops_;
  TrainingDiagnosticsController *diagnostics_ = nullptr;
  IForwardHooks *hooks_ = nullptr;
  std::unique_ptr<IOutputHead> outputHead_;

  std::vector<TransformerLayer> layers_;
  TensorView cache_x0_;
  ITrainingObserver *observer_ = &default_training_observer();
};
