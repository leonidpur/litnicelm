// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <config.hpp>
#include "ffn_base.hpp"
#include "linear_params.hpp"
#include "composition/model_algo_config.hpp"
#include "ops.hpp"
#include "tensor_store.hpp"

class TrainingDiagnosticsController;

// The transformer layer's feed-forward network,
//   out = act(x W1 + b1) W2 + b2,
// with act ReLU (Epilogue::Relu) or GELU in tanh form (Epilogue::GeluTanh),
// from Ops' linear ops only, as model_algo.ffn_linear chooses: gemm runs
// each as a GEMM + elementwise ops on every backend; fused_linear as the
// backend's fused linear ops (LinearImpl).
//
// Temp slices per layer: ffn.h and ffn.da; in training with GELU also ffn.a.
//   - ReLU: h = relu(x W1 + b1) in ffn.h. Its gradient needs only the sign of
//     the pre-activation, which the post-activation h keeps, so h is all
//     backward needs.
//   - GELU: GELU' needs the pre-activation (keep_pre), so training keeps
//     h = x W1 + b1 in ffn.h and a = gelu(h) in ffn.a. Inference keeps
//     neither: a goes into ffn.h.
//   - backward: dh = (dout W2^T) * act'(.) into ffn.da; each layer's weight
//     and bias gradients come from one Ops::linear_backward_params_accumulate.
// Diagnostics: bk_ffn_dW2, db2, dh, dW1, db1, dx.
class FeedForward final : public FfnBase {
public:
  FeedForward(int layer_index, const Config &cfg, TensorStore &tensor_store,
              const FfnParams &params, const Ops &ops, ModelRole role,
              Epilogue activation, LinearImpl linear);

  // x:   [B, S, D]
  // out: [B, S, D]
  void forward(const TensorView &x, TensorView &out) override;
  void backward(const TensorView &dout, TensorView &dx) override;

private:
  using Probe = void (TrainingDiagnosticsController::*)(int, const TensorView &) const;
  void diagnose(Probe probe, const TensorView &tensor) const;

  int idx_;
  const Config &cfg_;
  TensorStore &tensorStore_;
  FfnParams params_;
  const Ops &ops_;
  ModelRole role_;
  Epilogue activation_;
  LinearImpl linear_;  // model_algo.ffn_linear
  bool keep_pre_;  // GELU: backward needs the pre-activation h
  TensorView cache_x_;
  TensorView cache_h_;
  TensorView cache_a_;
};
