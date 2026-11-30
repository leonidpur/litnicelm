// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <config.hpp>
#include "i_ffn.hpp"
#include "linear_params.hpp"
#include "model_algo_config.hpp"
#include "ops.hpp"
#include "tensor_store.hpp"
#include "training_observer.hpp"

class TrainingDiagnosticsController;

// out = gelu(x W1 + b1) W2 + b2, GELU in tanh form, with both biases and the
// GELU in the GEMM epilogues: training forward
// Ops::linear_forward_act_aux (a = gelu(h) in ffn.a, the pre-activation
// h = x W1 + b1 in ffn.h), backward Ops::linear_backward_input_act (dh =
// (dout W2^T) * gelu'(h), into ffn.da) and each layer's weight and bias
// gradients from one GEMM (Ops::linear_backward_params_accumulate).
// GELU' needs the pre-activation, so unlike FusedLinearFFN it keeps both h
// and a per layer. Inference keeps neither: a = gelu(x W1 + b1) goes into
// ffn.h. There is no separate gradient before the activation's, so of the
// diagnostics only bk_ffn_dh runs (on dh), not bk_ffn_da.
class FusedLinearGeluFFN final : public IFFN {
public:
  FusedLinearGeluFFN(int layer_index, const Config &cfg,
                     TensorStore &tensor_store, const FfnParams &params,
                     const Ops &ops, ModelRole role);
  void set_observer(ITrainingObserver *observer) override;
  void set_diagnostics(TrainingDiagnosticsController *diagnostics) override;

  void forward(const TensorView &x, TensorView &out) override;
  void backward(const TensorView &dout, TensorView &dx) override;

private:
  int idx_;
  const Config &cfg_;
  TensorStore &tensorStore_;
  FfnParams params_;
  const Ops &ops_;
  ModelRole role_;
  TrainingDiagnosticsController *diagnostics_ = nullptr;
  TensorView cache_x_;
  TensorView cache_h_;
  TensorView cache_a_;
  ITrainingObserver *observer_ = &default_training_observer();
};
