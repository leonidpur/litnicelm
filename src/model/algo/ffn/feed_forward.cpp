// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "feed_forward.hpp"
#include "tensor_contracts.hpp"
#include "training_diagnostics_controller.hpp"

#include <litnicelm_utils/checks.hpp>

FeedForward::FeedForward(int layer_index, const Config &cfg,
                         TensorStore &tensor_store, const FfnParams &params,
                         const Ops &ops, ModelRole role, Epilogue activation,
                         LinearImpl linear)
    : idx_(layer_index),
      cfg_(cfg),
      tensorStore_(tensor_store),
      params_(params),
      ops_(ops),
      role_(role),
      activation_(activation),
      linear_(linear),
      keep_pre_(activation == Epilogue::GeluTanh) {
  checker().check(CheckKind::Contract,
                  activation_ == Epilogue::Relu ||
                      activation_ == Epilogue::GeluTanh,
                  "FeedForward", "activation must be ReLU or GELU (tanh)");
  TensorContracts::check_ffn_params(
      params_.w1.weight, params_.w1.bias, params_.w2.weight, params_.w2.bias,
      static_cast<int64_t>(cfg_.model.d_model),
      static_cast<int64_t>(cfg_.model.d_ff), "FeedForward");
}

void FeedForward::forward(const TensorView &x, TensorView &out) {
  observer_->on_ffn_start(idx_);
  const TensorContracts::BatchSeqDims dims = TensorContracts::check_bsd_io(
      x, out, static_cast<int64_t>(cfg_.model.d_model), "FeedForward");
  TensorView h = tensorStore_.temp_ffn_h(idx_, dims.batch_size, dims.seq_len);
  const bool training = role_ == ModelRole::Training;
  TensorView a = (keep_pre_ && training)
                     ? tensorStore_.temp_ffn_a(idx_, dims.batch_size, dims.seq_len)
                     : h;

  if (keep_pre_ && training) {
    ops_.linear_forward_act_aux(x, params_.w1.compute_weight, params_.w1.bias,
                                activation_, a, /*aux=*/h, linear_);
  } else {
    ops_.linear_forward(x, params_.w1.compute_weight, params_.w1.bias,
                        activation_, a, linear_);
  }
  ops_.linear_forward(a, params_.w2.compute_weight, params_.w2.bias,
                      Epilogue::None, out, linear_);

  cache_x_ = x;
  cache_h_ = h;
  cache_a_ = a;
  observer_->on_ffn_end(idx_);
}

void FeedForward::backward(const TensorView &dout, TensorView &dx) {
  observer_->on_ffn_start(idx_);
  checker().check(CheckKind::Contract, role_ == ModelRole::Training,
                  "FeedForward", "backward needs ModelRole::Training");
  checker().check_same_device_dtype(dout, cache_x_, "FeedForward dout/cache_x");
  checker().check_same_shape(dx, cache_x_, "FeedForward dx");
  const int64_t batch_size = cache_x_.dim(0);
  const int64_t seq_len = cache_x_.dim(1);

  ops_.linear_backward_params_accumulate(cache_a_, dout, params_.w2.dweight,
                                         params_.w2.dbias, linear_);
  diagnose(&TrainingDiagnosticsController::bk_ffn_dW2, params_.w2.dweight);
  diagnose(&TrainingDiagnosticsController::bk_ffn_db2, params_.w2.dbias);

  TensorView dh = tensorStore_.temp_ffn_da(idx_, batch_size, seq_len);
  ops_.linear_backward_input_act(dout, params_.w2.compute_weight,
                                 keep_pre_ ? cache_h_ : cache_a_, activation_, dh, linear_);
  diagnose(&TrainingDiagnosticsController::bk_ffn_dh, dh);

  ops_.linear_backward_params_accumulate(cache_x_, dh, params_.w1.dweight,
                                         params_.w1.dbias, linear_);
  diagnose(&TrainingDiagnosticsController::bk_ffn_dW1, params_.w1.dweight);
  diagnose(&TrainingDiagnosticsController::bk_ffn_db1, params_.w1.dbias);

  ops_.gemm_ranked_matrix_rhs_t(dh, params_.w1.compute_weight, dx);
  diagnose(&TrainingDiagnosticsController::bk_ffn_dx, dx);
  observer_->on_ffn_end(idx_);
}

void FeedForward::diagnose(Probe probe, const TensorView &tensor) const {
  if (diagnostics_ != nullptr) {
    (diagnostics_->*probe)(idx_, tensor);
  }
}
