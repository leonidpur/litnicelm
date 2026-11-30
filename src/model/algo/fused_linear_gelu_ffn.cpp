// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "fused_linear_gelu_ffn.hpp"
#include "tensor_contracts.hpp"
#include "training_diagnostics_controller.hpp"

#include <litnicelm_utils/checks.hpp>

FusedLinearGeluFFN::FusedLinearGeluFFN(int layer_index, const Config &cfg,
                                       TensorStore &tensor_store,
                                       const FfnParams &params, const Ops &ops,
                                       ModelRole role)
    : idx_(layer_index),
      cfg_(cfg),
      tensorStore_(tensor_store),
      params_(params),
      ops_(ops),
      role_(role) {
  TensorContracts::check_ffn_params(
      params_.w1.weight, params_.w1.bias, params_.w2.weight, params_.w2.bias,
      static_cast<int64_t>(cfg_.model.d_model),
      static_cast<int64_t>(cfg_.model.d_ff), "FusedLinearGeluFFN");
}

void FusedLinearGeluFFN::set_observer(ITrainingObserver *observer) {
  observer_ = observer;
}

void FusedLinearGeluFFN::set_diagnostics(
    TrainingDiagnosticsController *diagnostics) {
  diagnostics_ = diagnostics;
}

void FusedLinearGeluFFN::forward(const TensorView &x, TensorView &out) {
  observer_->on_ffn_start(idx_);
  const TensorContracts::BatchSeqDims dims = TensorContracts::check_bsd_io(
      x, out, static_cast<int64_t>(cfg_.model.d_model), "FusedLinearGeluFFN");
  TensorView h = tensorStore_.temp_ffn_h(idx_, dims.batch_size, dims.seq_len);

  if (role_ == ModelRole::Inference) {
    // No backward: the activation goes straight into ffn.h.
    ops_.linear_forward(x, params_.w1.compute_weight, params_.w1.bias,
                        Epilogue::GeluTanh, h);
    ops_.linear_forward(h, params_.w2.compute_weight, params_.w2.bias,
                        Epilogue::None, out);
    observer_->on_ffn_end(idx_);
    return;
  }

  TensorView a = tensorStore_.temp_ffn_a(idx_, dims.batch_size, dims.seq_len);
  ops_.linear_forward_act_aux(x, params_.w1.compute_weight, params_.w1.bias,
                              Epilogue::GeluTanh, a, h);
  ops_.linear_forward(a, params_.w2.compute_weight, params_.w2.bias,
                      Epilogue::None, out);

  cache_x_ = x;
  cache_h_ = h;
  cache_a_ = a;
  observer_->on_ffn_end(idx_);
}

void FusedLinearGeluFFN::backward(const TensorView &dout, TensorView &dx) {
  observer_->on_ffn_start(idx_);
  checker().check(CheckKind::Contract, role_ == ModelRole::Training,
                  "FusedLinearGeluFFN", "backward needs ModelRole::Training");
  checker().check_same_device_dtype(dout, cache_x_,
                                    "FusedLinearGeluFFN dout/cache_x");
  checker().check_same_shape(dx, cache_x_, "FusedLinearGeluFFN dx");
  const int64_t batch_size = cache_x_.dim(0);
  const int64_t seq_len = cache_x_.dim(1);

  ops_.linear_backward_params_accumulate(cache_a_, dout, params_.w2.dweight,
                                         params_.w2.dbias);
  if (diagnostics_ != nullptr) diagnostics_->bk_ffn_dW2(idx_, params_.w2.dweight);
  if (diagnostics_ != nullptr) diagnostics_->bk_ffn_db2(idx_, params_.w2.dbias);

  TensorView dh = tensorStore_.temp_ffn_da(idx_, batch_size, seq_len);
  ops_.linear_backward_input_act(dout, params_.w2.compute_weight, cache_h_,
                                 Epilogue::GeluTanh, dh);
  if (diagnostics_ != nullptr) diagnostics_->bk_ffn_dh(idx_, dh);

  ops_.linear_backward_params_accumulate(cache_x_, dh, params_.w1.dweight,
                                         params_.w1.dbias);
  if (diagnostics_ != nullptr) diagnostics_->bk_ffn_dW1(idx_, params_.w1.dweight);
  if (diagnostics_ != nullptr) diagnostics_->bk_ffn_db1(idx_, params_.w1.dbias);

  ops_.gemm_ranked_matrix_rhs_t(dh, params_.w1.compute_weight, dx);
  if (diagnostics_ != nullptr) diagnostics_->bk_ffn_dx(idx_, dx);
  observer_->on_ffn_end(idx_);
}
