// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "ffn.hpp"
#include "tensor_contracts.hpp"
#include "training_diagnostics_controller.hpp"

#include <litnicelm_utils/checks.hpp>

#include <cstring>

FFN::FFN(int layer_index, const Config &cfg, TensorStore &tensor_store,
         GradientStore *gradient_store, const Ops &ops, Epilogue activation)
    : idx_(layer_index),
      cfg_(cfg),
      tensorStore_(tensor_store),
      gradientStore_(gradient_store),
      ops_(ops),
      activation_(activation) {
  checker().check(CheckKind::Contract,
                  activation_ == Epilogue::Relu ||
                      activation_ == Epilogue::GeluTanh,
                  "FFN", "activation must be ReLU or GELU (tanh)");
  check_contract();
}

void FFN::set_observer(ITrainingObserver *observer) {
  observer_ = observer;
}

void FFN::set_diagnostics(TrainingDiagnosticsController *diagnostics) {
  diagnostics_ = diagnostics;
}

void FFN::check_contract() const {
  const int64_t model_dim = static_cast<int64_t>(cfg_.model.d_model);
  const int64_t ffn_dim = static_cast<int64_t>(cfg_.model.d_ff);

  const TensorView &W1 = tensorStore_.param_ffn_w1(idx_);
  const TensorView &b1 = tensorStore_.param_ffn_b1(idx_);
  const TensorView &W2 = tensorStore_.param_ffn_w2(idx_);
  const TensorView &b2 = tensorStore_.param_ffn_b2(idx_);

  TensorContracts::check_ffn_params(W1, b1, W2, b2, model_dim, ffn_dim,
                                    "FFN");
}

void FFN::forward(const TensorView &x, TensorView &out) {
  observer_->on_ffn_start(idx_);
  const int64_t model_dim = static_cast<int64_t>(cfg_.model.d_model);
  const TensorContracts::BatchSeqDims dims =
      TensorContracts::check_bsd_io(x, out, model_dim, "FFN");
  const int64_t batch_size = dims.batch_size;
  const int64_t seq_len = dims.seq_len;

  const TensorView &compute_W1 = tensorStore_.compute_ffn_w1(idx_);
  const TensorView &b1 = tensorStore_.param_ffn_b1(idx_);
  const TensorView &compute_W2 = tensorStore_.compute_ffn_w2(idx_);
  const TensorView &b2 = tensorStore_.param_ffn_b2(idx_);

  TensorView h = tensorStore_.temp_ffn_h(idx_, batch_size, seq_len);
  TensorView a = tensorStore_.temp_ffn_a(idx_, batch_size, seq_len);

  ops_.gemm_ranked_matrix_rhs(x, compute_W1, h);
  if (activation_ == Epilogue::GeluTanh) {
    // h = x W1 + b1 (the pre-activation), a = gelu(h).
    ops_.add_bias_gelu_rowwise(h, b1, h, a);
  } else {
    ops_.add_bias_rowwise(h, b1, h);
    ops_.relu(h, a);
  }
  ops_.gemm_ranked_matrix_rhs(a, compute_W2, out);
  ops_.add_bias_rowwise(out, b2, out);

  cache_x_ = x;
  cache_h_ = h;
  cache_a_ = a;
  observer_->on_ffn_end(idx_);
}

void FFN::backward(const TensorView &dout, TensorView &dx) {
  observer_->on_ffn_start(idx_);
  checker().check_same_device_dtype(dout, cache_x_, "FFN dout/cache_x");
  checker().check_same_shape(dx, cache_x_, "FFN dx");
  const int64_t batch_size = cache_x_.dim(0);
  const int64_t seq_len = cache_x_.dim(1);

  const TensorView &W1 = tensorStore_.param_ffn_w1(idx_);
  const TensorView &compute_W1 = tensorStore_.compute_ffn_w1(idx_);
  const TensorView &b1 = tensorStore_.param_ffn_b1(idx_);
  const TensorView &W2 = tensorStore_.param_ffn_w2(idx_);
  const TensorView &compute_W2 = tensorStore_.compute_ffn_w2(idx_);
  const TensorView &b2 = tensorStore_.param_ffn_b2(idx_);
  TensorView dW2 = gradientStore_->grad_for_param(W2);
  ops_.gemm_ranked_reduce_lhs_t_accumulate(cache_a_, dout, dW2);
  diagnostics_->bk_ffn_dW2(idx_, dW2);
  TensorView db2 = gradientStore_->grad_for_param(b2);
  ops_.row_sum(dout, db2);
  diagnostics_->bk_ffn_db2(idx_, db2);

  TensorView da = tensorStore_.temp_ffn_da(idx_, batch_size, seq_len);
  ops_.gemm_ranked_matrix_rhs_t(dout, compute_W2, da);
  diagnostics_->bk_ffn_da(idx_, da);

  TensorView dh = tensorStore_.temp_ffn_dh(idx_, batch_size, seq_len);
  if (activation_ == Epilogue::GeluTanh) {
    ops_.gelu_backward(cache_h_, da, dh);
  } else {
    ops_.relu_backward(cache_h_, da, dh);
  }
  diagnostics_->bk_ffn_dh(idx_, dh);

  TensorView dW1 = gradientStore_->grad_for_param(W1);
  ops_.gemm_ranked_reduce_lhs_t_accumulate(cache_x_, dh, dW1);
  diagnostics_->bk_ffn_dW1(idx_, dW1);
  TensorView db1 = gradientStore_->grad_for_param(b1);
  ops_.row_sum(dh, db1);
  diagnostics_->bk_ffn_db1(idx_, db1);

  ops_.gemm_ranked_matrix_rhs_t(dh, compute_W1, dx);
  diagnostics_->bk_ffn_dx(idx_, dx);
  observer_->on_ffn_end(idx_);
}
