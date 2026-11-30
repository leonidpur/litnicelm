// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Test helper: a DeviceBackend that forwards every op to another backend
// but reports fused_ops() without the given kFusedOp* bits, so Ops takes
// its unfused fallback on a backend that has the fused ops.

#include "backend/device_backend.hpp"

#include <cstdint>
#include <string>

class FusedOpsMaskBackend final : public DeviceBackend {
public:
  FusedOpsMaskBackend(DeviceBackend &wrapped, uint32_t cleared)
      : wrapped_(wrapped), cleared_(cleared) {}

  Device device() const override
    { return wrapped_.device(); }
  void *alloc(uint64_t bytes, uint32_t alignment) override
    { return wrapped_.alloc(bytes, alignment); }
  void free(void *ptr) override
    { wrapped_.free(ptr); }
  DeviceMemoryInfo memory_info() const override
    { return wrapped_.memory_info(); }
  uint32_t precision_variants() const override
    { return wrapped_.precision_variants(); }
  void copy_host2device(void *dst, const void *src, uint64_t bytes) override
    { wrapped_.copy_host2device(dst, src, bytes); }
  void copy_device2host(void *dst, const void *src, uint64_t bytes) override
    { wrapped_.copy_device2host(dst, src, bytes); }
  void copy(const TensorView &src, TensorView &dst) override
    { wrapped_.copy(src, dst); }
  void cast(const TensorView &src, TensorView &dst) override
    { wrapped_.cast(src, dst); }
  void fill(TensorView &t, float v) override
    { wrapped_.fill(t, v); }
  void add(const TensorView &a, const TensorView &b, TensorView &out) override
    { wrapped_.add(a, b, out); }
  void add_inplace(TensorView &a, const TensorView &b) override
    { wrapped_.add_inplace(a, b); }
  void add_bias_rowwise(const TensorView &x, const TensorView &bias_1xC,
                        TensorView &out) override
    { wrapped_.add_bias_rowwise(x, bias_1xC, out); }
  void add_bias_relu_rowwise(const TensorView &x, const TensorView &bias_1xC,
                             TensorView &out) override
    { wrapped_.add_bias_relu_rowwise(x, bias_1xC, out); }
  void add_bias_relu_rowwise_inplace(TensorView &x,
                                     const TensorView &bias_1xC) override
    { wrapped_.add_bias_relu_rowwise_inplace(x, bias_1xC); }
  void mul_scalar(const TensorView &x, float s, TensorView &out) override
    { wrapped_.mul_scalar(x, s, out); }
  float sum_squares_f32(const TensorView &x) override
    { return wrapped_.sum_squares_f32(x); }
  void relu(const TensorView &x, TensorView &out) override
    { wrapped_.relu(x, out); }
  void relu_backward(const TensorView &preact, const TensorView &dout,
                     TensorView &dx) override
    { wrapped_.relu_backward(preact, dout, dx); }
  void relu_backward_inplace(const TensorView &preact,
                             TensorView &dout_dx) override
    { wrapped_.relu_backward_inplace(preact, dout_dx); }
  void add_bias_gelu_rowwise(const TensorView &x, const TensorView &bias_1xC,
                             TensorView &pre, TensorView &out) override
    { wrapped_.add_bias_gelu_rowwise(x, bias_1xC, pre, out); }
  void gelu_backward(const TensorView &pre, const TensorView &dout,
                     TensorView &dx) override
    { wrapped_.gelu_backward(pre, dout, dx); }
  void row_sum(const TensorView &x, TensorView &out_1xC) override
    { wrapped_.row_sum(x, out_1xC); }
  void gemm(const TensorView &a, const TensorView &b, TensorView &out) override
    { wrapped_.gemm(a, b, out); }
  void gemm_ranked_matrix_rhs(const TensorView &a, const TensorView &b,
                              TensorView &out) override
    { wrapped_.gemm_ranked_matrix_rhs(a, b, out); }
  void gemm_ranked_matrix_rhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) override
    { wrapped_.gemm_ranked_matrix_rhs_t(a, b, out); }
  void gemm_ranked_reduce_lhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) override
    { wrapped_.gemm_ranked_reduce_lhs_t(a, b, out); }
  void gemm_ranked_reduce_lhs_t_accumulate(const TensorView &a,
                                           const TensorView &b,
                                           TensorView &out) override
    { wrapped_.gemm_ranked_reduce_lhs_t_accumulate(a, b, out); }
  void gemm_batched(const TensorView &a, const TensorView &b,
                    TensorView &out) override
    { wrapped_.gemm_batched(a, b, out); }
  void gemm_batched_lhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) override
    { wrapped_.gemm_batched_lhs_t(a, b, out); }
  void gemm_batched_rhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) override
    { wrapped_.gemm_batched_rhs_t(a, b, out); }
  void transpose(const TensorView &x, TensorView &out) override
    { wrapped_.transpose(x, out); }
  void layernorm_forward(const TensorView &x, const TensorView &gamma_1xC,
                         const TensorView &beta_1xC, TensorView &out) override
    { wrapped_.layernorm_forward(x, gamma_1xC, beta_1xC, out); }
  void layernorm_backward(const TensorView &x, const TensorView &gamma_1xC,
                          const TensorView &dout, TensorView &dx,
                          TensorView &dgamma_1xC,
                          TensorView &dbeta_1xC) override
    { wrapped_.layernorm_backward(x, gamma_1xC, dout, dx, dgamma_1xC,
                                  dbeta_1xC); }
  void embedding_lookup(const TensorView &table, const TensorView &ids,
                        TensorView &out) override
    { wrapped_.embedding_lookup(table, ids, out); }
  void accumulate_embedding_grads(const TensorView &ids,
                                  const TensorView &d_cur,
                                  TensorView &d_tok) override
    { wrapped_.accumulate_embedding_grads(ids, d_cur, d_tok); }
  void cross_entropy_mean(const TensorView &logits, const TensorView &targets,
                          TensorView &out_loss) override
    { wrapped_.cross_entropy_mean(logits, targets, out_loss); }
  void cross_entropy_mean_backward_inplace(TensorView &logits,
                                           const TensorView &targets,
                                           TensorView &out_loss) override
    { wrapped_.cross_entropy_mean_backward_inplace(logits, targets, out_loss); }
  float read_scalar_f32(const TensorView &x) override
    { return wrapped_.read_scalar_f32(x); }
  void backward_from_logits_targets(TensorView &logits,
                                    const TensorView &targets) override
    { wrapped_.backward_from_logits_targets(logits, targets); }
  void softmax_rows(const TensorView &x, TensorView &out) override
    { wrapped_.softmax_rows(x, out); }
  void softmax_backward_rows(const TensorView &softmax, const TensorView &dout,
                             TensorView &dx) override
    { wrapped_.softmax_backward_rows(softmax, dout, dx); }
  void scaled_causal_softmax_rows(const TensorView &scores, float scale,
                                  TensorView &out) override
    { wrapped_.scaled_causal_softmax_rows(scores, scale, out); }
  bool supports_exec_context_iteration() const override
    { return wrapped_.supports_exec_context_iteration(); }
  void start_exec_context_iteration() override
    { wrapped_.start_exec_context_iteration(); }
  void finish_exec_context_iteration() override
    { wrapped_.finish_exec_context_iteration(); }
  void start_exec_context_group() override
    { wrapped_.start_exec_context_group(); }
  void finish_exec_context_group() override
    { wrapped_.finish_exec_context_group(); }
  void gemm_batched_exec_context(const TensorView &a, const TensorView &b,
                                 TensorView &out) override
    { wrapped_.gemm_batched_exec_context(a, b, out); }
  void gemm_batched_lhs_t_exec_context(const TensorView &a, const TensorView &b,
                                       TensorView &out) override
    { wrapped_.gemm_batched_lhs_t_exec_context(a, b, out); }
  void gemm_batched_rhs_t_exec_context(const TensorView &a, const TensorView &b,
                                       TensorView &out) override
    { wrapped_.gemm_batched_rhs_t_exec_context(a, b, out); }
  void scaled_causal_softmax_rows_exec_context(const TensorView &scores,
                                               float scale,
                                               TensorView &out) override
    { wrapped_.scaled_causal_softmax_rows_exec_context(scores, scale, out); }
  void softmax_backward_causal_rows_exec_context(const TensorView &softmax,
                                                 const TensorView &dout,
                                                 TensorView &dx) override
    { wrapped_.softmax_backward_causal_rows_exec_context(softmax, dout, dx); }
  void softmax_backward_causal_rows(const TensorView &softmax,
                                    const TensorView &dout,
                                    TensorView &dx) override
    { wrapped_.softmax_backward_causal_rows(softmax, dout, dx); }
  void apply_causal_mask_inplace(TensorView &scores,
                                 float neg_inf = -1e9f) override
    { wrapped_.apply_causal_mask_inplace(scores, neg_inf); }
  void rotary_embedding_inplace(TensorView &x, int64_t n_heads, float base,
                                bool inverse, int64_t first_position) override
    { wrapped_.rotary_embedding_inplace(x, n_heads, base, inverse,
                                        first_position); }
  uint32_t fused_ops() const override
      { return wrapped_.fused_ops() & ~cleared_; }
  void causal_attention_forward(const TensorView &qkv, int64_t n_heads,
                                float scale, TensorView &out,
                                TensorView &stats) override
    { wrapped_.causal_attention_forward(qkv, n_heads, scale, out, stats); }
  void causal_attention_backward(const TensorView &qkv, const TensorView &out,
                                 const TensorView &dout,
                                 const TensorView &stats, int64_t n_heads,
                                 float scale, TensorView &dqkv) override
    { wrapped_.causal_attention_backward(qkv, out, dout, stats, n_heads, scale,
                                         dqkv); }
  void linear_forward(const TensorView &x, const TensorView &w,
                      const TensorView &bias, bool relu,
                      TensorView &out) override
    { wrapped_.linear_forward(x, w, bias, relu, out); }
  void linear_backward_params(const TensorView &x, const TensorView &dy,
                              TensorView &dw, TensorView &dbias) override
    { wrapped_.linear_backward_params(x, dy, dw, dbias); }
  void linear_backward_params_accumulate(const TensorView &x,
                                         const TensorView &dy, TensorView &dw,
                                         TensorView &dbias) override
    { wrapped_.linear_backward_params_accumulate(x, dy, dw, dbias); }
  void linear_forward_gelu(const TensorView &x, const TensorView &w,
                           const TensorView &bias, TensorView &out) override
    { wrapped_.linear_forward_gelu(x, w, bias, out); }
  void linear_forward_gelu_aux(const TensorView &x, const TensorView &w,
                               const TensorView &bias, TensorView &out,
                               TensorView &aux) override
    { wrapped_.linear_forward_gelu_aux(x, w, bias, out, aux); }
  void linear_backward_input_dgelu(const TensorView &dy, const TensorView &w,
                                   const TensorView &aux,
                                   TensorView &dx) override
    { wrapped_.linear_backward_input_dgelu(dy, w, aux, dx); }
  void adamw_step(TensorView &params, const TensorView &grads, TensorView &m,
                  TensorView &v, uint64_t step, float learning_rate,
                  float beta1, float beta2, float weight_decay,
                  bool apply_weight_decay) override
    { wrapped_.adamw_step(params, grads, m, v, step, learning_rate, beta1,
                          beta2, weight_decay, apply_weight_decay); }
  bool is_file2device_read_supported() const override
    { return wrapped_.is_file2device_read_supported(); }
  void read_file2device(const std::string &path, void *dst, uint64_t size,
                        uint64_t file_offset) override
    { wrapped_.read_file2device(path, dst, size, file_offset); }
  void timing_mark_begin(uint32_t op_id) override
    { wrapped_.timing_mark_begin(op_id); }
  void timing_mark_end() override
    { wrapped_.timing_mark_end(); }
  BackendTimingReport timing_report() override
    { return wrapped_.timing_report(); }
  void timing_prepare(uint64_t max_marks) override
    { wrapped_.timing_prepare(max_marks); }

private:
  DeviceBackend &wrapped_;
  uint32_t cleared_;
};

