// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "backend/device_backend.hpp"
#include "tensor.hpp"

#include <cstdint>

// What Ops::linear_forward applies after the bias, before out's single
// rounding. GeluTanh: 0.5 v (1 + tanh(sqrt(2/pi) (v + 0.044715 v^3))), in
// FP32 for either precision variant.
enum class Epilogue : uint32_t { None, Relu, GeluTanh };

// How a linear layer runs, chosen by the caller (model_algo.projections,
// model_algo.ffn_linear): Composed, the GEMM and the bias / activation as
// separate ops on every backend; Fused, the backend's fused linear ops
// (LITNICE_BACKEND_FUSED_LINEAR, and LITNICE_BACKEND_FUSED_LINEAR_GELU for
// GeluTanh), whose presence the caller checked at setup. A set bit alone
// never selects Fused.
enum class LinearImpl : uint32_t { Composed, Fused };

class Ops {
public:
  explicit Ops(DeviceBackend &device_backend);

  void copy(const TensorView &src, TensorView &dst) const;
  // F32 -> BF16 or BF16 -> F32, same shape.
  void cast(const TensorView &src, TensorView &dst) const;
  void fill(TensorView &t, float v) const;

  void add(const TensorView &a, const TensorView &b, TensorView &out) const;
  void add_inplace(TensorView &a, const TensorView &b) const;
  void add_bias_rowwise(const TensorView &x, const TensorView &bias_1xC,
                        TensorView &out) const;
  void add_bias_relu_rowwise(const TensorView &x,
                             const TensorView &bias_1xC,
                             TensorView &out) const;
  void add_bias_relu_rowwise_inplace(TensorView &x,
                                     const TensorView &bias_1xC) const;

  void mul_scalar(const TensorView &x, float s, TensorView &out) const;
  float sum_squares_f32(const TensorView &x) const;
  void relu(const TensorView &x, TensorView &out) const;
  void relu_backward(const TensorView &preact, const TensorView &dout,
                     TensorView &dx) const;
  void relu_backward_inplace(const TensorView &preact,
                             TensorView &dout_dx) const;
  // out = gelu(x + bias) and, unless pre is empty, pre = x + bias; x may be
  // the same tensor as pre or out.
  void add_bias_gelu_rowwise(const TensorView &x, const TensorView &bias_1xC,
                             TensorView &pre, TensorView &out) const;
  // dx = dout * gelu'(pre); dx may be the same tensor as dout.
  void gelu_backward(const TensorView &pre, const TensorView &dout,
                     TensorView &dx) const;
  void row_sum(const TensorView &x, TensorView &out_1xC) const;

  void gemm(const TensorView &a, const TensorView &b, TensorView &out) const;
  void gemm_ranked_matrix_rhs(const TensorView &a, const TensorView &b,
                              TensorView &out) const;
  void gemm_ranked_matrix_rhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) const;
  void gemm_ranked_reduce_lhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) const;
  // out += a^T b: weight gradients, summed over the batches of a step.
  void gemm_ranked_reduce_lhs_t_accumulate(const TensorView &a,
                                           const TensorView &b,
                                           TensorView &out) const;
  void gemm_batched(const TensorView &a, const TensorView &b,
                    TensorView &out) const;
  void gemm_batched_lhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) const;
  void gemm_batched_rhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) const;
  void transpose(const TensorView &x, TensorView &out) const;
  void layernorm(const TensorView &x, const TensorView &gamma_1xC,
                 const TensorView &beta_1xC, TensorView &out) const;
  void layernorm_backward(const TensorView &x, const TensorView &gamma_1xC,
                          const TensorView &dout, TensorView &dx,
                          TensorView &dgamma_1xC,
                          TensorView &dbeta_1xC) const;
  void embedding_lookup(const TensorView &table, const TensorView &ids,
                        TensorView &out) const;
  void accumulate_embedding_grads(const TensorView &ids,
                                  const TensorView &d_cur,
                                  TensorView &d_tok) const;
  void cross_entropy_mean(const TensorView &logits, const TensorView &targets,
                          TensorView &out_loss) const;
  void cross_entropy_mean_backward_inplace(TensorView &logits,
                                           const TensorView &targets,
                                           TensorView &out_loss) const;
  float read_scalar_f32(const TensorView &x) const;
  bool supports_backward() const;
  void backward_from_logits_targets(const TensorView &logits,
                                    const TensorView &targets) const;

  void softmax_rows(const TensorView &x, TensorView &out) const;
  void softmax_backward_rows(const TensorView &softmax, const TensorView &dout,
                             TensorView &dx) const;
  void scaled_causal_softmax_rows(const TensorView &scores, float scale,
                                  TensorView &out) const;
  bool supports_exec_context_iteration() const;
  void start_exec_context_iteration() const;
  void finish_exec_context_iteration() const;
  void start_exec_context_group() const;
  void finish_exec_context_group() const;
  void gemm_batched_exec_context(const TensorView &a, const TensorView &b,
                                 TensorView &out) const;
  void gemm_batched_lhs_t_exec_context(const TensorView &a,
                                       const TensorView &b,
                                       TensorView &out) const;
  void gemm_batched_rhs_t_exec_context(const TensorView &a,
                                       const TensorView &b,
                                       TensorView &out) const;
  void scaled_causal_softmax_rows_exec_context(const TensorView &scores,
                                               float scale,
                                               TensorView &out) const;
  void softmax_backward_causal_rows_exec_context(const TensorView &softmax,
                                                const TensorView &dout,
                                                TensorView &dx) const;
  void softmax_backward_causal_rows(const TensorView &softmax,
                                    const TensorView &dout,
                                    TensorView &dx) const;
  void apply_causal_mask_inplace(TensorView &scores, float neg_inf = -1e9f) const;
  // x: [B, S, D] (columns may be strided, e.g. the Q or K slice of qkv).
  // Rotates channel pairs (i, i + head_dim/2) of each head by
  // pos * base^(-2i/head_dim), pos = first_position + s for row s;
  // inverse applies the transpose rotation.
  void rotary_embedding_inplace(TensorView &x, int64_t n_heads, float base,
                                bool inverse, int64_t first_position) const;
  // Optional fused ops: the backend's LITNICE_BACKEND_FUSED_* bits.
  uint32_t fused_ops() const;
  // The backend's generic test entry (test algos only; LITNICE_BACKEND_TEST_OP_*).
  void test_entry(uint32_t op, const std::vector<const TensorView *> &tensors,
                  const std::vector<float> &scalars) const;
  // qkv [B, S, 3D] (Q | K | V) -> out [B, S, D], causal softmax attention
  // per head; stats [B, H, S] F32 for backward, or empty (inference).
  // Needs LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT; qkv, out BF16.
  void causal_attention_forward(const TensorView &qkv, int64_t n_heads,
                                float scale, TensorView &out,
                                TensorView &stats) const;
  // dout [B, S, D] -> dqkv [B, S, 3D], given forward's qkv, out and stats.
  void causal_attention_backward(const TensorView &qkv, const TensorView &out,
                                 const TensorView &dout,
                                 const TensorView &stats, int64_t n_heads,
                                 float scale, TensorView &dqkv) const;
  // The same with every tensor F32; needs
  // LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32.
  void causal_attention_f32_forward(const TensorView &qkv, int64_t n_heads,
                                    float scale, TensorView &out,
                                    TensorView &stats) const;
  void causal_attention_f32_backward(const TensorView &qkv, const TensorView &out,
                                     const TensorView &dout,
                                     const TensorView &stats, int64_t n_heads,
                                     float scale, TensorView &dqkv) const;
  // out [..., out] = x [..., in] w [in, out] + bias [1, out], then the
  // epilogue's activation. Fused: the backend's linear_forward (for GeluTanh
  // linear_forward_gelu). Composed: gemm_ranked_matrix_rhs and
  // add_bias_(relu_|gelu_)rowwise.
  void linear_forward(const TensorView &x, const TensorView &w,
                      const TensorView &bias, Epilogue epilogue,
                      TensorView &out, LinearImpl impl) const;
  // As linear_forward with an activation (Relu or GeluTanh), and aux = x w +
  // bias, the pre-activation that linear_backward_input_act takes. Fused
  // GeluTanh: the backend's linear_forward_gelu_aux. Otherwise (and for
  // Relu either way) the GEMM writes aux and an elementwise op derives out.
  void linear_forward_act_aux(const TensorView &x, const TensorView &w,
                              const TensorView &bias, Epilogue epilogue,
                              TensorView &out, TensorView &aux,
                              LinearImpl impl) const;
  // dx [..., in] = (dy [..., out] w^T) * act'(aux), where aux [..., in] is
  // the pre-activation linear_forward_act_aux stored when it produced this
  // layer's input (None: no activation). Fused GeluTanh: the backend's
  // linear_backward_input_dgelu (the product before dx's single rounding).
  // Otherwise (and for Relu and None either way) gemm_ranked_matrix_rhs_t
  // into dx and the activation's backward op in place (with BF16
  // activations, dx is then rounded twice).
  void linear_backward_input_act(const TensorView &dy, const TensorView &w,
                                 const TensorView &aux, Epilogue epilogue,
                                 TensorView &dx, LinearImpl impl) const;
  // dw = x^T dy, dbias = column sums of dy (overwritten). Fused: the
  // backend's linear_backward_params. Composed: gemm_ranked_reduce_lhs_t and
  // row_sum.
  void linear_backward_params(const TensorView &x, const TensorView &dy,
                              TensorView &dw, TensorView &dbias,
                              LinearImpl impl) const;
  // dw += x^T dy, dbias = column sums of dy (overwritten); as
  // linear_backward_params otherwise.
  void linear_backward_params_accumulate(const TensorView &x,
                                         const TensorView &dy, TensorView &dw,
                                         TensorView &dbias, LinearImpl impl) const;
  DeviceBackend &backend() const { return device_backend_; }

private:
  void require_fused_linear(uint32_t bit, const char *who) const;
  DeviceBackend &device_backend_;
};
