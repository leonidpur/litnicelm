// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "cuda_tensor_view.hpp"

#include <cuda_runtime.h>

namespace cuda_cublas_plugin {

// F32 -> BF16 rounds to nearest even and keeps NaN (with its sign) and Inf,
// bit-for-bit like the host's f32_to_bf16_bits; BF16 -> F32 is exact.
void launch_cast_f32_to_bf16(const TensorView &src, TensorView &dst);
void launch_cast_bf16_to_f32(const TensorView &src, TensorView &dst);

// Elementwise ops: <op>_f32 for all-F32 operands, <op>_bf16act for BF16
// activations with F32 parameters (bias, position table) and parameter
// gradients (add_inplace's accumulator).

void launch_fill_f32(TensorView &t, float value);
void launch_fill_bf16act(TensorView &t, float value);
void launch_add_f32(const TensorView &a, const TensorView &b, TensorView &out);
void launch_add_bf16act(const TensorView &a, const TensorView &b,
                        TensorView &out);
void launch_add_batch_seq_plus_pos_f32(const TensorView &a, const TensorView &b,
                                       TensorView &out, int64_t seq_len);
void launch_add_batch_seq_plus_pos_bf16act(const TensorView &a,
                                           const TensorView &b, TensorView &out,
                                           int64_t seq_len);
void launch_add_inplace_f32(TensorView &a, const TensorView &b);
void launch_add_inplace_bf16act(TensorView &a, const TensorView &b);
void launch_add_bias_rowwise_f32(const TensorView &x, const TensorView &bias,
                                 TensorView &out);
void launch_add_bias_rowwise_bf16act(const TensorView &x,
                                     const TensorView &bias, TensorView &out);
void launch_add_bias_relu_rowwise_f32(const TensorView &x,
                                      const TensorView &bias, TensorView &out);
void launch_add_bias_relu_rowwise_bf16act(const TensorView &x,
                                          const TensorView &bias,
                                          TensorView &out);
void launch_add_bias_relu_rowwise_inplace_f32(TensorView &x,
                                              const TensorView &bias);
void launch_add_bias_relu_rowwise_inplace_bf16act(TensorView &x,
                                                  const TensorView &bias);
void launch_mul_scalar_f32(const TensorView &x, float scale, TensorView &out);
void launch_mul_scalar_bf16act(const TensorView &x, float scale,
                               TensorView &out);
void launch_relu_f32(const TensorView &x, TensorView &out);
void launch_relu_bf16act(const TensorView &x, TensorView &out);
void launch_relu_backward_f32(const TensorView &preact, const TensorView &dout,
                              TensorView &dx);
void launch_relu_backward_bf16act(const TensorView &preact,
                                  const TensorView &dout, TensorView &dx);
void launch_relu_backward_inplace_f32(const TensorView &preact,
                                      TensorView &dout_dx);
void launch_relu_backward_inplace_bf16act(const TensorView &preact,
                                          TensorView &dout_dx);
// pre is not written when pre.data() is null.
void launch_add_bias_gelu_rowwise_f32(const TensorView &x,
                                      const TensorView &bias, TensorView &pre,
                                      TensorView &out);
void launch_add_bias_gelu_rowwise_bf16act(const TensorView &x,
                                          const TensorView &bias,
                                          TensorView &pre, TensorView &out);
void launch_gelu_backward_f32(const TensorView &pre, const TensorView &dout,
                              TensorView &dx);
void launch_gelu_backward_bf16act(const TensorView &pre,
                                  const TensorView &dout, TensorView &dx);
void launch_transpose(const TensorView &x, TensorView &out);
void launch_apply_causal_mask_inplace_f32(TensorView &scores, float neg_inf);
void launch_apply_causal_mask_inplace_bf16act(TensorView &scores,
                                              float neg_inf);
// Row s of x [..., S, D] is at absolute position first_position + s.
void launch_rotary_embedding_inplace_f32(TensorView &x, int64_t n_heads,
                                         float base, bool inverse,
                                         int64_t first_position);
void launch_rotary_embedding_inplace_bf16act(TensorView &x, int64_t n_heads,
                                             float base, bool inverse,
                                             int64_t first_position);

void launch_sum_squares_f32(const TensorView &x, float *device_sum_sq);
void launch_row_sum_f32(const TensorView &x, TensorView &out_1xC);
// x BF16 (an activation gradient), out_1xC F32.
void launch_row_sum_bf16act(const TensorView &x, TensorView &out_1xC);

// Softmax: <op>_f32 / <op>_bf16act (BF16 scores, probabilities and
// gradients; FP32 max, sums and dots). The causal ones take the stream of
// an exec-context lane (0 = the default stream).
void launch_softmax_rows_f32(const TensorView &x, TensorView &out);
void launch_softmax_rows_bf16act(const TensorView &x, TensorView &out);
void launch_softmax_backward_rows_f32(const TensorView &softmax,
                                      const TensorView &dout, TensorView &dx);
void launch_softmax_backward_rows_bf16act(const TensorView &softmax,
                                          const TensorView &dout,
                                          TensorView &dx);
void launch_scaled_causal_softmax_rows_f32(const TensorView &scores,
                                           float scale, TensorView &out,
                                           cudaStream_t stream = 0);
void launch_scaled_causal_softmax_rows_bf16act(const TensorView &scores,
                                               float scale, TensorView &out,
                                               cudaStream_t stream = 0);
void launch_softmax_backward_causal_rows_f32(const TensorView &softmax,
                                             const TensorView &dout,
                                             TensorView &dx,
                                             cudaStream_t stream = 0);
void launch_softmax_backward_causal_rows_bf16act(const TensorView &softmax,
                                                 const TensorView &dout,
                                                 TensorView &dx,
                                                 cudaStream_t stream = 0);

// Mean cross-entropy over rows: the loss alone, or the loss and the logits'
// gradient in place. out_loss must be zero; targets I32.
void launch_cross_entropy_mean_f32(const TensorView &logits,
                                   const TensorView &targets,
                                   TensorView &out_loss);
void launch_cross_entropy_mean_backward_inplace_f32(TensorView &logits,
                                                    const TensorView &targets,
                                                    TensorView &out_loss);
// The same with BF16 logits and gradient (_bf16act); the loss stays F32.
void launch_cross_entropy_mean_bf16act(const TensorView &logits,
                                       const TensorView &targets,
                                       TensorView &out_loss);
void launch_cross_entropy_mean_backward_inplace_bf16act(
    TensorView &logits, const TensorView &targets, TensorView &out_loss);

// LayerNorm: _f32, or _bf16act with x, out, dout and dx BF16 and gamma,
// beta, dgamma and dbeta F32. The backward launchers write dx and, for each
// row of x, (mean, inv_std) to row_stats [2 * rows].
void launch_layernorm_forward_f32(const TensorView &x,
                                  const TensorView &gamma,
                                  const TensorView &beta, TensorView &out);
void launch_layernorm_forward_bf16act(const TensorView &x,
                                      const TensorView &gamma,
                                      const TensorView &beta, TensorView &out);
void launch_layernorm_backward_f32(const TensorView &x,
                                   const TensorView &gamma,
                                   const TensorView &dout, TensorView &dx,
                                   float *row_stats);
void launch_layernorm_backward_bf16act(const TensorView &x,
                                       const TensorView &gamma,
                                       const TensorView &dout, TensorView &dx,
                                       float *row_stats);
// dgamma = sum over rows of dout * xhat, dbeta = sum over rows of dout, both
// overwritten. row_stats holds (mean, inv_std) per row of x, as written by
// the layernorm_backward launchers. Every column is reduced over rows in a
// fixed order, so results are bitwise reproducible.
void launch_layernorm_param_grads_f32(const TensorView &x,
                                      const TensorView &dout,
                                      const float *row_stats,
                                      TensorView &dgamma, TensorView &dbeta);
void launch_layernorm_param_grads_bf16act(const TensorView &x,
                                          const TensorView &dout,
                                          const float *row_stats,
                                          TensorView &dgamma,
                                          TensorView &dbeta);

// Embeddings: the table and its gradient F32; ids I32; the gathered
// activations and their gradients F32 (_f32) or BF16 (_bf16act).
void launch_embedding_lookup_f32(const TensorView &table,
                                 const TensorView &ids, TensorView &out);
void launch_embedding_lookup_bf16act(const TensorView &table,
                                     const TensorView &ids, TensorView &out);
void launch_accumulate_embedding_grads_f32(const TensorView &ids,
                                           const TensorView &d_cur,
                                           TensorView &d_tok);
void launch_accumulate_embedding_grads_bf16act(const TensorView &ids,
                                               const TensorView &d_cur,
                                               TensorView &d_tok);

void launch_adamw_step(TensorView &params, const TensorView &grads,
                       TensorView &m, TensorView &v, float learning_rate,
                       float beta1, float beta2, float weight_decay,
                       float inv_b1_corr, float inv_b2_corr,
                       uint32_t apply_weight_decay);

} // namespace cuda_cublas_plugin
