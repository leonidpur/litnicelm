// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "ops.hpp"
#include <backend_plugin_api.h>

#include <litnicelm_utils/checks.hpp>


Ops::Ops(DeviceBackend &device_backend) : device_backend_(device_backend) {}

void Ops::copy(const TensorView &src, TensorView &dst) const {
  checker().check_same_shape(src, dst, "Ops copy");
  device_backend_.copy(src, dst);
}
void Ops::cast(const TensorView &src, TensorView &dst) const {
  checker().check_same_shape(src, dst, "Ops cast");
  device_backend_.cast(src, dst);
}
void Ops::fill(TensorView &t, float v) const { device_backend_.fill(t, v); }

void Ops::add(const TensorView &a, const TensorView &b, TensorView &out) const {
  checker().check_same_shape(out, a, "Ops add");
  device_backend_.add(a, b, out);
}
void Ops::add_inplace(TensorView &a, const TensorView &b) const {
  checker().check_same_shape(a, b, "Ops add_inplace");
  device_backend_.add_inplace(a, b);
}
void Ops::add_bias_rowwise(const TensorView &x, const TensorView &bias_1xC,
                           TensorView &out) const {
  const int64_t last_dim = x.rank() == 0 ? 1 : x.dim(x.rank() - 1);
  checker().check_dims(bias_1xC, {1, last_dim},
                       "Ops add_bias_rowwise bias_1xC");
  checker().check_same_shape(out, x, "Ops add_bias_rowwise");
  device_backend_.add_bias_rowwise(x, bias_1xC, out);
}

void Ops::add_bias_relu_rowwise(const TensorView &x,
                                const TensorView &bias_1xC,
                                TensorView &out) const {
  const int64_t last_dim = x.rank() == 0 ? 1 : x.dim(x.rank() - 1);
  checker().check_dims(bias_1xC, {1, last_dim},
                       "Ops add_bias_relu_rowwise bias_1xC");
  checker().check_same_shape(out, x, "Ops add_bias_relu_rowwise");
  device_backend_.add_bias_relu_rowwise(x, bias_1xC, out);
}

void Ops::add_bias_relu_rowwise_inplace(TensorView &x,
                                        const TensorView &bias_1xC) const {
  const int64_t last_dim = x.rank() == 0 ? 1 : x.dim(x.rank() - 1);
  checker().check_dims(bias_1xC, {1, last_dim},
                       "Ops add_bias_relu_rowwise_inplace bias_1xC");
  device_backend_.add_bias_relu_rowwise_inplace(x, bias_1xC);
}

void Ops::add_bias_gelu_rowwise(const TensorView &x,
                                const TensorView &bias_1xC, TensorView &pre,
                                TensorView &out) const {
  const int64_t last_dim = x.rank() == 0 ? 1 : x.dim(x.rank() - 1);
  checker().check_dims(bias_1xC, {1, last_dim},
                       "Ops add_bias_gelu_rowwise bias_1xC");
  checker().check_same_shape(out, x, "Ops add_bias_gelu_rowwise");
  checker().check_same_device_dtype(out, x, "Ops add_bias_gelu_rowwise out");
  if (pre.data() != nullptr) {
    checker().check_same_shape(pre, x, "Ops add_bias_gelu_rowwise pre");
    checker().check_same_device_dtype(pre, x, "Ops add_bias_gelu_rowwise pre");
  }
  device_backend_.add_bias_gelu_rowwise(x, bias_1xC, pre, out);
}

void Ops::gelu_backward(const TensorView &pre, const TensorView &dout,
                        TensorView &dx) const {
  checker().check_same_shape(dout, pre, "Ops gelu_backward dout");
  checker().check_same_shape(dx, pre, "Ops gelu_backward dx");
  checker().check_same_device_dtype(dout, pre, "Ops gelu_backward dout");
  checker().check_same_device_dtype(dx, pre, "Ops gelu_backward dx");
  device_backend_.gelu_backward(pre, dout, dx);
}

void Ops::mul_scalar(const TensorView &x, float s, TensorView &out) const {
  checker().check_same_shape(out, x, "Ops mul_scalar");
  device_backend_.mul_scalar(x, s, out);
}
float Ops::sum_squares_f32(const TensorView &x) const {
  checker().check_dtype_one_of(x, {DType::F32}, "Ops sum_squares_f32 x");
  return device_backend_.sum_squares_f32(x);
}
void Ops::relu(const TensorView &x, TensorView &out) const {
  checker().check_same_shape(out, x, "Ops relu");
  device_backend_.relu(x, out);
}
void Ops::relu_backward(const TensorView &preact, const TensorView &dout,
                        TensorView &dx) const {
  checker().check_same_shape(preact, dout, "Ops relu_backward");
  checker().check_same_shape(dx, preact, "Ops relu_backward");
  device_backend_.relu_backward(preact, dout, dx);
}
void Ops::relu_backward_inplace(const TensorView &preact,
                                TensorView &dout_dx) const {
  checker().check_same_shape(preact, dout_dx, "Ops relu_backward_inplace");
  device_backend_.relu_backward_inplace(preact, dout_dx);
}
void Ops::row_sum(const TensorView &x, TensorView &out_1xC) const {
  const int64_t last_dim = x.rank() == 0 ? 1 : x.dim(x.rank() - 1);
  checker().check_dims(out_1xC, {1, last_dim}, "Ops row_sum out_1xC");
  device_backend_.row_sum(x, out_1xC);
}

void Ops::gemm(const TensorView &a, const TensorView &b, TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::Plain, false, false,
                         "Ops gemm");
  device_backend_.gemm(a, b, out);
}

void Ops::gemm_ranked_matrix_rhs(const TensorView &a, const TensorView &b,
                                 TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::BroadcastRhs, false, false,
                         "Ops gemm_ranked_matrix_rhs");
  device_backend_.gemm_ranked_matrix_rhs(a, b, out);
}

void Ops::gemm_ranked_matrix_rhs_t(const TensorView &a, const TensorView &b,
                                   TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::BroadcastRhs, false, true,
                         "Ops gemm_ranked_matrix_rhs_t");
  device_backend_.gemm_ranked_matrix_rhs_t(a, b, out);
}

void Ops::gemm_ranked_reduce_lhs_t(const TensorView &a, const TensorView &b,
                                   TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::ReducePrefix, true, false,
                         "Ops gemm_ranked_reduce_lhs_t");
  device_backend_.gemm_ranked_reduce_lhs_t(a, b, out);
}

void Ops::gemm_ranked_reduce_lhs_t_accumulate(const TensorView &a,
                                              const TensorView &b,
                                              TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::ReducePrefix, true, false,
                         "Ops gemm_ranked_reduce_lhs_t_accumulate");
  device_backend_.gemm_ranked_reduce_lhs_t_accumulate(a, b, out);
}

void Ops::gemm_batched(const TensorView &a, const TensorView &b,
                       TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::Batched, false, false,
                         "Ops gemm_batched");
  device_backend_.gemm_batched(a, b, out);
}

void Ops::gemm_batched_lhs_t(const TensorView &a, const TensorView &b,
                             TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::Batched, true, false,
                         "Ops gemm_batched_lhs_t");
  device_backend_.gemm_batched_lhs_t(a, b, out);
}

void Ops::gemm_batched_rhs_t(const TensorView &a, const TensorView &b,
                             TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::Batched, false, true,
                         "Ops gemm_batched_rhs_t");
  device_backend_.gemm_batched_rhs_t(a, b, out);
}
void Ops::transpose(const TensorView &x, TensorView &out) const {
  checker().check_rank(x, 2, "Ops transpose x");
  checker().check_dims(out, {x.dim(1), x.dim(0)}, "Ops transpose out");
  device_backend_.transpose(x, out);
}
void Ops::layernorm(const TensorView &x, const TensorView &gamma_1xC,
                    const TensorView &beta_1xC, TensorView &out) const {
  const int64_t last_dim = x.dim(x.rank() - 1);
  checker().check_dims(gamma_1xC, {1, last_dim}, "Ops layernorm gamma_1xC");
  checker().check_dims(beta_1xC, {1, last_dim}, "Ops layernorm beta_1xC");
  checker().check_same_shape(out, x, "Ops layernorm");
  device_backend_.layernorm_forward(x, gamma_1xC, beta_1xC, out);
}
void Ops::layernorm_backward(const TensorView &x, const TensorView &gamma_1xC,
                             const TensorView &dout, TensorView &dx,
                             TensorView &dgamma_1xC,
                             TensorView &dbeta_1xC) const {
  const int64_t last_dim = x.dim(x.rank() - 1);
  checker().check_dims(gamma_1xC, {1, last_dim},
                       "Ops layernorm_backward gamma_1xC");
  checker().check_same_shape(dout, x, "Ops layernorm_backward");
  checker().check_same_shape(dx, x, "Ops layernorm_backward");
  checker().check_dims(dgamma_1xC, {1, last_dim},
                       "Ops layernorm_backward dgamma_1xC");
  checker().check_dims(dbeta_1xC, {1, last_dim},
                       "Ops layernorm_backward dbeta_1xC");
  device_backend_.layernorm_backward(x, gamma_1xC, dout, dx, dgamma_1xC,
                                     dbeta_1xC);
}
void Ops::embedding_lookup(const TensorView &table, const TensorView &ids,
                           TensorView &out) const {
  checker().check_rank(table, 2, "Ops embedding_lookup table");
  checker().check(CheckKind::Contract, out.rank() >= 1,
                  "Ops embedding_lookup", "out must have feature axis");
  checker().check(CheckKind::Contract, out.dim(out.rank() - 1) == table.dim(1),
                  "Ops embedding_lookup",
                  "out last dim must equal table dim(1)");
  checker().check(CheckKind::Contract,
                  ids.numel() * static_cast<uint64_t>(table.dim(1)) ==
                      out.numel(),
                  "Ops embedding_lookup", "ids/out numel mismatch");
  device_backend_.embedding_lookup(table, ids, out);
}
void Ops::accumulate_embedding_grads(const TensorView &ids,
                                     const TensorView &d_cur,
                                     TensorView &d_tok) const {
  checker().check(CheckKind::Contract,
                  ids.numel() * static_cast<uint64_t>(d_cur.dim(d_cur.rank() - 1)) ==
                      d_cur.numel(),
                  "Ops accumulate_embedding_grads", "ids/d_cur numel mismatch");
  checker().check(CheckKind::Contract,
                  d_tok.dim(1) == d_cur.dim(d_cur.rank() - 1),
                  "Ops accumulate_embedding_grads", "d_tok cols mismatch");
  device_backend_.accumulate_embedding_grads(ids, d_cur, d_tok);
}
void Ops::cross_entropy_mean(const TensorView &logits, const TensorView &targets,
                             TensorView &out_loss) const {
  checker().check_dims(out_loss, {1, 1}, "Ops cross_entropy_mean out_loss");
  checker().check(CheckKind::Contract, logits.rank() >= 2,
                  "Ops cross_entropy_mean", "logits must have class axis");
  checker().check(CheckKind::Contract,
                  targets.numel() * static_cast<uint64_t>(logits.dim(logits.rank() - 1)) ==
                      logits.numel(),
                  "Ops cross_entropy_mean", "targets/logits numel mismatch");
  device_backend_.cross_entropy_mean(logits, targets, out_loss);
}
void Ops::cross_entropy_mean_backward_inplace(
    TensorView &logits, const TensorView &targets, TensorView &out_loss) const {
  checker().check_dims(out_loss, {1, 1},
                       "Ops cross_entropy_mean_backward_inplace out_loss");
  checker().check(CheckKind::Contract,
                  logits.rank() >= 2 && logits.dim(logits.rank() - 1) > 0,
                  "Ops cross_entropy_mean_backward_inplace",
                  "invalid logits shape");
  checker().check(CheckKind::Contract,
                  targets.numel() * static_cast<uint64_t>(logits.dim(logits.rank() - 1)) ==
                      logits.numel(),
                  "Ops cross_entropy_mean_backward_inplace",
                  "targets/logits numel mismatch");
  device_backend_.cross_entropy_mean_backward_inplace(logits, targets, out_loss);
}
float Ops::read_scalar_f32(const TensorView &x) const {
  checker().check_dims(x, {1, 1}, "Ops read_scalar_f32 x");
  return device_backend_.read_scalar_f32(x);
}
bool Ops::supports_backward() const { return true; }
void Ops::backward_from_logits_targets(const TensorView &logits,
                                       const TensorView &targets) const {
  checker().check(CheckKind::Contract,
                  logits.rank() >= 2 && logits.dim(logits.rank() - 1) > 0,
                  "Ops backward_from_logits_targets", "invalid logits shape");
  checker().check(CheckKind::Contract,
                  targets.numel() * static_cast<uint64_t>(logits.dim(logits.rank() - 1)) ==
                      logits.numel(),
                  "Ops backward_from_logits_targets",
                  "targets/logits numel mismatch");
  TensorView logits_mut = logits;
  device_backend_.backward_from_logits_targets(logits_mut, targets);
}

void Ops::softmax_rows(const TensorView &x, TensorView &out) const {
  checker().check_same_shape(out, x, "Ops softmax_rows");
  device_backend_.softmax_rows(x, out);
}
void Ops::softmax_backward_rows(const TensorView &softmax,
                                const TensorView &dout,
                                TensorView &dx) const {
  checker().check_same_shape(softmax, dout, "Ops softmax_backward_rows");
  checker().check_same_shape(dx, softmax, "Ops softmax_backward_rows");
  device_backend_.softmax_backward_rows(softmax, dout, dx);
}
void Ops::scaled_causal_softmax_rows(const TensorView &scores, float scale,
                                     TensorView &out) const {
  checker().check_same_shape(out, scores, "Ops scaled_causal_softmax_rows");
  checker().check(CheckKind::Contract, scores.rank() >= 2,
                  "Ops scaled_causal_softmax_rows", "requires rank >= 2");
  checker().check(CheckKind::Contract,
                  scores.dim(scores.rank() - 2) ==
                      scores.dim(scores.rank() - 1),
                  "Ops scaled_causal_softmax_rows", "requires trailing [T,T]");
  device_backend_.scaled_causal_softmax_rows(scores, scale, out);
}

bool Ops::supports_exec_context_iteration() const {
  return device_backend_.supports_exec_context_iteration();
}

void Ops::start_exec_context_iteration() const {
  device_backend_.start_exec_context_iteration();
}

void Ops::finish_exec_context_iteration() const {
  device_backend_.finish_exec_context_iteration();
}

void Ops::start_exec_context_group() const {
  device_backend_.start_exec_context_group();
}

void Ops::finish_exec_context_group() const {
  device_backend_.finish_exec_context_group();
}

void Ops::gemm_batched_exec_context(const TensorView &a, const TensorView &b,
                                    TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::Batched, false, false,
                         "Ops gemm_batched_exec_context");
  device_backend_.gemm_batched_exec_context(a, b, out);
}

void Ops::gemm_batched_rhs_t_exec_context(const TensorView &a,
                                          const TensorView &b,
                                          TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::Batched, false, true,
                         "Ops gemm_batched_rhs_t_exec_context");
  device_backend_.gemm_batched_rhs_t_exec_context(a, b, out);
}

void Ops::gemm_batched_lhs_t_exec_context(const TensorView &a,
                                          const TensorView &b,
                                          TensorView &out) const {
  checker().check_matmul(a, b, out, MatmulKind::Batched, true, false,
                         "Ops gemm_batched_lhs_t_exec_context");
  device_backend_.gemm_batched_lhs_t_exec_context(a, b, out);
}

void Ops::scaled_causal_softmax_rows_exec_context(const TensorView &scores,
                                                  float scale,
                                                  TensorView &out) const {
  checker().check_same_shape(out, scores,
                             "Ops scaled_causal_softmax_rows_exec_context");
  checker().check(CheckKind::Contract, scores.rank() >= 2,
                  "Ops scaled_causal_softmax_rows_exec_context",
                  "requires rank >= 2");
  checker().check(CheckKind::Contract,
                  scores.dim(scores.rank() - 2) ==
                      scores.dim(scores.rank() - 1),
                  "Ops scaled_causal_softmax_rows_exec_context",
                  "requires trailing [T,T]");
  device_backend_.scaled_causal_softmax_rows_exec_context(scores, scale, out);
}

void Ops::softmax_backward_causal_rows_exec_context(const TensorView &softmax,
                                                    const TensorView &dout,
                                                    TensorView &dx) const {
  checker().check_same_shape(softmax, dout,
                             "Ops softmax_backward_causal_rows_exec_context");
  checker().check_same_shape(dx, softmax,
                             "Ops softmax_backward_causal_rows_exec_context");
  checker().check(CheckKind::Contract, softmax.rank() >= 2,
                  "Ops softmax_backward_causal_rows_exec_context",
                  "requires rank >= 2");
  checker().check(CheckKind::Contract,
                  softmax.dim(softmax.rank() - 2) ==
                      softmax.dim(softmax.rank() - 1),
                  "Ops softmax_backward_causal_rows_exec_context",
                  "requires trailing [T,T]");
  device_backend_.softmax_backward_causal_rows_exec_context(softmax, dout, dx);
}

void Ops::softmax_backward_causal_rows(const TensorView &softmax,
                                       const TensorView &dout,
                                       TensorView &dx) const {
  checker().check_same_shape(softmax, dout, "Ops softmax_backward_causal_rows");
  checker().check_same_shape(dx, softmax, "Ops softmax_backward_causal_rows");
  checker().check(CheckKind::Contract, softmax.rank() >= 2,
                  "Ops softmax_backward_causal_rows", "requires rank >= 2");
  checker().check(CheckKind::Contract,
                  softmax.dim(softmax.rank() - 2) ==
                      softmax.dim(softmax.rank() - 1),
                  "Ops softmax_backward_causal_rows",
                  "requires trailing [T,T]");
  device_backend_.softmax_backward_causal_rows(softmax, dout, dx);
}
void Ops::apply_causal_mask_inplace(TensorView &scores, float neg_inf) const {
  if (scores.rank() >= 2) {
    checker().check(CheckKind::Contract,
                    scores.dim(scores.rank() - 2) ==
                        scores.dim(scores.rank() - 1),
                    "Ops apply_causal_mask_inplace",
                    "scores must end with [T,T]");
  } else {
    checker().check(CheckKind::Contract, scores.dim(0) == scores.dim(1),
                    "Ops apply_causal_mask_inplace", "scores must be [T,T]");
  }
  device_backend_.apply_causal_mask_inplace(scores, neg_inf);
}
void Ops::rotary_embedding_inplace(TensorView &x, int64_t n_heads, float base,
                                   bool inverse, int64_t first_position) const {
  checker().check_rank(x, 3, "Ops rotary_embedding_inplace x");
  checker().check(CheckKind::Contract, n_heads > 0 && x.dim(2) % n_heads == 0,
                  "Ops rotary_embedding_inplace",
                  "D must be divisible by n_heads");
  checker().check(CheckKind::Contract, (x.dim(2) / n_heads) % 2 == 0,
                  "Ops rotary_embedding_inplace", "head_dim must be even");
  checker().check(CheckKind::Contract, base > 1.0f,
                  "Ops rotary_embedding_inplace", "base must be > 1");
  checker().check(CheckKind::Contract, first_position >= 0,
                  "Ops rotary_embedding_inplace", "first_position must be >= 0");
  device_backend_.rotary_embedding_inplace(x, n_heads, base, inverse,
                                           first_position);
}

uint32_t Ops::fused_ops() const { return device_backend_.fused_ops(); }

void Ops::test_entry(uint32_t op, const std::vector<const TensorView *> &tensors,
                     const std::vector<float> &scalars) const {
  device_backend_.test_entry(op, tensors, scalars);
}

namespace {

// Checks the shared shapes of the causal attention ops; returns D.
int64_t check_causal_attention(const TensorView &qkv, const TensorView &out,
                               const TensorView &stats, int64_t n_heads,
                               bool stats_required, const char *who,
                               DType dtype = DType::BF16) {
  const Checker &v = checker();
  v.check_rank(qkv, 3, who);
  const int64_t D = qkv.dim(2) / 3;
  v.check(CheckKind::Contract, qkv.dim(2) == 3 * D && n_heads > 0 && D % n_heads == 0,
          who, "qkv must be [B, S, 3D] with D divisible by n_heads");
  v.check_dims(out, {qkv.dim(0), qkv.dim(1), D}, who);
  v.check(CheckKind::Contract, qkv.dtype() == dtype && out.dtype() == dtype, who,
          dtype == DType::BF16 ? "qkv and out must be BF16" : "qkv and out must be F32");
  if (stats_required || stats.data() != nullptr) {
    v.check_dims(stats, {qkv.dim(0), n_heads, qkv.dim(1)}, who);
    v.check(CheckKind::Contract, stats.dtype() == DType::F32, who,
            "stats must be F32");
  }
  return D;
}

} // namespace

void Ops::causal_attention_forward(const TensorView &qkv, int64_t n_heads,
                                   float scale, TensorView &out,
                                   TensorView &stats) const {
  check_causal_attention(qkv, out, stats, n_heads, false,
                         "Ops causal_attention_forward");
  device_backend_.causal_attention_forward(qkv, n_heads, scale, out, stats);
}

void Ops::causal_attention_backward(const TensorView &qkv, const TensorView &out,
                                    const TensorView &dout,
                                    const TensorView &stats, int64_t n_heads,
                                    float scale, TensorView &dqkv) const {
  const char *who = "Ops causal_attention_backward";
  check_causal_attention(qkv, out, stats, n_heads, true, who);
  checker().check_same_shape(dout, out, who);
  checker().check_same_shape(dqkv, qkv, who);
  device_backend_.causal_attention_backward(qkv, out, dout, stats, n_heads,
                                            scale, dqkv);
}

void Ops::causal_attention_f32_forward(const TensorView &qkv, int64_t n_heads,
                                       float scale, TensorView &out,
                                       TensorView &stats) const {
  check_causal_attention(qkv, out, stats, n_heads, false,
                         "Ops causal_attention_f32_forward", DType::F32);
  device_backend_.causal_attention_f32_forward(qkv, n_heads, scale, out, stats);
}

void Ops::causal_attention_f32_backward(const TensorView &qkv, const TensorView &out,
                                        const TensorView &dout,
                                        const TensorView &stats, int64_t n_heads,
                                        float scale, TensorView &dqkv) const {
  const char *who = "Ops causal_attention_f32_backward";
  check_causal_attention(qkv, out, stats, n_heads, true, who, DType::F32);
  checker().check_same_shape(dout, out, who);
  checker().check_same_shape(dqkv, qkv, who);
  device_backend_.causal_attention_f32_backward(qkv, out, dout, stats, n_heads,
                                                scale, dqkv);
}

namespace {

// x [..., in], w [in, out], out [..., out], bias [1, out].
void check_linear(const TensorView &x, const TensorView &w,
                  const TensorView &bias, const TensorView &out,
                  const char *who) {
  checker().check_rank(w, 2, who);
  checker().check(CheckKind::Contract,
                  x.dim(x.rank() - 1) == w.dim(0) &&
                      out.dim(out.rank() - 1) == w.dim(1),
                  who, "x [..., in], w [in, out], out [..., out]");
  checker().check_dims(bias, {1, w.dim(1)}, who);
}

// x [..., in], dy [..., out], dw [in, out], dbias [1, out].
void check_linear_params(const TensorView &x, const TensorView &dy,
                         const TensorView &dw, const TensorView &dbias,
                         const char *who) {
  checker().check_rank(dw, 2, who);
  checker().check(CheckKind::Contract,
                  x.dim(x.rank() - 1) == dw.dim(0) &&
                      dy.dim(dy.rank() - 1) == dw.dim(1),
                  who, "x [..., in], dy [..., out], dw [in, out]");
  checker().check_dims(dbias, {1, dw.dim(1)}, who);
}

} // namespace

// Fused needs the bit; the caller checked it at setup (BackendFeatures), so
// a miss here is a programming error.
void Ops::require_fused_linear(uint32_t bit, const char *who) const {
  checker().check(CheckKind::Contract, (device_backend_.fused_ops() & bit) != 0u, who,
                  bit == LITNICE_BACKEND_FUSED_LINEAR_GELU
                      ? "LinearImpl::Fused needs LITNICE_BACKEND_FUSED_LINEAR_GELU"
                      : "LinearImpl::Fused needs LITNICE_BACKEND_FUSED_LINEAR");
}

void Ops::linear_forward(const TensorView &x, const TensorView &w,
                         const TensorView &bias, Epilogue epilogue,
                         TensorView &out, LinearImpl impl) const {
  if (epilogue == Epilogue::GeluTanh) {
    if (impl == LinearImpl::Composed) {
      gemm_ranked_matrix_rhs(x, w, out);
      TensorView no_pre;
      add_bias_gelu_rowwise(out, bias, no_pre, out);
      return;
    }
    const char *who = "Ops linear_forward (gelu)";
    require_fused_linear(LITNICE_BACKEND_FUSED_LINEAR_GELU, who);
    check_linear(x, w, bias, out, who);
    device_backend_.linear_forward_gelu(x, w, bias, out);
    return;
  }
  const bool relu = epilogue == Epilogue::Relu;
  if (impl == LinearImpl::Composed) {
    gemm_ranked_matrix_rhs(x, w, out);
    if (relu) {
      add_bias_relu_rowwise_inplace(out, bias);
    } else {
      add_bias_rowwise(out, bias, out);
    }
    return;
  }
  const char *who = "Ops linear_forward";
  require_fused_linear(LITNICE_BACKEND_FUSED_LINEAR, who);
  check_linear(x, w, bias, out, who);
  device_backend_.linear_forward(x, w, bias, relu, out);
}

void Ops::linear_forward_act_aux(const TensorView &x, const TensorView &w,
                                 const TensorView &bias, Epilogue epilogue,
                                 TensorView &out, TensorView &aux,
                                 LinearImpl impl) const {
  const char *who = "Ops linear_forward_act_aux";
  checker().check(CheckKind::Contract, epilogue != Epilogue::None, who,
                  "needs an activation epilogue");
  checker().check_same_shape(aux, out, who);
  checker().check_same_device_dtype(aux, out, who);
  if (epilogue == Epilogue::GeluTanh && impl == LinearImpl::Fused) {
    require_fused_linear(LITNICE_BACKEND_FUSED_LINEAR_GELU, who);
    check_linear(x, w, bias, out, who);
    device_backend_.linear_forward_gelu_aux(x, w, bias, out, aux);
    return;
  }
  gemm_ranked_matrix_rhs(x, w, aux);
  if (epilogue == Epilogue::GeluTanh) {
    add_bias_gelu_rowwise(aux, bias, aux, out);
  } else {
    add_bias_rowwise(aux, bias, aux);
    relu(aux, out);
  }
}

void Ops::linear_backward_input_act(const TensorView &dy, const TensorView &w,
                                    const TensorView &aux, Epilogue epilogue,
                                    TensorView &dx, LinearImpl impl) const {
  const char *who = "Ops linear_backward_input_act";
  if (epilogue == Epilogue::GeluTanh && impl == LinearImpl::Fused) {
    require_fused_linear(LITNICE_BACKEND_FUSED_LINEAR_GELU, who);
    checker().check_rank(w, 2, who);
    checker().check(CheckKind::Contract,
                    dy.dim(dy.rank() - 1) == w.dim(1) &&
                        dx.dim(dx.rank() - 1) == w.dim(0),
                    who, "dy [..., out], w [in, out], dx [..., in]");
    checker().check_same_shape(aux, dx, who);
    device_backend_.linear_backward_input_dgelu(dy, w, aux, dx);
    return;
  }
  gemm_ranked_matrix_rhs_t(dy, w, dx);
  if (epilogue == Epilogue::GeluTanh) {
    gelu_backward(aux, dx, dx);
  } else if (epilogue == Epilogue::Relu) {
    relu_backward_inplace(aux, dx);
  }
}

void Ops::linear_backward_params(const TensorView &x, const TensorView &dy,
                                 TensorView &dw, TensorView &dbias,
                                 LinearImpl impl) const {
  if (impl == LinearImpl::Composed) {
    gemm_ranked_reduce_lhs_t(x, dy, dw);
    row_sum(dy, dbias);
    return;
  }
  const char *who = "Ops linear_backward_params";
  require_fused_linear(LITNICE_BACKEND_FUSED_LINEAR, who);
  check_linear_params(x, dy, dw, dbias, who);
  device_backend_.linear_backward_params(x, dy, dw, dbias);
}

void Ops::linear_backward_params_accumulate(const TensorView &x,
                                            const TensorView &dy,
                                            TensorView &dw,
                                            TensorView &dbias,
                                            LinearImpl impl) const {
  if (impl == LinearImpl::Composed) {
    gemm_ranked_reduce_lhs_t_accumulate(x, dy, dw);
    row_sum(dy, dbias);
    return;
  }
  const char *who = "Ops linear_backward_params_accumulate";
  require_fused_linear(LITNICE_BACKEND_FUSED_LINEAR, who);
  check_linear_params(x, dy, dw, dbias, who);
  device_backend_.linear_backward_params_accumulate(x, dy, dw, dbias);
}
