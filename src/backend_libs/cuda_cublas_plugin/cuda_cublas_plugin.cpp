// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "cuda_backend.hpp"
#include "cuda_tensor_view.hpp"
#include "../../model/backend/backend_plugin_api.hpp"

namespace cuda_cublas_plugin {
namespace {

void *plugin_create(uint32_t device) {
  return create_backend(device);
}

void plugin_destroy(void *backend) {
  delete reinterpret_cast<DeviceBackend *>(backend);
}

uint32_t plugin_device(void *backend) {
  return static_cast<uint32_t>(backend_from_opaque(backend).device());
}

void *plugin_alloc(void *backend, uint64_t bytes, uint32_t alignment) {
  return backend_from_opaque(backend).alloc(bytes, alignment);
}

void plugin_free(void *backend, void *ptr) {
  backend_from_opaque(backend).free(ptr);
}

void plugin_copy_host2device(void *backend, void *dst, const void *src,
                             uint64_t bytes) {
  backend_from_opaque(backend).copy_host2device(dst, src, bytes);
}

void plugin_copy_device2host(void *backend, void *dst, const void *src,
                             uint64_t bytes) {
  backend_from_opaque(backend).copy_device2host(dst, src, bytes);
}

void plugin_copy(void *backend, const TensorViewStruct *src,
                 const TensorViewStruct *dst) {
  TensorView dst_view = to_tensor_view(*dst);
  backend_from_opaque(backend).copy(to_tensor_view(*src), dst_view);
}

void plugin_fill(void *backend, const TensorViewStruct *t, float v) {
  TensorView t_view = to_tensor_view(*t);
  backend_from_opaque(backend).fill(t_view, v);
}

void plugin_add(void *backend, const TensorViewStruct *a,
                const TensorViewStruct *b, const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).add(to_tensor_view(*a), to_tensor_view(*b),
                                 out_view);
}

void plugin_add_inplace(void *backend, const TensorViewStruct *a,
                        const TensorViewStruct *b) {
  TensorView a_view = to_tensor_view(*a);
  backend_from_opaque(backend).add_inplace(a_view, to_tensor_view(*b));
}

void plugin_add_bias_rowwise(void *backend, const TensorViewStruct *x,
                             const TensorViewStruct *bias_1xC,
                             const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).add_bias_rowwise(
      to_tensor_view(*x), to_tensor_view(*bias_1xC), out_view);
}

void plugin_add_bias_relu_rowwise(void *backend, const TensorViewStruct *x,
                                  const TensorViewStruct *bias_1xC,
                                  const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).add_bias_relu_rowwise(
      to_tensor_view(*x), to_tensor_view(*bias_1xC), out_view);
}

void plugin_add_bias_relu_rowwise_inplace(void *backend,
                                          const TensorViewStruct *x,
                                          const TensorViewStruct *bias_1xC) {
  TensorView x_view = to_tensor_view(*x);
  backend_from_opaque(backend).add_bias_relu_rowwise_inplace(
      x_view, to_tensor_view(*bias_1xC));
}

void plugin_mul_scalar(void *backend, const TensorViewStruct *x, float s,
                       const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).mul_scalar(to_tensor_view(*x), s, out_view);
}

float plugin_sum_squares_f32(void *backend, const TensorViewStruct *x) {
  return backend_from_opaque(backend).sum_squares_f32(to_tensor_view(*x));
}

void plugin_relu(void *backend, const TensorViewStruct *x,
                 const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).relu(to_tensor_view(*x), out_view);
}

void plugin_relu_backward(void *backend, const TensorViewStruct *preact,
                          const TensorViewStruct *dout,
                          const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  backend_from_opaque(backend).relu_backward(to_tensor_view(*preact),
                                           to_tensor_view(*dout), dx_view);
}

void plugin_relu_backward_inplace(void *backend,
                                  const TensorViewStruct *preact,
                                  const TensorViewStruct *dout_dx) {
  TensorView dout_dx_view = to_tensor_view(*dout_dx);
  backend_from_opaque(backend).relu_backward_inplace(to_tensor_view(*preact),
                                                   dout_dx_view);
}

void plugin_add_bias_gelu_rowwise(void *backend, const TensorViewStruct *x,
                                  const TensorViewStruct *bias_1xC,
                                  const TensorViewStruct *pre,
                                  const TensorViewStruct *out) {
  TensorView pre_view = to_tensor_view(*pre);
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).add_bias_gelu_rowwise(
      to_tensor_view(*x), to_tensor_view(*bias_1xC), pre_view, out_view);
}

void plugin_gelu_backward(void *backend, const TensorViewStruct *pre,
                          const TensorViewStruct *dout,
                          const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  backend_from_opaque(backend).gelu_backward(to_tensor_view(*pre),
                                             to_tensor_view(*dout), dx_view);
}

void plugin_row_sum(void *backend, const TensorViewStruct *x,
                    const TensorViewStruct *out_1xC) {
  TensorView out_view = to_tensor_view(*out_1xC);
  backend_from_opaque(backend).row_sum(to_tensor_view(*x), out_view);
}

void plugin_gemm(void *backend, const TensorViewStruct *a,
                 const TensorViewStruct *b, const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm(to_tensor_view(*a), to_tensor_view(*b),
                                    out_view);
}

void plugin_gemm_ranked_matrix_rhs(void *backend, const TensorViewStruct *a,
                                   const TensorViewStruct *b,
                                   const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm_ranked_matrix_rhs(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_ranked_matrix_rhs_t(void *backend, const TensorViewStruct *a,
                                     const TensorViewStruct *b,
                                     const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm_ranked_matrix_rhs_t(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_ranked_reduce_lhs_t(void *backend,
                                     const TensorViewStruct *a,
                                     const TensorViewStruct *b,
                                     const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm_ranked_reduce_lhs_t(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_ranked_reduce_lhs_t_accumulate(void *backend,
                                                const TensorViewStruct *a,
                                                const TensorViewStruct *b,
                                                const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm_ranked_reduce_lhs_t_accumulate(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_batched(void *backend, const TensorViewStruct *a,
                         const TensorViewStruct *b,
                         const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm_batched(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_batched_lhs_t(void *backend, const TensorViewStruct *a,
                               const TensorViewStruct *b,
                               const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm_batched_lhs_t(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_batched_rhs_t(void *backend, const TensorViewStruct *a,
                               const TensorViewStruct *b,
                               const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm_batched_rhs_t(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_transpose(void *backend, const TensorViewStruct *x,
                      const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).transpose(to_tensor_view(*x), out_view);
}

void plugin_layernorm_forward(void *backend, const TensorViewStruct *x,
                              const TensorViewStruct *gamma_1xC,
                              const TensorViewStruct *beta_1xC,
                              const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).layernorm_forward(
      to_tensor_view(*x), to_tensor_view(*gamma_1xC),
      to_tensor_view(*beta_1xC), out_view);
}

void plugin_layernorm_backward(void *backend, const TensorViewStruct *x,
                               const TensorViewStruct *gamma_1xC,
                               const TensorViewStruct *dout,
                               const TensorViewStruct *dx,
                               const TensorViewStruct *dgamma_1xC,
                               const TensorViewStruct *dbeta_1xC) {
  TensorView dx_view = to_tensor_view(*dx);
  TensorView dgamma_view = to_tensor_view(*dgamma_1xC);
  TensorView dbeta_view = to_tensor_view(*dbeta_1xC);
  backend_from_opaque(backend).layernorm_backward(
      to_tensor_view(*x), to_tensor_view(*gamma_1xC), to_tensor_view(*dout),
      dx_view, dgamma_view, dbeta_view);
}

void plugin_embedding_lookup(void *backend, const TensorViewStruct *table,
                             const TensorViewStruct *ids,
                             const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).embedding_lookup(
      to_tensor_view(*table), to_tensor_view(*ids), out_view);
}

void plugin_accumulate_embedding_grads(void *backend,
                                       const TensorViewStruct *ids,
                                       const TensorViewStruct *d_cur,
                                       const TensorViewStruct *d_tok) {
  TensorView d_tok_view = to_tensor_view(*d_tok);
  backend_from_opaque(backend).accumulate_embedding_grads(
      to_tensor_view(*ids), to_tensor_view(*d_cur), d_tok_view);
}

void plugin_cross_entropy_mean(void *backend, const TensorViewStruct *logits,
                               const TensorViewStruct *targets,
                               const TensorViewStruct *out_loss) {
  TensorView out_loss_view = to_tensor_view(*out_loss);
  backend_from_opaque(backend).cross_entropy_mean(
      to_tensor_view(*logits), to_tensor_view(*targets), out_loss_view);
}

void plugin_cross_entropy_mean_backward_inplace(
    void *backend, const TensorViewStruct *logits,
    const TensorViewStruct *targets, const TensorViewStruct *out_loss) {
  TensorView logits_view = to_tensor_view(*logits);
  TensorView out_loss_view = to_tensor_view(*out_loss);
  backend_from_opaque(backend).cross_entropy_mean_backward_inplace(
      logits_view, to_tensor_view(*targets), out_loss_view);
}

float plugin_read_scalar_f32(void *backend, const TensorViewStruct *x) {
  return backend_from_opaque(backend).read_scalar_f32(to_tensor_view(*x));
}

void plugin_backward_from_logits_targets(void *backend,
                                         const TensorViewStruct *logits,
                                         const TensorViewStruct *targets) {
  TensorView logits_view = to_tensor_view(*logits);
  backend_from_opaque(backend).backward_from_logits_targets(
      logits_view, to_tensor_view(*targets));
}

void plugin_softmax_rows(void *backend, const TensorViewStruct *x,
                         const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).softmax_rows(to_tensor_view(*x), out_view);
}

void plugin_softmax_backward_rows(void *backend,
                                  const TensorViewStruct *softmax,
                                  const TensorViewStruct *dout,
                                  const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  backend_from_opaque(backend).softmax_backward_rows(to_tensor_view(*softmax),
                                                   to_tensor_view(*dout),
                                                   dx_view);
}

void plugin_scaled_causal_softmax_rows(void *backend,
                                       const TensorViewStruct *scores,
                                       float scale,
                                       const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).scaled_causal_softmax_rows(
      to_tensor_view(*scores), scale, out_view);
}

uint32_t plugin_supports_exec_context_iteration(void *backend) {
  return backend_from_opaque(backend).supports_exec_context_iteration() ? 1u
                                                                        : 0u;
}

void plugin_start_exec_context_iteration(void *backend) {
  backend_from_opaque(backend).start_exec_context_iteration();
}

void plugin_finish_exec_context_iteration(void *backend) {
  backend_from_opaque(backend).finish_exec_context_iteration();
}

void plugin_start_exec_context_group(void *backend) {
  backend_from_opaque(backend).start_exec_context_group();
}

void plugin_finish_exec_context_group(void *backend) {
  backend_from_opaque(backend).finish_exec_context_group();
}

void plugin_gemm_batched_exec_context(void *backend, const TensorViewStruct *a,
                                      const TensorViewStruct *b,
                                      const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm_batched_exec_context(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_batched_rhs_t_exec_context(
    void *backend, const TensorViewStruct *a, const TensorViewStruct *b,
    const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm_batched_rhs_t_exec_context(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_batched_lhs_t_exec_context(
    void *backend, const TensorViewStruct *a, const TensorViewStruct *b,
    const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).gemm_batched_lhs_t_exec_context(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_scaled_causal_softmax_rows_exec_context(
    void *backend, const TensorViewStruct *scores, float scale,
    const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).scaled_causal_softmax_rows_exec_context(
      to_tensor_view(*scores), scale, out_view);
}

void plugin_softmax_backward_causal_rows_exec_context(
    void *backend, const TensorViewStruct *softmax,
    const TensorViewStruct *dout, const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  backend_from_opaque(backend).softmax_backward_causal_rows_exec_context(
      to_tensor_view(*softmax), to_tensor_view(*dout), dx_view);
}

void plugin_softmax_backward_causal_rows(void *backend,
                                         const TensorViewStruct *softmax,
                                         const TensorViewStruct *dout,
                                         const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  backend_from_opaque(backend).softmax_backward_causal_rows(
      to_tensor_view(*softmax), to_tensor_view(*dout), dx_view);
}

void plugin_apply_causal_mask_inplace(void *backend,
                                      const TensorViewStruct *scores,
                                      float neg_inf) {
  TensorView scores_view = to_tensor_view(*scores);
  backend_from_opaque(backend).apply_causal_mask_inplace(scores_view, neg_inf);
}

void plugin_rotary_embedding_inplace(void *backend, const TensorViewStruct *x,
                                     int64_t n_heads, float base,
                                     uint32_t inverse, int64_t first_position) {
  TensorView x_view = to_tensor_view(*x);
  backend_from_opaque(backend).rotary_embedding_inplace(x_view, n_heads, base, inverse != 0,
                                                       first_position);
}

void plugin_adamw_step(void *backend, const TensorViewStruct *params,
                       const TensorViewStruct *grads,
                       const TensorViewStruct *m,
                       const TensorViewStruct *v, uint64_t step,
                       float learning_rate, float beta1, float beta2,
                       float weight_decay, uint32_t apply_weight_decay) {
  TensorView params_view = to_tensor_view(*params);
  TensorView m_view = to_tensor_view(*m);
  TensorView v_view = to_tensor_view(*v);
  backend_from_opaque(backend).adamw_step(params_view, to_tensor_view(*grads),
                                        m_view, v_view, step, learning_rate,
                                        beta1, beta2, weight_decay,
                                        apply_weight_decay != 0);
}

uint32_t plugin_is_file2device_read_supported(void *backend) {
  return backend_from_opaque(backend).is_file2device_read_supported() ? 1u : 0u;
}

void plugin_read_file2device(void *backend, const char *path, void *dst,
                             uint64_t size, uint64_t file_offset) {
  backend_from_opaque(backend).read_file2device(path, dst, size, file_offset);
}

BackendMemoryInfo plugin_memory_info(void *backend) {
  const DeviceMemoryInfo info = backend_from_opaque(backend).memory_info();
  return BackendMemoryInfo{info.available ? 1u : 0u, info.free_bytes,
                           info.total_bytes};
}

uint32_t plugin_fused_ops(void *backend) {
  return backend_from_opaque(backend).fused_ops();
}

void plugin_causal_attention_forward(void *backend, const TensorViewStruct *qkv,
                                     int64_t n_heads, float scale,
                                     const TensorViewStruct *out,
                                     const TensorViewStruct *stats) {
  TensorView out_view = to_tensor_view(*out);
  TensorView stats_view = to_tensor_view(*stats);
  backend_from_opaque(backend).causal_attention_forward(
      to_tensor_view(*qkv), n_heads, scale, out_view, stats_view);
}

void plugin_causal_attention_backward(
    void *backend, const TensorViewStruct *qkv, const TensorViewStruct *out,
    const TensorViewStruct *dout, const TensorViewStruct *stats,
    int64_t n_heads, float scale, const TensorViewStruct *dqkv) {
  TensorView dqkv_view = to_tensor_view(*dqkv);
  backend_from_opaque(backend).causal_attention_backward(
      to_tensor_view(*qkv), to_tensor_view(*out), to_tensor_view(*dout),
      to_tensor_view(*stats), n_heads, scale, dqkv_view);
}

void plugin_linear_forward(void *backend, const TensorViewStruct *x,
                           const TensorViewStruct *w,
                           const TensorViewStruct *bias, uint32_t relu,
                           const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).linear_forward(
      to_tensor_view(*x), to_tensor_view(*w), to_tensor_view(*bias), relu != 0,
      out_view);
}

void plugin_linear_backward_params(void *backend, const TensorViewStruct *x,
                                   const TensorViewStruct *dy,
                                   const TensorViewStruct *dw,
                                   const TensorViewStruct *dbias) {
  TensorView dw_view = to_tensor_view(*dw);
  TensorView dbias_view = to_tensor_view(*dbias);
  backend_from_opaque(backend).linear_backward_params(
      to_tensor_view(*x), to_tensor_view(*dy), dw_view, dbias_view);
}

void plugin_linear_backward_params_accumulate(void *backend,
                                              const TensorViewStruct *x,
                                              const TensorViewStruct *dy,
                                              const TensorViewStruct *dw,
                                              const TensorViewStruct *dbias) {
  TensorView dw_view = to_tensor_view(*dw);
  TensorView dbias_view = to_tensor_view(*dbias);
  backend_from_opaque(backend).linear_backward_params_accumulate(
      to_tensor_view(*x), to_tensor_view(*dy), dw_view, dbias_view);
}

void plugin_linear_forward_gelu(void *backend, const TensorViewStruct *x,
                                const TensorViewStruct *w,
                                const TensorViewStruct *bias,
                                const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  backend_from_opaque(backend).linear_forward_gelu(
      to_tensor_view(*x), to_tensor_view(*w), to_tensor_view(*bias), out_view);
}

void plugin_linear_forward_gelu_aux(void *backend, const TensorViewStruct *x,
                                    const TensorViewStruct *w,
                                    const TensorViewStruct *bias,
                                    const TensorViewStruct *out,
                                    const TensorViewStruct *aux) {
  TensorView out_view = to_tensor_view(*out);
  TensorView aux_view = to_tensor_view(*aux);
  backend_from_opaque(backend).linear_forward_gelu_aux(
      to_tensor_view(*x), to_tensor_view(*w), to_tensor_view(*bias), out_view,
      aux_view);
}

void plugin_linear_backward_input_dgelu(void *backend,
                                        const TensorViewStruct *dy,
                                        const TensorViewStruct *w,
                                        const TensorViewStruct *aux,
                                        const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  backend_from_opaque(backend).linear_backward_input_dgelu(
      to_tensor_view(*dy), to_tensor_view(*w), to_tensor_view(*aux), dx_view);
}

uint32_t plugin_precision_variants(void *backend) {
  return backend_from_opaque(backend).precision_variants();
}

void plugin_cast(void *backend, const TensorViewStruct *src,
                 const TensorViewStruct *dst) {
  TensorView dst_view = to_tensor_view(*dst);
  backend_from_opaque(backend).cast(to_tensor_view(*src), dst_view);
}

void plugin_timing_mark_begin(void *backend, uint32_t op_id) {
  backend_from_opaque(backend).timing_mark_begin(op_id);
}

void plugin_timing_mark_end(void *backend) {
  backend_from_opaque(backend).timing_mark_end();
}

BackendTimingReport plugin_timing_report(void *backend) {
  return backend_from_opaque(backend).timing_report();
}

void plugin_timing_prepare(void *backend, uint64_t max_marks) {
  backend_from_opaque(backend).timing_prepare(max_marks);
}

const BackendApiV1 kBackendApi = {
    kBackendApiVersion,
    &plugin_create,
    &plugin_destroy,
    &plugin_device,
    &plugin_alloc,
    &plugin_free,
    &plugin_copy_host2device,
    &plugin_copy_device2host,
    &plugin_copy,
    &plugin_fill,
    &plugin_add,
    &plugin_add_inplace,
    &plugin_add_bias_rowwise,
    &plugin_add_bias_relu_rowwise,
    &plugin_add_bias_relu_rowwise_inplace,
    &plugin_mul_scalar,
    &plugin_sum_squares_f32,
    &plugin_relu,
    &plugin_relu_backward,
    &plugin_relu_backward_inplace,
    &plugin_row_sum,
    &plugin_gemm,
    &plugin_gemm_ranked_matrix_rhs,
    &plugin_gemm_ranked_matrix_rhs_t,
    &plugin_gemm_ranked_reduce_lhs_t,
    &plugin_gemm_ranked_reduce_lhs_t_accumulate,
    &plugin_gemm_batched,
    &plugin_gemm_batched_lhs_t,
    &plugin_gemm_batched_rhs_t,
    &plugin_transpose,
    &plugin_layernorm_forward,
    &plugin_layernorm_backward,
    &plugin_embedding_lookup,
    &plugin_accumulate_embedding_grads,
    &plugin_cross_entropy_mean,
    &plugin_cross_entropy_mean_backward_inplace,
    &plugin_read_scalar_f32,
    &plugin_backward_from_logits_targets,
    &plugin_softmax_rows,
    &plugin_softmax_backward_rows,
    &plugin_scaled_causal_softmax_rows,
    &plugin_supports_exec_context_iteration,
    &plugin_start_exec_context_iteration,
    &plugin_finish_exec_context_iteration,
    &plugin_start_exec_context_group,
    &plugin_finish_exec_context_group,
    &plugin_gemm_batched_exec_context,
    &plugin_gemm_batched_lhs_t_exec_context,
    &plugin_gemm_batched_rhs_t_exec_context,
    &plugin_scaled_causal_softmax_rows_exec_context,
    &plugin_softmax_backward_causal_rows_exec_context,
    &plugin_softmax_backward_causal_rows,
    &plugin_apply_causal_mask_inplace,
    &plugin_rotary_embedding_inplace,
    &plugin_adamw_step,
    &plugin_is_file2device_read_supported,
    &plugin_read_file2device,
    &plugin_memory_info,
    &plugin_precision_variants,
    &plugin_cast,
    &plugin_timing_mark_begin,
    &plugin_timing_mark_end,
    &plugin_timing_report,
    &plugin_timing_prepare,
    &plugin_add_bias_gelu_rowwise,
    &plugin_gelu_backward,
    &plugin_fused_ops,
    &plugin_causal_attention_forward,
    &plugin_causal_attention_backward,
    &plugin_linear_forward,
    &plugin_linear_backward_params,
    &plugin_linear_backward_params_accumulate,
    &plugin_linear_forward_gelu,
    &plugin_linear_forward_gelu_aux,
    &plugin_linear_backward_input_dgelu,
};

} // namespace

const BackendApiV1 *backend_api() { return &kBackendApi; }

} // namespace cuda_cublas_plugin

extern "C" const BackendApiV1 *litnice_backend_get_api() {
  return cuda_cublas_plugin::backend_api();
}
