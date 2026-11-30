// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "backend_plugin_api.hpp"
#include "device_backend.hpp"

#include <array>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

const TensorView &to_tensor_view(const TensorViewStruct &abi) {
  return as_tensor_view(abi, "backend plugin cpu");
}

DefaultCpuBackend &to_cpu_backend(void *backend) {
  if (backend == nullptr) {
    throw std::runtime_error("backend plugin: null backend instance");
  }
  return *reinterpret_cast<DefaultCpuBackend *>(backend);
}

void *plugin_create(uint32_t device) {
  if (static_cast<Device>(device) != Device::CPU) {
    throw std::runtime_error("backend plugin: CPU plugin only supports cpu device");
  }
  return new DefaultCpuBackend();
}

void plugin_destroy(void *backend) { delete reinterpret_cast<DefaultCpuBackend *>(backend); }

uint32_t plugin_device(void *backend) {
  return static_cast<uint32_t>(to_cpu_backend(backend).device());
}

void *plugin_alloc(void *backend, uint64_t bytes, uint32_t alignment) {
  return to_cpu_backend(backend).alloc(bytes, alignment);
}

void plugin_free(void *backend, void *ptr) { to_cpu_backend(backend).free(ptr); }

void plugin_copy_host2device(void *backend, void *dst, const void *src,
                             uint64_t bytes) {
  to_cpu_backend(backend).copy_host2device(dst, src, bytes);
}

void plugin_copy_device2host(void *backend, void *dst, const void *src,
                             uint64_t bytes) {
  to_cpu_backend(backend).copy_device2host(dst, src, bytes);
}

void plugin_copy(void *backend, const TensorViewStruct *src,
                 const TensorViewStruct *dst) {
  TensorView dst_view = to_tensor_view(*dst);
  to_cpu_backend(backend).copy(to_tensor_view(*src), dst_view);
}

void plugin_fill(void *backend, const TensorViewStruct *t, float v) {
  TensorView t_view = to_tensor_view(*t);
  to_cpu_backend(backend).fill(t_view, v);
}

void plugin_add(void *backend, const TensorViewStruct *a,
                const TensorViewStruct *b, const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).add(to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_add_inplace(void *backend, const TensorViewStruct *a,
                        const TensorViewStruct *b) {
  TensorView a_view = to_tensor_view(*a);
  to_cpu_backend(backend).add_inplace(a_view, to_tensor_view(*b));
}

void plugin_add_bias_rowwise(void *backend, const TensorViewStruct *x,
                             const TensorViewStruct *bias_1xC,
                             const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).add_bias_rowwise(to_tensor_view(*x),
                                           to_tensor_view(*bias_1xC), out_view);
}

void plugin_add_bias_relu_rowwise(void *backend, const TensorViewStruct *x,
                                  const TensorViewStruct *bias_1xC,
                                  const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).add_bias_relu_rowwise(
      to_tensor_view(*x), to_tensor_view(*bias_1xC), out_view);
}

void plugin_add_bias_relu_rowwise_inplace(void *backend,
                                          const TensorViewStruct *x,
                                          const TensorViewStruct *bias_1xC) {
  TensorView x_view = to_tensor_view(*x);
  to_cpu_backend(backend).add_bias_relu_rowwise_inplace(
      x_view, to_tensor_view(*bias_1xC));
}

void plugin_mul_scalar(void *backend, const TensorViewStruct *x, float s,
                       const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).mul_scalar(to_tensor_view(*x), s, out_view);
}

float plugin_sum_squares_f32(void *backend, const TensorViewStruct *x) {
  return to_cpu_backend(backend).sum_squares_f32(to_tensor_view(*x));
}

void plugin_relu(void *backend, const TensorViewStruct *x,
                 const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).relu(to_tensor_view(*x), out_view);
}

void plugin_relu_backward(void *backend, const TensorViewStruct *preact,
                          const TensorViewStruct *dout,
                          const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  to_cpu_backend(backend).relu_backward(to_tensor_view(*preact),
                                        to_tensor_view(*dout), dx_view);
}

void plugin_relu_backward_inplace(void *backend,
                                  const TensorViewStruct *preact,
                                  const TensorViewStruct *dout_dx) {
  TensorView dout_dx_view = to_tensor_view(*dout_dx);
  to_cpu_backend(backend).relu_backward_inplace(to_tensor_view(*preact),
                                                dout_dx_view);
}

void plugin_add_bias_gelu_rowwise(void *backend, const TensorViewStruct *x,
                                  const TensorViewStruct *bias_1xC,
                                  const TensorViewStruct *pre,
                                  const TensorViewStruct *out) {
  TensorView pre_view = to_tensor_view(*pre);
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).add_bias_gelu_rowwise(
      to_tensor_view(*x), to_tensor_view(*bias_1xC), pre_view, out_view);
}

void plugin_gelu_backward(void *backend, const TensorViewStruct *pre,
                          const TensorViewStruct *dout,
                          const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  to_cpu_backend(backend).gelu_backward(to_tensor_view(*pre),
                                        to_tensor_view(*dout), dx_view);
}

void plugin_row_sum(void *backend, const TensorViewStruct *x,
                    const TensorViewStruct *out_1xC) {
  TensorView out_view = to_tensor_view(*out_1xC);
  to_cpu_backend(backend).row_sum(to_tensor_view(*x), out_view);
}

void plugin_gemm(void *backend, const TensorViewStruct *a,
                 const TensorViewStruct *b, const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm(to_tensor_view(*a), to_tensor_view(*b),
                               out_view);
}

void plugin_gemm_ranked_matrix_rhs(void *backend, const TensorViewStruct *a,
                                   const TensorViewStruct *b,
                                   const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm_ranked_matrix_rhs(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_ranked_matrix_rhs_t(void *backend, const TensorViewStruct *a,
                                     const TensorViewStruct *b,
                                     const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm_ranked_matrix_rhs_t(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_ranked_reduce_lhs_t(void *backend,
                                     const TensorViewStruct *a,
                                     const TensorViewStruct *b,
                                     const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm_ranked_reduce_lhs_t(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_ranked_reduce_lhs_t_accumulate(void *backend,
                                                const TensorViewStruct *a,
                                                const TensorViewStruct *b,
                                                const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm_ranked_reduce_lhs_t_accumulate(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_batched(void *backend, const TensorViewStruct *a,
                         const TensorViewStruct *b,
                         const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm_batched(to_tensor_view(*a), to_tensor_view(*b),
                                       out_view);
}

void plugin_gemm_batched_lhs_t(void *backend, const TensorViewStruct *a,
                               const TensorViewStruct *b,
                               const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm_batched_lhs_t(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_batched_rhs_t(void *backend, const TensorViewStruct *a,
                               const TensorViewStruct *b,
                               const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm_batched_rhs_t(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_transpose(void *backend, const TensorViewStruct *x,
                      const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).transpose(to_tensor_view(*x), out_view);
}

void plugin_layernorm_forward(void *backend, const TensorViewStruct *x,
                              const TensorViewStruct *gamma_1xC,
                              const TensorViewStruct *beta_1xC,
                              const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).layernorm_forward(to_tensor_view(*x),
                                            to_tensor_view(*gamma_1xC),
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
  to_cpu_backend(backend).layernorm_backward(
      to_tensor_view(*x), to_tensor_view(*gamma_1xC), to_tensor_view(*dout),
      dx_view, dgamma_view, dbeta_view);
}

void plugin_embedding_lookup(void *backend, const TensorViewStruct *table,
                             const TensorViewStruct *ids,
                             const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).embedding_lookup(to_tensor_view(*table),
                                           to_tensor_view(*ids), out_view);
}

void plugin_accumulate_embedding_grads(void *backend,
                                       const TensorViewStruct *ids,
                                       const TensorViewStruct *d_cur,
                                       const TensorViewStruct *d_tok) {
  TensorView d_tok_view = to_tensor_view(*d_tok);
  to_cpu_backend(backend).accumulate_embedding_grads(
      to_tensor_view(*ids), to_tensor_view(*d_cur), d_tok_view);
}

void plugin_cross_entropy_mean(void *backend, const TensorViewStruct *logits,
                               const TensorViewStruct *targets,
                               const TensorViewStruct *out_loss) {
  TensorView out_loss_view = to_tensor_view(*out_loss);
  to_cpu_backend(backend).cross_entropy_mean(to_tensor_view(*logits),
                                             to_tensor_view(*targets),
                                             out_loss_view);
}

void plugin_cross_entropy_mean_backward_inplace(
    void *backend, const TensorViewStruct *logits,
    const TensorViewStruct *targets, const TensorViewStruct *out_loss) {
  TensorView logits_view = to_tensor_view(*logits);
  TensorView out_loss_view = to_tensor_view(*out_loss);
  to_cpu_backend(backend).cross_entropy_mean_backward_inplace(
      logits_view, to_tensor_view(*targets), out_loss_view);
}

float plugin_read_scalar_f32(void *backend, const TensorViewStruct *x) {
  return to_cpu_backend(backend).read_scalar_f32(to_tensor_view(*x));
}

void plugin_backward_from_logits_targets(void *backend,
                                         const TensorViewStruct *logits,
                                         const TensorViewStruct *targets) {
  TensorView logits_view = to_tensor_view(*logits);
  to_cpu_backend(backend).backward_from_logits_targets(logits_view,
                                                       to_tensor_view(*targets));
}

void plugin_softmax_rows(void *backend, const TensorViewStruct *x,
                         const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).softmax_rows(to_tensor_view(*x), out_view);
}

void plugin_softmax_backward_rows(void *backend,
                                  const TensorViewStruct *softmax,
                                  const TensorViewStruct *dout,
                                  const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  to_cpu_backend(backend).softmax_backward_rows(to_tensor_view(*softmax),
                                                to_tensor_view(*dout),
                                                dx_view);
}

void plugin_scaled_causal_softmax_rows(void *backend,
                                       const TensorViewStruct *scores,
                                       float scale,
                                       const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).scaled_causal_softmax_rows(
      to_tensor_view(*scores), scale, out_view);
}

uint32_t plugin_supports_exec_context_iteration(void *backend) {
  return to_cpu_backend(backend).supports_exec_context_iteration() ? 1u : 0u;
}

void plugin_start_exec_context_iteration(void *backend) {
  to_cpu_backend(backend).start_exec_context_iteration();
}

void plugin_finish_exec_context_iteration(void *backend) {
  to_cpu_backend(backend).finish_exec_context_iteration();
}

void plugin_start_exec_context_group(void *backend) {
  to_cpu_backend(backend).start_exec_context_group();
}

void plugin_finish_exec_context_group(void *backend) {
  to_cpu_backend(backend).finish_exec_context_group();
}

void plugin_gemm_batched_exec_context(void *backend, const TensorViewStruct *a,
                                      const TensorViewStruct *b,
                                      const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm_batched_exec_context(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_batched_rhs_t_exec_context(
    void *backend, const TensorViewStruct *a, const TensorViewStruct *b,
    const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm_batched_rhs_t_exec_context(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_gemm_batched_lhs_t_exec_context(
    void *backend, const TensorViewStruct *a, const TensorViewStruct *b,
    const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).gemm_batched_lhs_t_exec_context(
      to_tensor_view(*a), to_tensor_view(*b), out_view);
}

void plugin_scaled_causal_softmax_rows_exec_context(
    void *backend, const TensorViewStruct *scores, float scale,
    const TensorViewStruct *out) {
  TensorView out_view = to_tensor_view(*out);
  to_cpu_backend(backend).scaled_causal_softmax_rows_exec_context(
      to_tensor_view(*scores), scale, out_view);
}

void plugin_softmax_backward_causal_rows_exec_context(
    void *backend, const TensorViewStruct *softmax,
    const TensorViewStruct *dout, const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  to_cpu_backend(backend).softmax_backward_causal_rows_exec_context(
      to_tensor_view(*softmax), to_tensor_view(*dout), dx_view);
}

void plugin_softmax_backward_causal_rows(void *backend,
                                         const TensorViewStruct *softmax,
                                         const TensorViewStruct *dout,
                                         const TensorViewStruct *dx) {
  TensorView dx_view = to_tensor_view(*dx);
  to_cpu_backend(backend).softmax_backward_causal_rows(
      to_tensor_view(*softmax), to_tensor_view(*dout), dx_view);
}

void plugin_apply_causal_mask_inplace(void *backend,
                                      const TensorViewStruct *scores,
                                      float neg_inf) {
  TensorView scores_view = to_tensor_view(*scores);
  to_cpu_backend(backend).apply_causal_mask_inplace(scores_view, neg_inf);
}

void plugin_rotary_embedding_inplace(void *backend, const TensorViewStruct *x,
                                     int64_t n_heads, float base,
                                     uint32_t inverse, int64_t first_position) {
  TensorView x_view = to_tensor_view(*x);
  to_cpu_backend(backend).rotary_embedding_inplace(x_view, n_heads, base, inverse != 0,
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
  to_cpu_backend(backend).adamw_step(params_view, to_tensor_view(*grads), m_view,
                                     v_view, step, learning_rate, beta1, beta2,
                                     weight_decay,
                                     apply_weight_decay != 0);
}

uint32_t plugin_is_file2device_read_supported(void *backend) {
  return to_cpu_backend(backend).is_file2device_read_supported() ? 1u : 0u;
}

void plugin_read_file2device(void *backend, const char *path, void *dst,
                             uint64_t size, uint64_t file_offset) {
  to_cpu_backend(backend).read_file2device(path, dst, size, file_offset);
}

BackendMemoryInfo plugin_memory_info(void *backend) {
  (void)backend;
  return BackendMemoryInfo{0u, 0u, 0u};
}

uint32_t plugin_precision_variants(void *backend) {
  return to_cpu_backend(backend).precision_variants();
}

void plugin_cast(void *backend, const TensorViewStruct *src,
                 const TensorViewStruct *dst) {
  TensorView dst_view = to_tensor_view(*dst);
  to_cpu_backend(backend).cast(to_tensor_view(*src), dst_view);
}

void plugin_timing_mark_begin(void *backend, uint32_t op_id) {
  to_cpu_backend(backend).timing_mark_begin(op_id);
}

void plugin_timing_mark_end(void *backend) {
  to_cpu_backend(backend).timing_mark_end();
}

BackendTimingReport plugin_timing_report(void *backend) {
  return to_cpu_backend(backend).timing_report();
}

void plugin_timing_prepare(void *backend, uint64_t max_marks) {
  to_cpu_backend(backend).timing_prepare(max_marks);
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
};

} // namespace

extern "C" const BackendApiV1 *litnice_backend_get_api() { 
  return &kBackendApi; 
}
