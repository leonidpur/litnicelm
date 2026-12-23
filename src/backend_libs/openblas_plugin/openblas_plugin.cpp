// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "../../model/backend/backend_c_adapter.hpp"
#include <backend_plugin_api.h>
#include "../../model/backend/device_backend.hpp"

#include <litnicelm_utils/view_geometry.hpp>
#include <litnicelm_utils/plugin_log.h>

#include <cblas.h>

#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

inline constexpr EventDef kCpuFallback{
    "openblas_cpu_fallback", EventType::Warning,
    "[OpenBLAS] TEMP fallback to cpu_backend_ in"};

void warn_cpu_fallback(const char *op) { plugin_log(kCpuFallback, op); }

bool is_blas_compatible_f32_row_major(const TensorView &view) {
  return view.rank() == 2 && view.device() == Device::CPU &&
         view.dtype() == DType::F32 &&
         view.data() != nullptr &&
         view.stride_bytes(view.rank() - 1) == static_cast<int64_t>(sizeof(float)) &&
         view.stride_bytes(view.rank() - 2) >=
             view.shape().dim(1) * static_cast<int64_t>(sizeof(float));
}

bool is_contiguous_f32_row_major(const TensorView &view) {
  return view.device() == Device::CPU && view.dtype() == DType::F32 &&
         view.data() != nullptr && view.is_contiguous_row_major();
}

bool is_batched_blas_compatible_f32_row_major(const TensorView &view) {
  if (view.rank() < 3 || view.device() != Device::CPU ||
      view.dtype() != DType::F32 || view.data() == nullptr) {
    return false;
  }
  if (view.stride_bytes(view.rank() - 1) !=
      static_cast<int64_t>(sizeof(float))) {
    return false;
  }
  if (view.stride_bytes(view.rank() - 2) <
      view.shape().dim(view.rank() - 1) *
          static_cast<int64_t>(sizeof(float))) {
    return false;
  }
  for (size_t axis = view.rank() - 2; axis > 0; --axis) {
    const int64_t required = view.dim(axis) * view.stride_bytes(axis);
    if (view.stride_bytes(axis - 1) < required) {
      return false;
    }
  }
  return true;
}

float *prefix_matrix_ptr(TensorView &view, uint64_t prefix, int64_t rows,
                         int64_t cols) {
  (void)rows;
  (void)cols;
  auto *base = reinterpret_cast<uint8_t *>(view.data());
  return reinterpret_cast<float *>(
      base + view_geometry::prefix_byte_offset(view, prefix, 2));
}

const float *prefix_matrix_ptr(const TensorView &view, uint64_t prefix,
                               int64_t rows, int64_t cols) {
  (void)rows;
  (void)cols;
  auto *base = reinterpret_cast<const uint8_t *>(view.data());
  return reinterpret_cast<const float *>(
      base + view_geometry::prefix_byte_offset(view, prefix, 2));
}

int leading_dim_f32(const TensorView &view) {
  return static_cast<int>(view.stride_bytes(view.rank() - 2) / sizeof(float));
}

class OpenBlasPluginBackend final : public DeviceBackend {
public:
  Device device() const override { return Device::CPU; }

  void *alloc(uint64_t bytes, uint32_t alignment) override {
    return cpu_backend_.alloc(bytes, alignment);
  }

  void free(void *ptr) override { cpu_backend_.free(ptr); }

  DeviceMemoryInfo memory_info() const override { return {}; }

  uint32_t precision_variants() const override {
    return LITNICE_BACKEND_PRECISION_F32;
  }

  void copy_host2device(void *dst, const void *src, uint64_t bytes) override {
    cpu_backend_.copy_host2device(dst, src, bytes);
  }

  void copy_device2host(void *dst, const void *src, uint64_t bytes) override {
    cpu_backend_.copy_device2host(dst, src, bytes);
  }

  void copy(const TensorView &src, TensorView &dst) override {
    cpu_backend_.copy(src, dst);
  }

  void cast(const TensorView &src, TensorView &dst) override {
    cpu_backend_.cast(src, dst);
  }

  void fill(TensorView &t, float v) override { cpu_backend_.fill(t, v); }

  void add(const TensorView &a, const TensorView &b, TensorView &out) override {
    cpu_backend_.add(a, b, out);
  }

  void add_inplace(TensorView &a, const TensorView &b) override {
    cpu_backend_.add_inplace(a, b);
  }

  void add_bias_rowwise(const TensorView &x, const TensorView &bias_1xC,
                        TensorView &out) override {
    cpu_backend_.add_bias_rowwise(x, bias_1xC, out);
  }

  void add_bias_relu_rowwise(const TensorView &x, const TensorView &bias_1xC,
                             TensorView &out) override {
    cpu_backend_.add_bias_relu_rowwise(x, bias_1xC, out);
  }

  void add_bias_relu_rowwise_inplace(TensorView &x,
                                     const TensorView &bias_1xC) override {
    cpu_backend_.add_bias_relu_rowwise_inplace(x, bias_1xC);
  }

  void mul_scalar(const TensorView &x, float s, TensorView &out) override {
    cpu_backend_.mul_scalar(x, s, out);
  }

  float sum_squares_f32(const TensorView &x) override {
    return cpu_backend_.sum_squares_f32(x);
  }

  void relu(const TensorView &x, TensorView &out) override {
    cpu_backend_.relu(x, out);
  }

  void relu_backward(const TensorView &preact, const TensorView &dout,
                     TensorView &dx) override {
    cpu_backend_.relu_backward(preact, dout, dx);
  }

  void relu_backward_inplace(const TensorView &preact,
                             TensorView &dout_dx) override {
    cpu_backend_.relu_backward_inplace(preact, dout_dx);
  }

  void add_bias_gelu_rowwise(const TensorView &x, const TensorView &bias_1xC,
                             TensorView &pre, TensorView &out) override {
    cpu_backend_.add_bias_gelu_rowwise(x, bias_1xC, pre, out);
  }

  void gelu_backward(const TensorView &pre, const TensorView &dout,
                     TensorView &dx) override {
    cpu_backend_.gelu_backward(pre, dout, dx);
  }

  void row_sum(const TensorView &x, TensorView &out_1xC) override {
    cpu_backend_.row_sum(x, out_1xC);
  }

  void gemm(const TensorView &a, const TensorView &b,
            TensorView &out) override {
    if (!is_blas_compatible_f32_row_major(a) ||
        !is_blas_compatible_f32_row_major(b) ||
        !is_blas_compatible_f32_row_major(out)) {
      warn_cpu_fallback("gemm");
      cpu_backend_.gemm(a, b, out);
      return;
    }

    const int m = static_cast<int>(a.shape().dim(0));
    const int k = static_cast<int>(a.shape().dim(1));
    const int n = static_cast<int>(b.shape().dim(1));
    const int lda = leading_dim_f32(a);
    const int ldb = leading_dim_f32(b);
    const int ldc = leading_dim_f32(out);

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f,
                static_cast<const float *>(a.data()), lda,
                static_cast<const float *>(b.data()), ldb, 0.0f,
                static_cast<float *>(out.data()), ldc);
  }

  void gemm_ranked_matrix_rhs(const TensorView &a, const TensorView &b,
                              TensorView &out) override {
    if (!is_batched_blas_compatible_f32_row_major(a) ||
        !is_blas_compatible_f32_row_major(b) ||
        !is_batched_blas_compatible_f32_row_major(out)) {
      warn_cpu_fallback("gemm_ranked_matrix_rhs");
      cpu_backend_.gemm_ranked_matrix_rhs(a, b, out);
      return;
    }
    const int m = static_cast<int>(view_geometry::prefix_count(a, 2) *
                                   static_cast<uint64_t>(a.dim(a.rank() - 2)));
    const int k = static_cast<int>(a.dim(a.rank() - 1));
    const int n = static_cast<int>(b.dim(1));
    const int lda = leading_dim_f32(a);
    const int ldb = leading_dim_f32(b);
    const int ldc = leading_dim_f32(out);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f,
                static_cast<const float *>(a.data()), lda,
                static_cast<const float *>(b.data()), ldb, 0.0f,
                static_cast<float *>(out.data()), ldc);
  }

  void gemm_ranked_matrix_rhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) override {
    if (!is_batched_blas_compatible_f32_row_major(a) ||
        !is_blas_compatible_f32_row_major(b) ||
        !is_batched_blas_compatible_f32_row_major(out)) {
      warn_cpu_fallback("gemm_ranked_matrix_rhs_t");
      cpu_backend_.gemm_ranked_matrix_rhs_t(a, b, out);
      return;
    }
    const int m = static_cast<int>(view_geometry::prefix_count(a, 2) *
                                   static_cast<uint64_t>(a.dim(a.rank() - 2)));
    const int k = static_cast<int>(a.dim(a.rank() - 1));
    const int n = static_cast<int>(b.dim(0));
    const int lda = leading_dim_f32(a);
    const int ldb = leading_dim_f32(b);
    const int ldc = leading_dim_f32(out);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1.0f,
                static_cast<const float *>(a.data()), lda,
                static_cast<const float *>(b.data()), ldb, 0.0f,
                static_cast<float *>(out.data()), ldc);
  }

  void gemm_ranked_reduce_lhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) override {
    if (!is_contiguous_f32_row_major(a) || !is_contiguous_f32_row_major(b) ||
        !is_contiguous_f32_row_major(out)) {
      warn_cpu_fallback("gemm_ranked_reduce_lhs_t");
      cpu_backend_.gemm_ranked_reduce_lhs_t(a, b, out);
      return;
    }
    const int m = static_cast<int>(a.dim(a.rank() - 1));
    const int k = static_cast<int>(view_geometry::prefix_count(a, 2) *
                                   static_cast<uint64_t>(a.dim(a.rank() - 2)));
    const int n = static_cast<int>(b.dim(b.rank() - 1));
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, m, n, k, 1.0f,
                static_cast<const float *>(a.data()), m,
                static_cast<const float *>(b.data()), n, 0.0f,
                static_cast<float *>(out.data()), n);
  }

  void gemm_ranked_reduce_lhs_t_accumulate(const TensorView &a,
                                           const TensorView &b,
                                           TensorView &out) override {
    if (!is_contiguous_f32_row_major(a) || !is_contiguous_f32_row_major(b) ||
        !is_contiguous_f32_row_major(out)) {
      warn_cpu_fallback("gemm_ranked_reduce_lhs_t_accumulate");
      cpu_backend_.gemm_ranked_reduce_lhs_t_accumulate(a, b, out);
      return;
    }
    const int m = static_cast<int>(a.dim(a.rank() - 1));
    const int k = static_cast<int>(view_geometry::prefix_count(a, 2) *
                                   static_cast<uint64_t>(a.dim(a.rank() - 2)));
    const int n = static_cast<int>(b.dim(b.rank() - 1));
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, m, n, k, 1.0f,
                static_cast<const float *>(a.data()), m,
                static_cast<const float *>(b.data()), n, 1.0f,
                static_cast<float *>(out.data()), n);
  }

  void gemm_batched(const TensorView &a, const TensorView &b,
                    TensorView &out) override {
    if (is_batched_blas_compatible_f32_row_major(a) &&
        is_batched_blas_compatible_f32_row_major(b) &&
        is_batched_blas_compatible_f32_row_major(out)) {
      const uint64_t prefix_count = view_geometry::prefix_count(a, 2);
      const int m = static_cast<int>(a.dim(a.rank() - 2));
      const int k = static_cast<int>(a.dim(a.rank() - 1));
      const int n = static_cast<int>(b.dim(b.rank() - 1));
      const int lda = leading_dim_f32(a);
      const int ldb = leading_dim_f32(b);
      const int ldc = leading_dim_f32(out);
      for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f,
            prefix_matrix_ptr(a, prefix, a.dim(a.rank() - 2), a.dim(a.rank() - 1)),
            lda,
            prefix_matrix_ptr(b, prefix, b.dim(b.rank() - 2), b.dim(b.rank() - 1)),
            ldb, 0.0f,
            prefix_matrix_ptr(out, prefix, out.dim(out.rank() - 2),
                              out.dim(out.rank() - 1)),
            ldc);
      }
      return;
    }
    warn_cpu_fallback("gemm_batched");
    cpu_backend_.gemm_batched(a, b, out);
  }

  void gemm_batched_lhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) override {
    if (is_batched_blas_compatible_f32_row_major(a) &&
        is_batched_blas_compatible_f32_row_major(b) &&
        is_batched_blas_compatible_f32_row_major(out)) {
      const uint64_t prefix_count = view_geometry::prefix_count(a, 2);
      const int m = static_cast<int>(a.dim(a.rank() - 1));
      const int k = static_cast<int>(a.dim(a.rank() - 2));
      const int n = static_cast<int>(b.dim(b.rank() - 1));
      const int lda = leading_dim_f32(a);
      const int ldb = leading_dim_f32(b);
      const int ldc = leading_dim_f32(out);
      for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
        cblas_sgemm(
            CblasRowMajor, CblasTrans, CblasNoTrans, m, n, k, 1.0f,
            prefix_matrix_ptr(a, prefix, a.dim(a.rank() - 2), a.dim(a.rank() - 1)),
            lda,
            prefix_matrix_ptr(b, prefix, b.dim(b.rank() - 2), b.dim(b.rank() - 1)),
            ldb, 0.0f,
            prefix_matrix_ptr(out, prefix, out.dim(out.rank() - 2),
                              out.dim(out.rank() - 1)),
            ldc);
      }
      return;
    }
    warn_cpu_fallback("gemm_batched_lhs_t");
    cpu_backend_.gemm_batched_lhs_t(a, b, out);
  }

  void gemm_batched_rhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) override {
    if (is_batched_blas_compatible_f32_row_major(a) &&
        is_batched_blas_compatible_f32_row_major(b) &&
        is_batched_blas_compatible_f32_row_major(out)) {
      const uint64_t prefix_count = view_geometry::prefix_count(a, 2);
      const int m = static_cast<int>(a.dim(a.rank() - 2));
      const int k = static_cast<int>(a.dim(a.rank() - 1));
      const int n = static_cast<int>(b.dim(b.rank() - 2));
      const int lda = leading_dim_f32(a);
      const int ldb = leading_dim_f32(b);
      const int ldc = leading_dim_f32(out);
      for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1.0f,
            prefix_matrix_ptr(a, prefix, a.dim(a.rank() - 2), a.dim(a.rank() - 1)),
            lda,
            prefix_matrix_ptr(b, prefix, b.dim(b.rank() - 2), b.dim(b.rank() - 1)),
            ldb, 0.0f,
            prefix_matrix_ptr(out, prefix, out.dim(out.rank() - 2),
                              out.dim(out.rank() - 1)),
            ldc);
      }
      return;
    }
    warn_cpu_fallback("gemm_batched_rhs_t");
    cpu_backend_.gemm_batched_rhs_t(a, b, out);
  }

  void transpose(const TensorView &x, TensorView &out) override {
    cpu_backend_.transpose(x, out);
  }

  void layernorm_forward(const TensorView &x, const TensorView &gamma_1xC,
                         const TensorView &beta_1xC, TensorView &out) override {
    cpu_backend_.layernorm_forward(x, gamma_1xC, beta_1xC, out);
  }

  void layernorm_backward(const TensorView &x, const TensorView &gamma_1xC,
                          const TensorView &dout, TensorView &dx,
                          TensorView &dgamma_1xC,
                          TensorView &dbeta_1xC) override {
    cpu_backend_.layernorm_backward(x, gamma_1xC, dout, dx, dgamma_1xC,
                                    dbeta_1xC);
  }

  void embedding_lookup(const TensorView &table, const TensorView &ids,
                        TensorView &out) override {
    cpu_backend_.embedding_lookup(table, ids, out);
  }

  void accumulate_embedding_grads(const TensorView &ids,
                                  const TensorView &d_cur,
                                  TensorView &d_tok) override {
    cpu_backend_.accumulate_embedding_grads(ids, d_cur, d_tok);
  }

  void cross_entropy_mean(const TensorView &logits, const TensorView &targets,
                          TensorView &out_loss) override {
    cpu_backend_.cross_entropy_mean(logits, targets, out_loss);
  }

  void cross_entropy_mean_backward_inplace(TensorView &logits,
                                           const TensorView &targets,
                                           TensorView &out_loss) override {
    cpu_backend_.cross_entropy_mean_backward_inplace(logits, targets, out_loss);
  }

  float read_scalar_f32(const TensorView &x) override {
    return cpu_backend_.read_scalar_f32(x);
  }

  void backward_from_logits_targets(TensorView &logits,
                                    const TensorView &targets) override {
    cpu_backend_.backward_from_logits_targets(logits, targets);
  }

  void softmax_rows(const TensorView &x, TensorView &out) override {
    cpu_backend_.softmax_rows(x, out);
  }

  void softmax_backward_rows(const TensorView &softmax, const TensorView &dout,
                             TensorView &dx) override {
    cpu_backend_.softmax_backward_rows(softmax, dout, dx);
  }

  void scaled_causal_softmax_rows(const TensorView &scores, float scale,
                                  TensorView &out) override {
    cpu_backend_.scaled_causal_softmax_rows(scores, scale, out);
  }

  bool supports_exec_context_iteration() const override { return false; }

  void start_exec_context_iteration() override {
    throw std::runtime_error(
        "openblas_plugin: exec context iteration is not supported");
  }

  void finish_exec_context_iteration() override {
    throw std::runtime_error(
        "openblas_plugin: exec context iteration is not supported");
  }

  void start_exec_context_group() override {
    throw std::runtime_error(
        "openblas_plugin: exec context group is not supported");
  }

  void finish_exec_context_group() override {
    throw std::runtime_error(
        "openblas_plugin: exec context group is not supported");
  }

  void gemm_batched_exec_context(const TensorView &, const TensorView &,
                                 TensorView &) override {
    throw std::runtime_error(
        "openblas_plugin: exec context batched gemm is not supported");
  }

  void gemm_batched_rhs_t_exec_context(const TensorView &, const TensorView &,
                                       TensorView &) override {
    throw std::runtime_error(
        "openblas_plugin: exec context rhs-transposed batched gemm is not supported");
  }

  void gemm_batched_lhs_t_exec_context(const TensorView &, const TensorView &,
                                       TensorView &) override {
    throw std::runtime_error(
        "openblas_plugin: exec context lhs-transposed batched gemm is not supported");
  }

  void scaled_causal_softmax_rows_exec_context(
      const TensorView &, float, TensorView &) override {
    throw std::runtime_error(
        "openblas_plugin: exec context causal softmax is not supported");
  }

  void softmax_backward_causal_rows_exec_context(
      const TensorView &, const TensorView &, TensorView &) override {
    throw std::runtime_error(
        "openblas_plugin: exec context causal softmax backward is not supported");
  }

  void softmax_backward_causal_rows(const TensorView &softmax,
                                    const TensorView &dout,
                                    TensorView &dx) override {
    cpu_backend_.softmax_backward_causal_rows(softmax, dout, dx);
  }

  void apply_causal_mask_inplace(TensorView &scores,
                                 float neg_inf = -1e9f) override {
    cpu_backend_.apply_causal_mask_inplace(scores, neg_inf);
  }

  void rotary_embedding_inplace(TensorView &x, int64_t n_heads, float base,
                                bool inverse, int64_t first_position) override {
    cpu_backend_.rotary_embedding_inplace(x, n_heads, base, inverse, first_position);
  }

  void adamw_step(TensorView &params, const TensorView &grads, TensorView &m,
                  TensorView &v, uint64_t step, float learning_rate,
                  float beta1, float beta2, float weight_decay,
                  bool apply_weight_decay) override {
    cpu_backend_.adamw_step(params, grads, m, v, step, learning_rate, beta1,
                            beta2, weight_decay, apply_weight_decay);
  }

  bool is_file2device_read_supported() const override {
    return cpu_backend_.is_file2device_read_supported();
  }

  void read_file2device(const std::string &path, void *dst, uint64_t size,
                        uint64_t file_offset) override {
    cpu_backend_.read_file2device(path, dst, size, file_offset);
  }

private:
  DefaultCpuBackend cpu_backend_;
};

struct OpenBlasPluginTraits {
  static constexpr const char *kName = "openblas plugin";
  static DeviceBackend *create(uint32_t device) {
    if (static_cast<Device>(device) != Device::CPU) {
      throw std::runtime_error("openblas_plugin: only cpu device is supported");
    }
    return new OpenBlasPluginBackend();
  }
};

} // namespace

extern "C" const LitniceBackendApiV1 *litnice_backend_get_api(void) {
  return backend_c_adapter::api<OpenBlasPluginTraits>();
}
