// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "cuda_backend.hpp"
#include "cublas_gemm.hpp"
#include "cublaslt_linear.hpp"
#include "cuda_kernel_launchers.hpp"
#include "cuda_tensor_view.hpp"
#include "cudnn_attention.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <litnicelm_utils/checks.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuda_cublas_plugin {

// The math mode of every cuBLAS handle: FP32 math for FP32 GEMMs (no TF32),
// and every reduction in the compute type (FP32) even when the output is
// BF16; by default cuBLAS may reduce split-K partials in the output type,
// which put unaligned BF16 GEMMs ~40x outside their FP32-accumulation error.
inline constexpr cublasMath_t kCublasMathMode = static_cast<cublasMath_t>(
    CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);

namespace {

class CuBlasPluginBackend final : public DeviceBackend {
  struct CudaExecutionLane {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaEvent_t done = nullptr;
  };

public:
  CuBlasPluginBackend() {
    check_cublas(cublasCreate(&handle_), "cublasCreate");
    const cublasStatus_t math_status =
        cublasSetMathMode(handle_, kCublasMathMode);
    if (math_status != CUBLAS_STATUS_SUCCESS) {
      cublasDestroy(handle_);
      handle_ = nullptr;
      check_cublas(math_status, "cublasSetMathMode");
    }
  }

  ~CuBlasPluginBackend() override {
    destroy_timing_events();
    for (CudaExecutionLane &lane : exec_lanes_) {
      if (lane.cublas != nullptr) {
        cublasDestroy(lane.cublas);
      }
      if (lane.done != nullptr) {
        cudaEventDestroy(lane.done);
      }
      if (lane.stream != nullptr) {
        cudaStreamDestroy(lane.stream);
      }
    }
    if (exec_ready_event_ != nullptr) {
      cudaEventDestroy(exec_ready_event_);
    }
    if (handle_ != nullptr) {
      cublasDestroy(handle_);
    }
    if (scratch_loss_ != nullptr) {
      cudaFree(scratch_loss_);
    }
    if (layernorm_row_stats_ != nullptr) {
      cudaFree(layernorm_row_stats_);
    }
  }

  Device device() const override { return Device::GPU; }

  void *alloc(uint64_t bytes, uint32_t alignment) override {
    if (bytes == 0) {
      return nullptr;
    }
    if (!is_power_of_two(alignment)) {
      throw std::invalid_argument("cuda_cublas_plugin: invalid allocation alignment");
    }
    void *ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, static_cast<size_t>(bytes)), "cudaMalloc");
    return ptr;
  }

  void free(void *ptr) override {
    if (ptr == nullptr) {
      return;
    }
    check_cuda(cudaFree(ptr), "cudaFree");
  }

  DeviceMemoryInfo memory_info() const override {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    const cudaError_t status = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (status != cudaSuccess) {
      return {};
    }
    return DeviceMemoryInfo{true, static_cast<uint64_t>(free_bytes),
                            static_cast<uint64_t>(total_bytes)};
  }

  // Every op that takes activations has an <op>_bf16act kernel (the op
  // test's --bf16act run covers each one).
  uint32_t precision_variants() const override {
    return kPrecisionVariantF32 | kPrecisionVariantBf16Act;
  }

  void copy_host2device(void *dst, const void *src, uint64_t bytes) override {
    if (bytes == 0) {
      return;
    }
    checker().check(CheckKind::Layout, dst != nullptr && src != nullptr,
                    "cuda_cublas_plugin", "copy_host2device null pointer");
    check_cuda(cudaMemcpy(dst, src, static_cast<size_t>(bytes),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy(host_to_device)");
  }

  void copy_device2host(void *dst, const void *src, uint64_t bytes) override {
    if (bytes == 0) {
      return;
    }
    checker().check(CheckKind::Layout, dst != nullptr && src != nullptr,
                    "cuda_cublas_plugin", "copy_device2host null pointer");
    check_cuda(cudaMemcpy(dst, src, static_cast<size_t>(bytes),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy(device_to_host)");
  }

  void copy(const TensorView &src, TensorView &dst) override {
    check_cuda_row_major(src, "copy(src)");
    check_cuda_row_major(dst, "copy(dst)");
    copy_tensor_2d(src, dst, cudaMemcpyDeviceToDevice, "cudaMemcpy2D(copy)");
  }

  void cast(const TensorView &src, TensorView &dst) override {
    check_cuda_row_major(src, {DType::F32, DType::BF16}, "cast(src)");
    check_cuda_row_major(dst, {DType::F32, DType::BF16}, "cast(dst)");
    checker().check(CheckKind::Contract,
                    tensor_rows(src) == tensor_rows(dst) &&
                        tensor_cols(src) == tensor_cols(dst),
                    "cuda_cublas_plugin", "cast shape mismatch");
    if (tensor_rows(dst) == 0 || tensor_cols(dst) == 0) {
      return;
    }
    if (src.dtype() == DType::F32 && dst.dtype() == DType::BF16) {
      launch_cast_f32_to_bf16(src, dst);
    } else if (src.dtype() == DType::BF16 && dst.dtype() == DType::F32) {
      launch_cast_bf16_to_f32(src, dst);
    } else {
      checker().check(CheckKind::Capability, false, "cuda_cublas_plugin",
                      "cast supports F32 -> BF16 and BF16 -> F32");
    }
  }

  // Elementwise ops pick their variant from the activation operand and
  // check every operand against that variant: activations in its
  // activation dtype, parameters and parameter gradients F32.
  void fill(TensorView &t, float v) override {
    const PrecisionVariant variant = precision_variant_of(t);
    check_cuda_row_major(t, {activation_dtype(variant)}, "fill");
    if (tensor_rows(t) == 0 || tensor_cols(t) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act ? launch_fill_bf16act(t, v)
                                : launch_fill_f32(t, v);
  }

  void add(const TensorView &a, const TensorView &b, TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(a);
    const DType act = activation_dtype(variant);
    const bool position_table =
        a.rank() == 3 && b.rank() == 2 && out.rank() == 3 &&
        a.dim(1) == b.dim(0) && a.dim(2) == b.dim(1) &&
        out.dim(0) == a.dim(0) && out.dim(1) == a.dim(1) &&
        out.dim(2) == a.dim(2);
    check_cuda_row_major(a, {act}, "add(a)");
    // [B, S, D] + [S, D]: b is the F32 position table.
    check_cuda_row_major(b, {position_table ? DType::F32 : act}, "add(b)");
    check_cuda_row_major(out, {act}, "add(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    if (position_table) {
      variant == PrecisionVariant::Bf16Act
          ? launch_add_batch_seq_plus_pos_bf16act(a, b, out, a.dim(1))
          : launch_add_batch_seq_plus_pos_f32(a, b, out, a.dim(1));
      return;
    }
    variant == PrecisionVariant::Bf16Act ? launch_add_bf16act(a, b, out)
                                : launch_add_f32(a, b, out);
  }

  // a: an F32 parameter gradient (or any F32 tensor); b: the activation
  // gradient added into it.
  void add_inplace(TensorView &a, const TensorView &b) override {
    const PrecisionVariant variant = precision_variant_of(b);
    check_cuda_row_major(a, {DType::F32}, "add_inplace(a)");
    check_cuda_row_major(b, {activation_dtype(variant)}, "add_inplace(b)");
    if (tensor_rows(a) == 0 || tensor_cols(a) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act ? launch_add_inplace_bf16act(a, b)
                                : launch_add_inplace_f32(a, b);
  }

  void add_bias_rowwise(const TensorView &x, const TensorView &bias_1xC,
                        TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(x);
    check_cuda_row_major(x, {activation_dtype(variant)}, "add_bias_rowwise(x)");
    check_cuda_row_major(bias_1xC, {DType::F32}, "add_bias_rowwise(bias)");
    check_cuda_row_major(out, {activation_dtype(variant)},
                         "add_bias_rowwise(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_add_bias_rowwise_bf16act(x, bias_1xC, out)
        : launch_add_bias_rowwise_f32(x, bias_1xC, out);
  }

  void add_bias_relu_rowwise(const TensorView &x, const TensorView &bias_1xC,
                             TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(x);
    check_cuda_row_major(x, {activation_dtype(variant)},
                         "add_bias_relu_rowwise(x)");
    check_cuda_row_major(bias_1xC, {DType::F32}, "add_bias_relu_rowwise(bias)");
    check_cuda_row_major(out, {activation_dtype(variant)},
                         "add_bias_relu_rowwise(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_add_bias_relu_rowwise_bf16act(x, bias_1xC, out)
        : launch_add_bias_relu_rowwise_f32(x, bias_1xC, out);
  }

  void add_bias_relu_rowwise_inplace(TensorView &x,
                                     const TensorView &bias_1xC) override {
    const PrecisionVariant variant = precision_variant_of(x);
    check_cuda_row_major(x, {activation_dtype(variant)},
                         "add_bias_relu_rowwise_inplace(x)");
    check_cuda_row_major(bias_1xC, {DType::F32},
                         "add_bias_relu_rowwise_inplace(bias)");
    if (tensor_rows(x) == 0 || tensor_cols(x) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_add_bias_relu_rowwise_inplace_bf16act(x, bias_1xC)
        : launch_add_bias_relu_rowwise_inplace_f32(x, bias_1xC);
  }

  void mul_scalar(const TensorView &x, float s, TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(x);
    check_cuda_row_major(x, {activation_dtype(variant)}, "mul_scalar(x)");
    check_cuda_row_major(out, {activation_dtype(variant)}, "mul_scalar(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act ? launch_mul_scalar_bf16act(x, s, out)
                                : launch_mul_scalar_f32(x, s, out);
  }

  float sum_squares_f32(const TensorView &x) override {
    check_cuda_row_major(x, {DType::F32}, "sum_squares_f32(x)");
    if (tensor_rows(x) == 0 || tensor_cols(x) == 0) {
      return 0.0f;
    }
    float *device_sum_sq = nullptr;
    check_cuda(cudaMalloc(&device_sum_sq, sizeof(float)),
               "cudaMalloc(sum_squares_f32)");
    check_cuda(cudaMemset(device_sum_sq, 0, sizeof(float)),
               "cudaMemset(sum_squares_f32)");
    launch_sum_squares_f32(x, device_sum_sq);
    float host_sum_sq = 0.0f;
    copy_device2host(&host_sum_sq, device_sum_sq, sizeof(float));
    check_cuda(cudaFree(device_sum_sq), "cudaFree(sum_squares_f32)");
    return host_sum_sq;
  }

  void relu(const TensorView &x, TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(x);
    check_cuda_row_major(x, {activation_dtype(variant)}, "relu(x)");
    check_cuda_row_major(out, {activation_dtype(variant)}, "relu(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act ? launch_relu_bf16act(x, out)
                                : launch_relu_f32(x, out);
  }

  void relu_backward(const TensorView &preact, const TensorView &dout,
                     TensorView &dx) override {
    const PrecisionVariant variant = precision_variant_of(preact);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(preact, {act}, "relu_backward(preact)");
    check_cuda_row_major(dout, {act}, "relu_backward(dout)");
    check_cuda_row_major(dx, {act}, "relu_backward(dx)");
    if (tensor_rows(dx) == 0 || tensor_cols(dx) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act ? launch_relu_backward_bf16act(preact, dout, dx)
                                : launch_relu_backward_f32(preact, dout, dx);
  }

  void relu_backward_inplace(const TensorView &preact,
                             TensorView &dout_dx) override {
    const PrecisionVariant variant = precision_variant_of(preact);
    check_cuda_row_major(preact, {activation_dtype(variant)},
                         "relu_backward_inplace(preact)");
    check_cuda_row_major(dout_dx, {activation_dtype(variant)},
                         "relu_backward_inplace(dout_dx)");
    if (tensor_rows(dout_dx) == 0 || tensor_cols(dout_dx) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_relu_backward_inplace_bf16act(preact, dout_dx)
        : launch_relu_backward_inplace_f32(preact, dout_dx);
  }

  void add_bias_gelu_rowwise(const TensorView &x, const TensorView &bias_1xC,
                             TensorView &pre, TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(x);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(x, {act}, "add_bias_gelu_rowwise(x)");
    check_cuda_row_major(bias_1xC, {DType::F32}, "add_bias_gelu_rowwise(bias)");
    if (pre.data() != nullptr) {
      check_cuda_row_major(pre, {act}, "add_bias_gelu_rowwise(pre)");
    }
    check_cuda_row_major(out, {act}, "add_bias_gelu_rowwise(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_add_bias_gelu_rowwise_bf16act(x, bias_1xC, pre, out)
        : launch_add_bias_gelu_rowwise_f32(x, bias_1xC, pre, out);
  }

  void gelu_backward(const TensorView &pre, const TensorView &dout,
                     TensorView &dx) override {
    const PrecisionVariant variant = precision_variant_of(pre);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(pre, {act}, "gelu_backward(pre)");
    check_cuda_row_major(dout, {act}, "gelu_backward(dout)");
    check_cuda_row_major(dx, {act}, "gelu_backward(dx)");
    if (tensor_rows(dx) == 0 || tensor_cols(dx) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_gelu_backward_bf16act(pre, dout, dx)
        : launch_gelu_backward_f32(pre, dout, dx);
  }

  void row_sum(const TensorView &x, TensorView &out_1xC) override {
    // x is an activation gradient; out_1xC a bias gradient (F32).
    const PrecisionVariant variant = precision_variant_of(x);
    check_cuda_row_major(x, {activation_dtype(variant)}, "row_sum(x)");
    check_cuda_row_major(out_1xC, {DType::F32}, "row_sum(out)");
    if (tensor_rows(x) == 0 || tensor_cols(x) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act ? launch_row_sum_bf16act(x, out_1xC)
                                : launch_row_sum_f32(x, out_1xC);
  }

  void gemm(const TensorView &a, const TensorView &b,
            TensorView &out) override {
    cublas_gemm(handle_, a, b, out);
  }

  void gemm_ranked_matrix_rhs(const TensorView &a, const TensorView &b,
                              TensorView &out) override {
    cublas_gemm_ranked_matrix_rhs(handle_, a, b, out);
  }

  void gemm_ranked_matrix_rhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) override {
    cublas_gemm_ranked_matrix_rhs_t(handle_, a, b, out);
  }

  void gemm_ranked_reduce_lhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) override {
    cublas_gemm_ranked_reduce_lhs_t(handle_, a, b, out);
  }

  void gemm_ranked_reduce_lhs_t_accumulate(const TensorView &a,
                                           const TensorView &b,
                                           TensorView &out) override {
    cublas_gemm_ranked_reduce_lhs_t_accumulate(handle_, a, b, out);
  }

  void gemm_batched(const TensorView &a, const TensorView &b,
                    TensorView &out) override {
    cublas_gemm_batched(handle_, a, b, out);
  }

  void gemm_batched_lhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) override {
    cublas_gemm_batched_lhs_t(handle_, a, b, out);
  }

  void gemm_batched_rhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) override {
    cublas_gemm_batched_rhs_t(handle_, a, b, out);
  }

  void transpose(const TensorView &x, TensorView &out) override {
    check_cuda_row_major(x, {DType::F32}, "transpose(x)");
    check_cuda_row_major(out, {DType::F32}, "transpose(out)");
    checker().check(CheckKind::Contract, x.data() != out.data(),
                    "cuda_cublas_plugin",
                    "transpose requires distinct input and output buffers");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    launch_transpose(x, out);
  }

  void layernorm_forward(const TensorView &x, const TensorView &gamma_1xC,
                         const TensorView &beta_1xC, TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(x);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(x, {act}, "layernorm_forward(x)");
    check_cuda_row_major(gamma_1xC, {DType::F32}, "layernorm_forward(gamma)");
    check_cuda_row_major(beta_1xC, {DType::F32}, "layernorm_forward(beta)");
    check_cuda_row_major(out, {act}, "layernorm_forward(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_layernorm_forward_bf16act(x, gamma_1xC, beta_1xC, out)
        : launch_layernorm_forward_f32(x, gamma_1xC, beta_1xC, out);
  }

  void layernorm_backward(const TensorView &x, const TensorView &gamma_1xC,
                          const TensorView &dout, TensorView &dx,
                          TensorView &dgamma_1xC,
                          TensorView &dbeta_1xC) override {
    const PrecisionVariant variant = precision_variant_of(x);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(x, {act}, "layernorm_backward(x)");
    check_cuda_row_major(gamma_1xC, {DType::F32}, "layernorm_backward(gamma)");
    check_cuda_row_major(dout, {act}, "layernorm_backward(dout)");
    check_cuda_row_major(dx, {act}, "layernorm_backward(dx)");
    check_cuda_row_major(dgamma_1xC, {DType::F32},
                         "layernorm_backward(dgamma)");
    check_cuda_row_major(dbeta_1xC, {DType::F32}, "layernorm_backward(dbeta)");
    if (tensor_rows(x) == 0 || tensor_cols(x) == 0) {
      check_cuda(cudaMemset(dgamma_1xC.data(), 0,
                            static_cast<size_t>(row_bytes(dgamma_1xC))),
                 "cudaMemset(layernorm_backward(dgamma))");
      check_cuda(cudaMemset(dbeta_1xC.data(), 0,
                            static_cast<size_t>(row_bytes(dbeta_1xC))),
                 "cudaMemset(layernorm_backward(dbeta))");
      return;
    }
    float *row_stats = layernorm_row_stats(tensor_rows(x));
    if (variant == PrecisionVariant::Bf16Act) {
      launch_layernorm_backward_bf16act(x, gamma_1xC, dout, dx, row_stats);
      launch_layernorm_param_grads_bf16act(x, dout, row_stats, dgamma_1xC,
                                           dbeta_1xC);
    } else {
      launch_layernorm_backward_f32(x, gamma_1xC, dout, dx, row_stats);
      launch_layernorm_param_grads_f32(x, dout, row_stats, dgamma_1xC,
                                       dbeta_1xC);
    }
  }

  void embedding_lookup(const TensorView &table, const TensorView &ids,
                        TensorView &out) override {
    // The table is a parameter (F32); out the gathered activations.
    const PrecisionVariant variant = precision_variant_of(out);
    check_cuda_row_major(table, {DType::F32}, "embedding_lookup(table)");
    check_cuda_row_major(ids, {DType::I32}, "embedding_lookup(ids)");
    check_cuda_row_major(out, {activation_dtype(variant)},
                         "embedding_lookup(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_embedding_lookup_bf16act(table, ids, out)
        : launch_embedding_lookup_f32(table, ids, out);
  }

  void accumulate_embedding_grads(const TensorView &ids,
                                  const TensorView &d_cur,
                                  TensorView &d_tok) override {
    // d_cur: the activation gradient; d_tok: the table's gradient (F32).
    const PrecisionVariant variant = precision_variant_of(d_cur);
    check_cuda_row_major(ids, {DType::I32},
                         "accumulate_embedding_grads(ids)");
    check_cuda_row_major(d_cur, {activation_dtype(variant)},
                         "accumulate_embedding_grads(d_cur)");
    check_cuda_row_major(d_tok, {DType::F32},
                         "accumulate_embedding_grads(d_tok)");
    if (tensor_rows(d_cur) == 0 || tensor_cols(d_cur) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_accumulate_embedding_grads_bf16act(ids, d_cur, d_tok)
        : launch_accumulate_embedding_grads_f32(ids, d_cur, d_tok);
  }

  void cross_entropy_mean(const TensorView &logits, const TensorView &targets,
                          TensorView &out_loss) override {
    const PrecisionVariant variant = precision_variant_of(logits);
    check_cuda_row_major(logits, {activation_dtype(variant)},
                         "cross_entropy_mean(logits)");
    check_cuda_row_major(targets, {DType::I32}, "cross_entropy_mean(targets)");
    check_cuda_row_major(out_loss, {DType::F32},
                         "cross_entropy_mean(out_loss)");
    check_cuda(cudaMemset(out_loss.data(), 0, sizeof(float)),
               "cudaMemset(cross_entropy_mean(out_loss))");
    if (tensor_rows(logits) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_cross_entropy_mean_bf16act(logits, targets, out_loss)
        : launch_cross_entropy_mean_f32(logits, targets, out_loss);
  }

  void cross_entropy_mean_backward_inplace(TensorView &logits,
                                           const TensorView &targets,
                                           TensorView &out_loss) override {
    const PrecisionVariant variant = precision_variant_of(logits);
    check_cuda_row_major(logits, {activation_dtype(variant)},
                         "cross_entropy_mean_backward_inplace(logits)");
    check_cuda_row_major(targets, {DType::I32},
                         "cross_entropy_mean_backward_inplace(targets)");
    check_cuda_row_major(out_loss, {DType::F32},
                         "cross_entropy_mean_backward_inplace(out_loss)");
    check_cuda(cudaMemset(out_loss.data(), 0, sizeof(float)),
               "cudaMemset(cross_entropy_mean_backward_inplace(out_loss))");
    variant == PrecisionVariant::Bf16Act
        ? launch_cross_entropy_mean_backward_inplace_bf16act(logits, targets,
                                                             out_loss)
        : launch_cross_entropy_mean_backward_inplace_f32(logits, targets,
                                                         out_loss);
  }

  float read_scalar_f32(const TensorView &x) override {
    check_cuda_row_major(x, {DType::F32}, "read_scalar_f32");
    float value = 0.0f;
    copy_device2host(&value, x.data(), sizeof(float));
    return value;
  }

  // The loss-and-gradient kernel with its loss going to a scratch scalar.
  void backward_from_logits_targets(TensorView &logits,
                                    const TensorView &targets) override {
    if (scratch_loss_ == nullptr) {
      check_cuda(cudaMalloc(&scratch_loss_, sizeof(float)),
                 "cudaMalloc(backward_from_logits_targets scratch loss)");
    }
    TensorView loss(Device::GPU, DType::F32, scratch_loss_, Shape{1, 1});
    cross_entropy_mean_backward_inplace(logits, targets, loss);
  }

  void softmax_rows(const TensorView &x, TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(x);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(x, {act}, "softmax_rows(x)");
    check_cuda_row_major(out, {act}, "softmax_rows(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act ? launch_softmax_rows_bf16act(x, out)
                                : launch_softmax_rows_f32(x, out);
  }

  void softmax_backward_rows(const TensorView &softmax, const TensorView &dout,
                             TensorView &dx) override {
    const PrecisionVariant variant = precision_variant_of(softmax);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(softmax, {act},
                         "softmax_backward_rows(softmax)");
    check_cuda_row_major(dout, {act}, "softmax_backward_rows(dout)");
    check_cuda_row_major(dx, {act}, "softmax_backward_rows(dx)");
    if (tensor_rows(dx) == 0 || tensor_cols(dx) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_softmax_backward_rows_bf16act(softmax, dout, dx)
        : launch_softmax_backward_rows_f32(softmax, dout, dx);
  }

  void scaled_causal_softmax_rows(const TensorView &scores, float scale,
                                  TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(scores);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(scores, {act},
                         "scaled_causal_softmax_rows(scores)");
    check_cuda_row_major(out, {act}, "scaled_causal_softmax_rows(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_scaled_causal_softmax_rows_bf16act(scores, scale, out)
        : launch_scaled_causal_softmax_rows_f32(scores, scale, out);
  }

  bool supports_exec_context_iteration() const override { return true; }

  void start_exec_context_iteration() override {
    ensure_exec_lanes();
    exec_lane_index_ = 0;
    active_exec_lane_index_ = 0;
    used_exec_lane_count_ = 0;
    has_active_exec_group_ = false;
    in_exec_iteration_ = true;

    check_cuda(cudaEventRecord(exec_ready_event_, 0),
               "cudaEventRecord(exec context ready)");
    for (CudaExecutionLane &lane : exec_lanes_) {
      check_cuda(cudaStreamWaitEvent(lane.stream, exec_ready_event_, 0),
                 "cudaStreamWaitEvent(exec context ready)");
    }
  }

  void finish_exec_context_iteration() override {
    checker().check(CheckKind::Contract, in_exec_iteration_,
                    "cuda_cublas_plugin",
                    "finish_exec_context_iteration without active iteration");
    checker().check(CheckKind::Contract, !has_active_exec_group_,
                    "cuda_cublas_plugin",
                    "finish_exec_context_iteration with active group");
    for (size_t lane_index = 0; lane_index < used_exec_lane_count_;
         ++lane_index) {
      CudaExecutionLane &lane = exec_lanes_[lane_index];
      check_cuda(cudaEventRecord(lane.done, lane.stream),
                 "cudaEventRecord(exec context done)");
      check_cuda(cudaStreamWaitEvent(0, lane.done, 0),
                 "cudaStreamWaitEvent(exec context done)");
    }
    in_exec_iteration_ = false;
  }

  void start_exec_context_group() override {
    checker().check(CheckKind::Contract, in_exec_iteration_,
                    "cuda_cublas_plugin",
                    "start_exec_context_group without active iteration");
    checker().check(CheckKind::Capability, !has_active_exec_group_,
                    "cuda_cublas_plugin",
                    "nested exec context groups are not supported");
    checker().check(CheckKind::Contract, !exec_lanes_.empty(),
                    "cuda_cublas_plugin", "no exec context lanes");
    active_exec_lane_index_ = exec_lane_index_ % exec_lanes_.size();
    used_exec_lane_count_ =
        std::max(used_exec_lane_count_, active_exec_lane_index_ + 1);
    has_active_exec_group_ = true;
  }

  void finish_exec_context_group() override {
    checker().check(CheckKind::Contract, has_active_exec_group_,
                    "cuda_cublas_plugin",
                    "finish_exec_context_group without active group");
    has_active_exec_group_ = false;
    ++exec_lane_index_;
  }

  void gemm_batched_exec_context(const TensorView &a, const TensorView &b,
                                 TensorView &out) override {
    cublas_gemm_batched(active_exec_lane().cublas, a, b, out);
  }

  void gemm_batched_lhs_t_exec_context(const TensorView &a,
                                       const TensorView &b,
                                       TensorView &out) override {
    cublas_gemm_batched_lhs_t(active_exec_lane().cublas, a, b, out);
  }

  void gemm_batched_rhs_t_exec_context(const TensorView &a,
                                       const TensorView &b,
                                       TensorView &out) override {
    cublas_gemm_batched_rhs_t(active_exec_lane().cublas, a, b, out);
  }

  void scaled_causal_softmax_rows_exec_context(
      const TensorView &scores, float scale, TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(scores);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(scores, {act},
                         "scaled_causal_softmax_rows_exec_context(scores)");
    check_cuda_row_major(out, {act},
                         "scaled_causal_softmax_rows_exec_context(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    CudaExecutionLane &lane = active_exec_lane();
    variant == PrecisionVariant::Bf16Act
        ? launch_scaled_causal_softmax_rows_bf16act(
              scores, scale, out, lane.stream)
        : launch_scaled_causal_softmax_rows_f32(
              scores, scale, out, lane.stream);
  }

  void softmax_backward_causal_rows_exec_context(const TensorView &softmax,
                                                 const TensorView &dout,
                                                 TensorView &dx) override {
    const PrecisionVariant variant = precision_variant_of(softmax);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(softmax, {act},
                         "softmax_backward_causal_rows_exec_context(softmax)");
    check_cuda_row_major(dout, {act},
                         "softmax_backward_causal_rows_exec_context(dout)");
    check_cuda_row_major(dx, {act},
                         "softmax_backward_causal_rows_exec_context(dx)");
    if (tensor_rows(dx) == 0 || tensor_cols(dx) == 0) {
      return;
    }
    CudaExecutionLane &lane = active_exec_lane();
    variant == PrecisionVariant::Bf16Act
        ? launch_softmax_backward_causal_rows_bf16act(
              softmax, dout, dx, lane.stream)
        : launch_softmax_backward_causal_rows_f32(
              softmax, dout, dx, lane.stream);
  }

  void softmax_backward_causal_rows(const TensorView &softmax,
                                    const TensorView &dout,
                                    TensorView &dx) override {
    const PrecisionVariant variant = precision_variant_of(softmax);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(softmax, {act},
                         "softmax_backward_causal_rows(softmax)");
    check_cuda_row_major(dout, {act},
                         "softmax_backward_causal_rows(dout)");
    check_cuda_row_major(dx, {act}, "softmax_backward_causal_rows(dx)");
    if (tensor_rows(dx) == 0 || tensor_cols(dx) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_softmax_backward_causal_rows_bf16act(softmax, dout, dx)
        : launch_softmax_backward_causal_rows_f32(softmax, dout, dx);
  }

  void apply_causal_mask_inplace(TensorView &scores,
                                 float neg_inf = -1e9f) override {
    const PrecisionVariant variant = precision_variant_of(scores);
    check_cuda_row_major(scores, {activation_dtype(variant)},
                         "apply_causal_mask_inplace");
    if (tensor_rows(scores) == 0 || tensor_cols(scores) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_apply_causal_mask_inplace_bf16act(scores, neg_inf)
        : launch_apply_causal_mask_inplace_f32(scores, neg_inf);
  }

  void rotary_embedding_inplace(TensorView &x, int64_t n_heads, float base,
                                bool inverse, int64_t first_position) override {
    const PrecisionVariant variant = precision_variant_of(x);
    check_cuda_row_major(x, {activation_dtype(variant)},
                         "rotary_embedding_inplace");
    if (tensor_rows(x) == 0 || tensor_cols(x) == 0) {
      return;
    }
    variant == PrecisionVariant::Bf16Act
        ? launch_rotary_embedding_inplace_bf16act(x, n_heads, base, inverse,
                                                  first_position)
        : launch_rotary_embedding_inplace_f32(x, n_heads, base, inverse,
                                              first_position);
  }

  uint32_t fused_ops() const override {
    return kFusedOpLinear | kFusedOpLinearGelu |
           (CudnnAttention::available() ? kFusedOpCausalAttentionBf16Act : 0u);
  }

  // cuBLASLt with the epilogue; the unfused ops when it has no algorithm
  // for the call or an operand is strided.
  void linear_forward(const TensorView &x, const TensorView &w,
                      const TensorView &bias, bool relu,
                      TensorView &out) override {
    const PrecisionVariant variant = precision_variant_of(x);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(x, {act}, "linear_forward(x)");
    check_cuda_row_major(w, {act}, "linear_forward(w)");
    check_cuda_row_major(bias, {DType::F32}, "linear_forward(bias)");
    check_cuda_row_major(out, {act}, "linear_forward(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    if (lt_linear().try_forward(x, w, bias, relu, out)) {
      return;
    }
    gemm_ranked_matrix_rhs(x, w, out);
    relu ? add_bias_relu_rowwise_inplace(out, bias)
         : add_bias_rowwise(out, bias, out);
  }

  void linear_forward_gelu(const TensorView &x, const TensorView &w,
                           const TensorView &bias, TensorView &out) override {
    TensorView no_aux;
    run_linear_forward_gelu(x, w, bias, out, no_aux);
  }

  void linear_forward_gelu_aux(const TensorView &x, const TensorView &w,
                               const TensorView &bias, TensorView &out,
                               TensorView &aux) override {
    check_cuda_row_major(aux, {activation_dtype(precision_variant_of(x))},
                         "linear_forward_gelu_aux(aux)");
    run_linear_forward_gelu(x, w, bias, out, aux);
  }

  // cuBLASLt with the DGELU epilogue; else the GEMM into dx and
  // gelu_backward in place.
  void linear_backward_input_dgelu(const TensorView &dy, const TensorView &w,
                                   const TensorView &aux,
                                   TensorView &dx) override {
    const PrecisionVariant variant = precision_variant_of(dy);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(dy, {act}, "linear_backward_input_dgelu(dy)");
    check_cuda_row_major(w, {act}, "linear_backward_input_dgelu(w)");
    check_cuda_row_major(aux, {act}, "linear_backward_input_dgelu(aux)");
    check_cuda_row_major(dx, {act}, "linear_backward_input_dgelu(dx)");
    if (tensor_rows(dx) == 0 || tensor_cols(dx) == 0) {
      return;
    }
    if (lt_linear().try_backward_input_dgelu(dy, w, aux, dx)) {
      return;
    }
    gemm_ranked_matrix_rhs_t(dy, w, dx);
    gelu_backward(aux, dx, dx);
  }

  void linear_backward_params(const TensorView &x, const TensorView &dy,
                              TensorView &dw, TensorView &dbias) override {
    run_linear_backward_params(x, dy, dw, dbias, /*accumulate=*/false);
  }

  void linear_backward_params_accumulate(const TensorView &x,
                                         const TensorView &dy, TensorView &dw,
                                         TensorView &dbias) override {
    run_linear_backward_params(x, dy, dw, dbias, /*accumulate=*/true);
  }

  void causal_attention_forward(const TensorView &qkv, int64_t n_heads,
                                float scale, TensorView &out,
                                TensorView &stats) override {
    if (qkv.dim(0) == 0 || qkv.dim(1) == 0) {
      return;
    }
    cudnn_attention().forward(qkv, n_heads, scale, out, stats);
  }

  void causal_attention_backward(const TensorView &qkv, const TensorView &out,
                                 const TensorView &dout,
                                 const TensorView &stats, int64_t n_heads,
                                 float scale, TensorView &dqkv) override {
    if (qkv.dim(0) == 0 || qkv.dim(1) == 0) {
      return;
    }
    cudnn_attention().backward(qkv, out, dout, stats, n_heads, scale, dqkv);
  }

  void adamw_step(TensorView &params, const TensorView &grads, TensorView &m,
                  TensorView &v, uint64_t step, float learning_rate,
                  float beta1, float beta2, float weight_decay,
                  bool apply_weight_decay) override {
    check_cuda_row_major(params, {DType::F32}, "adamw_step(params)");
    check_cuda_row_major(grads, {DType::F32}, "adamw_step(grads)");
    check_cuda_row_major(m, {DType::F32}, "adamw_step(m)");
    check_cuda_row_major(v, {DType::F32}, "adamw_step(v)");
    checker().check(CheckKind::Contract, step >= 1,
                    "cuda_cublas_plugin", "adamw_step step must be >= 1");
    checker().check(CheckKind::Contract,
                    tensor_rows(params) == tensor_rows(grads) &&
                        tensor_cols(params) == tensor_cols(grads),
                    "cuda_cublas_plugin",
                    "adamw_step params/grads shape mismatch");
    checker().check(CheckKind::Contract,
                    tensor_rows(params) == tensor_rows(m) &&
                        tensor_cols(params) == tensor_cols(m),
                    "cuda_cublas_plugin", "adamw_step params/m shape mismatch");
    checker().check(CheckKind::Contract,
                    tensor_rows(params) == tensor_rows(v) &&
                        tensor_cols(params) == tensor_cols(v),
                    "cuda_cublas_plugin", "adamw_step params/v shape mismatch");
    checker().check(CheckKind::Contract, learning_rate > 0.0f,
                    "cuda_cublas_plugin",
                    "adamw_step learning_rate must be > 0");
    checker().check(CheckKind::Contract, beta1 >= 0.0f && beta1 < 1.0f,
                    "cuda_cublas_plugin", "adamw_step beta1 must be in [0,1)");
    checker().check(CheckKind::Contract, beta2 >= 0.0f && beta2 < 1.0f,
                    "cuda_cublas_plugin", "adamw_step beta2 must be in [0,1)");
    if (tensor_rows(params) == 0 || tensor_cols(params) == 0) {
      return;
    }

    const double t = static_cast<double>(step);
    const float b1_corr =
        1.0f - static_cast<float>(std::pow(static_cast<double>(beta1), t));
    const float b2_corr =
        1.0f - static_cast<float>(std::pow(static_cast<double>(beta2), t));
    checker().check(CheckKind::Numeric, b1_corr > 0.0f && b2_corr > 0.0f,
                    "cuda_cublas_plugin", "adamw_step invalid bias correction");

    launch_adamw_step(params, grads, m, v, learning_rate, beta1, beta2,
                      weight_decay, 1.0f / b1_corr, 1.0f / b2_corr,
                      apply_weight_decay ? 1u : 0u);
  }

  bool is_file2device_read_supported() const override { return true; }

  void read_file2device(const std::string &path, void *dst, uint64_t size,
                        uint64_t file_offset) override {
    if (size == 0) {
      return;
    }
    std::vector<uint8_t> host_buffer(static_cast<size_t>(size));
    cpu_backend_.read_file2device(path, host_buffer.data(), size, file_offset);
    copy_host2device(dst, host_buffer.data(), size);
  }

  void timing_mark_begin(uint32_t op_id) override {
    if (timing_active_ || timing_mark_count_ == timing_marks_.size()) {
      ++timing_dropped_marks_;
      timing_drop_active_ = true;
      return;
    }
    TimingMark &mark = timing_marks_[timing_mark_count_];
    mark.op_id = op_id;
    check_cuda(cudaEventRecord(mark.begin, timing_stream()),
               "cudaEventRecord(timing begin)");
    timing_active_ = true;
  }

  void timing_mark_end() override {
    if (timing_drop_active_) {
      timing_drop_active_ = false;
      return;
    }
    if (!timing_active_) {
      ++timing_dropped_marks_;
      return;
    }
    TimingMark &mark = timing_marks_[timing_mark_count_];
    check_cuda(cudaEventRecord(mark.end, timing_stream()),
               "cudaEventRecord(timing end)");
    ++timing_mark_count_;
    timing_active_ = false;
  }

  BackendTimingReport timing_report() override {
    BackendTimingReport result{};
    if (timing_mark_count_ == 0) {
      result.dropped_marks = timing_dropped_marks_;
      return result;
    }
    // One synchronization covers every event in the pre-created pool.
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(timing report)");
    std::array<uint64_t, kBackendTimingMaxOps> counts{};
    std::array<uint64_t, kBackendTimingMaxOps> nanoseconds{};
    for (size_t index = 0; index < timing_mark_count_; ++index) {
      const TimingMark &mark = timing_marks_[index];
      float elapsed_ms = 0.0f;
      check_cuda(cudaEventElapsedTime(&elapsed_ms, mark.begin, mark.end),
                 "cudaEventElapsedTime(operation)");
      if (mark.op_id < counts.size()) {
        ++counts[mark.op_id];
        nanoseconds[mark.op_id] +=
            static_cast<uint64_t>(elapsed_ms * 1000000.0f);
      } else {
        ++timing_dropped_marks_;
      }
    }
    float span_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&span_ms, timing_marks_[0].begin,
                                    timing_marks_[timing_mark_count_ - 1].end),
               "cudaEventElapsedTime(marked span)");
    result.marked_span_nanoseconds =
        static_cast<uint64_t>(span_ms * 1000000.0f);
    result.dropped_marks = timing_dropped_marks_;
    for (uint32_t op_id = 0; op_id < counts.size(); ++op_id) {
      if (counts[op_id] == 0) continue;
      BackendTimingTotal &total = result.totals[result.total_count++];
      total.op_id = op_id;
      total.count = counts[op_id];
      total.total_nanoseconds = nanoseconds[op_id];
    }
    return result;
  }

  void timing_prepare(uint64_t max_marks) override {
    if (max_marks == 0 || max_marks > 1'000'000) {
      throw std::invalid_argument(
          "cuda_cublas_plugin: timing mark capacity must be in [1, 1000000]");
    }
    destroy_timing_events();
    timing_marks_.clear();
    timing_marks_.resize(static_cast<size_t>(max_marks));
    timing_mark_count_ = 0;
    timing_dropped_marks_ = 0;
    timing_active_ = false;
    timing_drop_active_ = false;
    try {
      for (TimingMark &mark : timing_marks_) {
        check_cuda(cudaEventCreate(&mark.begin),
                   "cudaEventCreate(timing begin)");
        check_cuda(cudaEventCreate(&mark.end), "cudaEventCreate(timing end)");
      }
    } catch (...) {
      destroy_timing_events();
      timing_marks_.clear();
      throw std::runtime_error(
          "cuda_cublas_plugin: could not allocate requested timing event pool");
    }
  }

private:
  struct TimingMark {
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    uint32_t op_id = 0;
  };

  cudaStream_t timing_stream() const {
    return has_active_exec_group_
               ? exec_lanes_[active_exec_lane_index_].stream
               : static_cast<cudaStream_t>(nullptr);
  }

  void destroy_timing_events() noexcept {
    for (TimingMark &mark : timing_marks_) {
      if (mark.begin != nullptr) cudaEventDestroy(mark.begin);
      if (mark.end != nullptr) cudaEventDestroy(mark.end);
      mark.begin = nullptr;
      mark.end = nullptr;
    }
  }

  CudaExecutionLane &active_exec_lane() {
    checker().check(CheckKind::Contract, has_active_exec_group_,
                    "cuda_cublas_plugin",
                    "exec context op without active group");
    return exec_lanes_[active_exec_lane_index_];
  }

  void ensure_exec_lanes() {
    if (exec_ready_event_ == nullptr) {
      check_cuda(cudaEventCreateWithFlags(&exec_ready_event_,
                                          cudaEventDisableTiming),
                 "cudaEventCreate(exec context ready)");
    }
    while (exec_lanes_.size() < max_exec_lanes_) {
      CudaExecutionLane lane;
      check_cuda(cudaStreamCreateWithFlags(&lane.stream, cudaStreamNonBlocking),
                 "cudaStreamCreate(exec context)");
      check_cublas(cublasCreate(&lane.cublas), "cublasCreate(exec context)");
      check_cublas(cublasSetMathMode(lane.cublas, kCublasMathMode),
                   "cublasSetMathMode(exec context)");
      check_cublas(cublasSetStream(lane.cublas, lane.stream),
                   "cublasSetStream(exec context)");
      check_cuda(cudaEventCreateWithFlags(&lane.done, cudaEventDisableTiming),
                 "cudaEventCreate(exec context done)");
      exec_lanes_.push_back(lane);
    }
  }

  // Grows the per-row (mean, inv_std) buffer; cudaFree synchronizes, which
  // happens only when a larger LayerNorm input than before is seen.
  float *layernorm_row_stats(int64_t rows) {
    if (rows > layernorm_row_stats_rows_) {
      if (layernorm_row_stats_ != nullptr) {
        check_cuda(cudaFree(layernorm_row_stats_),
                   "cudaFree(layernorm_backward row stats)");
        layernorm_row_stats_ = nullptr;
      }
      check_cuda(cudaMalloc(&layernorm_row_stats_,
                            static_cast<size_t>(2 * rows) * sizeof(float)),
                 "cudaMalloc(layernorm_backward row stats)");
      layernorm_row_stats_rows_ = rows;
    }
    return layernorm_row_stats_;
  }

  // dw = x^T dy, or dw += x^T dy when accumulating; dbias = column sums of
  // dy either way.
  // cuBLASLt with GELU_BIAS (empty aux) or GELU_AUX_BIAS; else the GEMM
  // (into aux when there is one) and add_bias_gelu_rowwise.
  void run_linear_forward_gelu(const TensorView &x, const TensorView &w,
                               const TensorView &bias, TensorView &out,
                               TensorView &aux) {
    const PrecisionVariant variant = precision_variant_of(x);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(x, {act}, "linear_forward_gelu(x)");
    check_cuda_row_major(w, {act}, "linear_forward_gelu(w)");
    check_cuda_row_major(bias, {DType::F32}, "linear_forward_gelu(bias)");
    check_cuda_row_major(out, {act}, "linear_forward_gelu(out)");
    if (tensor_rows(out) == 0 || tensor_cols(out) == 0) {
      return;
    }
    if (lt_linear().try_forward_gelu(x, w, bias, out, aux)) {
      return;
    }
    if (aux.data() != nullptr) {
      gemm_ranked_matrix_rhs(x, w, aux);
      add_bias_gelu_rowwise(aux, bias, aux, out);
      return;
    }
    gemm_ranked_matrix_rhs(x, w, out);
    add_bias_gelu_rowwise(out, bias, aux, out);
  }

  void run_linear_backward_params(const TensorView &x, const TensorView &dy,
                                  TensorView &dw, TensorView &dbias,
                                  bool accumulate) {
    const PrecisionVariant variant = precision_variant_of(x);
    const DType act = activation_dtype(variant);
    check_cuda_row_major(x, {act}, "linear_backward_params(x)");
    check_cuda_row_major(dy, {act}, "linear_backward_params(dy)");
    check_cuda_row_major(dw, {DType::F32}, "linear_backward_params(dw)");
    check_cuda_row_major(dbias, {DType::F32}, "linear_backward_params(dbias)");
    if (tensor_rows(x) == 0) {
      if (!accumulate) {
        fill(dw, 0.0f);
      }
      fill(dbias, 0.0f);
      return;
    }
    if (lt_linear().try_backward_params(x, dy, dw, dbias, accumulate)) {
      return;
    }
    accumulate ? gemm_ranked_reduce_lhs_t_accumulate(x, dy, dw)
               : gemm_ranked_reduce_lhs_t(x, dy, dw);
    row_sum(dy, dbias);
  }

  CublasLtLinear &lt_linear() {
    if (lt_linear_ == nullptr) {
      lt_linear_ = std::make_unique<CublasLtLinear>();
    }
    return *lt_linear_;
  }

  CudnnAttention &cudnn_attention() {
    if (cudnn_attention_ == nullptr) {
      cudnn_attention_ = std::make_unique<CudnnAttention>();
    }
    return *cudnn_attention_;
  }

  cublasHandle_t handle_ = nullptr;
  std::unique_ptr<CudnnAttention> cudnn_attention_;  // created on first use
  std::unique_ptr<CublasLtLinear> lt_linear_;        // created on first use
  float *scratch_loss_ = nullptr;  // backward_from_logits_targets' unused loss
  // layernorm_backward's (mean, inv_std) per row, grown on demand.
  float *layernorm_row_stats_ = nullptr;
  int64_t layernorm_row_stats_rows_ = 0;
  DefaultCpuBackend cpu_backend_;
  static constexpr size_t max_exec_lanes_ = 4;
  cudaEvent_t exec_ready_event_ = nullptr;
  std::vector<CudaExecutionLane> exec_lanes_;
  size_t exec_lane_index_ = 0;
  size_t active_exec_lane_index_ = 0;
  size_t used_exec_lane_count_ = 0;
  bool has_active_exec_group_ = false;
  bool in_exec_iteration_ = false;
  std::vector<TimingMark> timing_marks_;
  size_t timing_mark_count_ = 0;
  uint64_t timing_dropped_marks_ = 0;
  bool timing_active_ = false;
  bool timing_drop_active_ = false;
};



} // namespace

DeviceBackend *create_backend(uint32_t device) {
  checker().check(CheckKind::Capability,
                  static_cast<Device>(device) == Device::GPU,
                  "cuda_cublas_plugin", "only gpu device is supported");
  return new CuBlasPluginBackend();
}

DeviceBackend &backend_from_opaque(void *backend) {
  checker().check(CheckKind::Layout, backend != nullptr,
                  "cuda_cublas_plugin", "null backend instance");
  return *reinterpret_cast<DeviceBackend *>(backend);
}

} // namespace cuda_cublas_plugin
