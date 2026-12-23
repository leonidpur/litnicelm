// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "device_backend.hpp"
#include "backend_entries.hpp"
#include "backend_overlays.hpp"
#include <backend_plugin_api.h>
#include "backend_events.hpp"
#include "backend_observer.hpp"
#include "observed_backend.hpp"

#include <litnicelm_utils/bf16.hpp>
#include <litnicelm_utils/checks.hpp>
#include <litnicelm_utils/log.hpp>
#include <litnicelm_utils/view_geometry.hpp>

#include <cerrno>
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

// The C ABIs' device and dtype values (include/litnice_types.h) are the
// program's own enums.
static_assert(LITNICE_DEVICE_CPU == static_cast<uint32_t>(Device::CPU), "device id");
static_assert(LITNICE_DEVICE_GPU == static_cast<uint32_t>(Device::GPU), "device id");
static_assert(LITNICE_DTYPE_F32 == static_cast<uint32_t>(DType::F32), "dtype id");
static_assert(LITNICE_DTYPE_I32 == static_cast<uint32_t>(DType::I32), "dtype id");
static_assert(LITNICE_DTYPE_BF16 == static_cast<uint32_t>(DType::BF16), "dtype id");

namespace {
bool is_power_of_two(uint32_t x) { return x != 0 && (x & (x - 1)) == 0; }

struct AllocationHeader {
  void *base = nullptr;
};

struct CpuMemOperations {
  static float load_f32(const TensorView &t, int64_t r, int64_t c) {
    const uint8_t *base = reinterpret_cast<const uint8_t *>(t.data());
    const uint8_t *p = base + r * t.stride_bytes(0) + c * t.stride_bytes(1);
    float out;
    std::memcpy(&out, p, sizeof(float));
    return out;
  }

  static void store_f32(const TensorView &t, int64_t r, int64_t c, float v) {
    uint8_t *base = reinterpret_cast<uint8_t *>(t.data());
    uint8_t *p = base + r * t.stride_bytes(0) + c * t.stride_bytes(1);
    std::memcpy(p, &v, sizeof(float));
  }

  // Capability: token ids and targets are I32.
  static void check_index_dtype(const TensorView &t, std::string_view who) {
    checker().check(CheckKind::Capability, t.dtype() == DType::I32, who,
                    "index tensor must be i32");
  }

  static int64_t load_index_linear(const TensorView &t, uint64_t linear_index) {
    const uint8_t *base = reinterpret_cast<const uint8_t *>(t.data());
    const uint8_t *p =
        base + view_geometry::prefix_byte_offset(t, linear_index, 0);
    int32_t out;
    std::memcpy(&out, p, sizeof(int32_t));
    return static_cast<int64_t>(out);
  }

  static float load_f32_prefix_last1(const TensorView &t,
                                     uint64_t prefix_index, int64_t c) {
    const uint8_t *base = reinterpret_cast<const uint8_t *>(t.data());
    const int64_t prefix_offset =
        view_geometry::prefix_byte_offset(t, prefix_index, 1);
    const uint8_t *p = base + prefix_offset + c * t.stride_bytes(t.rank() - 1);
    float out;
    std::memcpy(&out, p, sizeof(float));
    return out;
  }

  static void store_f32_prefix_last1(const TensorView &t,
                                     uint64_t prefix_index, int64_t c,
                                     float v) {
    uint8_t *base = reinterpret_cast<uint8_t *>(t.data());
    const int64_t prefix_offset =
        view_geometry::prefix_byte_offset(t, prefix_index, 1);
    uint8_t *p = base + prefix_offset + c * t.stride_bytes(t.rank() - 1);
    std::memcpy(p, &v, sizeof(float));
  }

  static float load_f32_prefix_last2(const TensorView &t,
                                     uint64_t prefix_index, int64_t r,
                                     int64_t c) {
    const uint8_t *base = reinterpret_cast<const uint8_t *>(t.data());
    const int64_t prefix_offset =
        view_geometry::prefix_byte_offset(t, prefix_index, 2);
    const uint8_t *p = base + prefix_offset +
                       r * t.stride_bytes(t.rank() - 2) +
                       c * t.stride_bytes(t.rank() - 1);
    float out;
    std::memcpy(&out, p, sizeof(float));
    return out;
  }

  static void store_f32_prefix_last2(const TensorView &t,
                                     uint64_t prefix_index, int64_t r,
                                     int64_t c, float v) {
    uint8_t *base = reinterpret_cast<uint8_t *>(t.data());
    const int64_t prefix_offset =
        view_geometry::prefix_byte_offset(t, prefix_index, 2);
    uint8_t *p = base + prefix_offset +
                 r * t.stride_bytes(t.rank() - 2) +
                 c * t.stride_bytes(t.rank() - 1);
    std::memcpy(p, &v, sizeof(float));
  }
};


// A backend library (backend.library) through the C backend ABI
// (include/backend_plugin_api.h). The table is checked once after create;
// every call's nonzero return becomes a std::runtime_error carrying the
// backend's last_error text.
// The slot of an entry in BackendOverlays::Owners.
#define LITNICE_SLOT(name) BackendOverlays::slot_of(offsetof(LitniceBackendApiV1, name))

class DynamicLibraryBackend final : public DeviceBackend {
public:
  // overlays: backend.overlays, composed after the base is checked alone.
  DynamicLibraryBackend(const std::string &library_path,
                        const std::vector<std::string> &overlays)
      : library_(library_path) {
    library_handle_ = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (library_handle_ == nullptr) {
      throw std::runtime_error("DynamicLibraryBackend: failed to load " +
                               library_path + ": " + dlerror());
    }
    logger().log(backend_events::kBackendLoaded, library_path);
    try {
      load_table();
      create_instance();
      read_capabilities();
      check_table();
      if (!overlays.empty()) compose_overlays(overlays);
    } catch (...) {
      if (instance_ != nullptr) api_->destroy(instance_);
      instance_ = nullptr;
      dlclose(library_handle_);
      library_handle_ = nullptr;
      throw;
    }
  }

  ~DynamicLibraryBackend() override {
    overlays_.reset();  // overlays go before the base they use
    if (api_ != nullptr && instance_ != nullptr) {
      api_->destroy(instance_);
    }
    if (library_handle_ != nullptr) {
      dlclose(library_handle_);
    }
  }

  void *alloc(uint64_t bytes, uint32_t alignment) override {
    void *ptr = nullptr;
    check(api_->alloc(instance_, bytes, alignment, &ptr), "alloc");
    return ptr;
  }

  Device device() const override { return device_; }

  void free(void *ptr) override { check(api_->free(instance_, ptr), "free"); }

  DeviceMemoryInfo memory_info() const override {
    LitniceBackendMemoryInfo info{};
    check(api_->memory_info(instance_, &info), "memory_info");
    return DeviceMemoryInfo{info.available != 0u, info.free_bytes,
                            info.total_bytes};
  }

  uint32_t precision_variants() const override { return precision_variants_; }

  void copy_host2device(void *dst, const void *src, uint64_t bytes) override {
    check(api_->copy_host2device(instance_, dst, src, bytes), "copy_host2device");
  }

  void copy_device2host(void *dst, const void *src, uint64_t bytes) override {
    check(api_->copy_device2host(instance_, dst, src, bytes), "copy_device2host");
  }

  void copy(const TensorView &src, TensorView &dst) override {
    check(api_->copy(instance_, &src, &dst), "copy");
  }

  void cast(const TensorView &src, TensorView &dst) override {
    check(api_->cast(instance_, &src, &dst), "cast");
  }

  void fill(TensorView &t, float v) override {
    check(api_->fill(instance_, &t, v), "fill");
  }

  void add(const TensorView &a, const TensorView &b, TensorView &out) override {
    check(api_->add(instance_, &a, &b, &out), "add");
  }

  void add_inplace(TensorView &a, const TensorView &b) override {
    check(api_->add_inplace(at(LITNICE_SLOT(add_inplace)), &a, &b), "add_inplace");
  }

  void add_bias_rowwise(const TensorView &x, const TensorView &bias_1xC,
                        TensorView &out) override {
    check(api_->add_bias_rowwise(instance_, &x, &bias_1xC, &out), "add_bias_rowwise");
  }

  void add_bias_relu_rowwise(const TensorView &x, const TensorView &bias_1xC,
                             TensorView &out) override {
    check(api_->add_bias_relu_rowwise(at(LITNICE_SLOT(add_bias_relu_rowwise)), &x, &bias_1xC, &out),
          "add_bias_relu_rowwise");
  }

  void add_bias_relu_rowwise_inplace(TensorView &x,
                                     const TensorView &bias_1xC) override {
    check(api_->add_bias_relu_rowwise_inplace(instance_, &x, &bias_1xC),
          "add_bias_relu_rowwise_inplace");
  }

  void mul_scalar(const TensorView &x, float s, TensorView &out) override {
    check(api_->mul_scalar(instance_, &x, s, &out), "mul_scalar");
  }

  float sum_squares_f32(const TensorView &x) override {
    float value = 0.0f;
    check(api_->sum_squares_f32(at(LITNICE_SLOT(sum_squares_f32)), &x, &value), "sum_squares_f32");
    return value;
  }

  void relu(const TensorView &x, TensorView &out) override {
    check(api_->relu(at(LITNICE_SLOT(relu)), &x, &out), "relu");
  }

  void relu_backward(const TensorView &preact, const TensorView &dout,
                     TensorView &dx) override {
    check(api_->relu_backward(at(LITNICE_SLOT(relu_backward)), &preact, &dout, &dx), "relu_backward");
  }

  void relu_backward_inplace(const TensorView &preact,
                             TensorView &dout_dx) override {
    check(api_->relu_backward_inplace(at(LITNICE_SLOT(relu_backward_inplace)), &preact, &dout_dx),
          "relu_backward_inplace");
  }

  void add_bias_gelu_rowwise(const TensorView &x, const TensorView &bias_1xC,
                             TensorView &pre, TensorView &out) override {
    check(api_->add_bias_gelu_rowwise(instance_, &x, &bias_1xC, &pre, &out),
          "add_bias_gelu_rowwise");
  }

  void gelu_backward(const TensorView &pre, const TensorView &dout,
                     TensorView &dx) override {
    check(api_->gelu_backward(at(LITNICE_SLOT(gelu_backward)), &pre, &dout, &dx), "gelu_backward");
  }

  void row_sum(const TensorView &x, TensorView &out_1xC) override {
    check(api_->row_sum(at(LITNICE_SLOT(row_sum)), &x, &out_1xC), "row_sum");
  }

  void gemm(const TensorView &a, const TensorView &b, TensorView &out) override {
    check(api_->gemm(at(LITNICE_SLOT(gemm)), &a, &b, &out), "gemm");
  }

  void gemm_ranked_matrix_rhs(const TensorView &a, const TensorView &b,
                              TensorView &out) override {
    check(api_->gemm_ranked_matrix_rhs(instance_, &a, &b, &out),
          "gemm_ranked_matrix_rhs");
  }

  void gemm_ranked_matrix_rhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) override {
    check(api_->gemm_ranked_matrix_rhs_t(at(LITNICE_SLOT(gemm_ranked_matrix_rhs_t)), &a, &b, &out),
          "gemm_ranked_matrix_rhs_t");
  }

  void gemm_ranked_reduce_lhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) override {
    check(api_->gemm_ranked_reduce_lhs_t(at(LITNICE_SLOT(gemm_ranked_reduce_lhs_t)), &a, &b, &out),
          "gemm_ranked_reduce_lhs_t");
  }

  void gemm_ranked_reduce_lhs_t_accumulate(const TensorView &a,
                                           const TensorView &b,
                                           TensorView &out) override {
    check(api_->gemm_ranked_reduce_lhs_t_accumulate(at(LITNICE_SLOT(gemm_ranked_reduce_lhs_t_accumulate)), &a, &b, &out),
          "gemm_ranked_reduce_lhs_t_accumulate");
  }

  void gemm_batched(const TensorView &a, const TensorView &b,
                    TensorView &out) override {
    check(api_->gemm_batched(instance_, &a, &b, &out), "gemm_batched");
  }

  void gemm_batched_lhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) override {
    check(api_->gemm_batched_lhs_t(at(LITNICE_SLOT(gemm_batched_lhs_t)), &a, &b, &out), "gemm_batched_lhs_t");
  }

  void gemm_batched_rhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) override {
    check(api_->gemm_batched_rhs_t(instance_, &a, &b, &out), "gemm_batched_rhs_t");
  }

  void transpose(const TensorView &x, TensorView &out) override {
    check(api_->transpose(at(LITNICE_SLOT(transpose)), &x, &out), "transpose");
  }

  void layernorm_forward(const TensorView &x, const TensorView &gamma_1xC,
                         const TensorView &beta_1xC, TensorView &out) override {
    check(api_->layernorm_forward(instance_, &x, &gamma_1xC, &beta_1xC, &out),
          "layernorm_forward");
  }

  void layernorm_backward(const TensorView &x, const TensorView &gamma_1xC,
                          const TensorView &dout, TensorView &dx,
                          TensorView &dgamma_1xC,
                          TensorView &dbeta_1xC) override {
    check(api_->layernorm_backward(at(LITNICE_SLOT(layernorm_backward)), &x, &gamma_1xC, &dout, &dx,
                                   &dgamma_1xC, &dbeta_1xC),
          "layernorm_backward");
  }

  void embedding_lookup(const TensorView &table, const TensorView &ids,
                        TensorView &out) override {
    check(api_->embedding_lookup(instance_, &table, &ids, &out), "embedding_lookup");
  }

  void accumulate_embedding_grads(const TensorView &ids, const TensorView &d_cur,
                                  TensorView &d_tok) override {
    check(api_->accumulate_embedding_grads(at(LITNICE_SLOT(accumulate_embedding_grads)), &ids, &d_cur, &d_tok),
          "accumulate_embedding_grads");
  }

  void cross_entropy_mean(const TensorView &logits, const TensorView &targets,
                          TensorView &out_loss) override {
    check(api_->cross_entropy_mean(at(LITNICE_SLOT(cross_entropy_mean)), &logits, &targets, &out_loss),
          "cross_entropy_mean");
  }

  void cross_entropy_mean_backward_inplace(TensorView &logits,
                                           const TensorView &targets,
                                           TensorView &out_loss) override {
    check(api_->cross_entropy_mean_backward_inplace(at(LITNICE_SLOT(cross_entropy_mean_backward_inplace)), &logits, &targets,
                                                    &out_loss),
          "cross_entropy_mean_backward_inplace");
  }

  float read_scalar_f32(const TensorView &x) override {
    float value = 0.0f;
    check(api_->read_scalar_f32(at(LITNICE_SLOT(read_scalar_f32)), &x, &value), "read_scalar_f32");
    return value;
  }

  void backward_from_logits_targets(TensorView &logits,
                                    const TensorView &targets) override {
    check(api_->backward_from_logits_targets(at(LITNICE_SLOT(backward_from_logits_targets)), &logits, &targets),
          "backward_from_logits_targets");
  }

  void softmax_rows(const TensorView &x, TensorView &out) override {
    check(api_->softmax_rows(instance_, &x, &out), "softmax_rows");
  }

  void softmax_backward_rows(const TensorView &softmax, const TensorView &dout,
                             TensorView &dx) override {
    check(api_->softmax_backward_rows(at(LITNICE_SLOT(softmax_backward_rows)), &softmax, &dout, &dx),
          "softmax_backward_rows");
  }

  void scaled_causal_softmax_rows(const TensorView &scores, float scale,
                                  TensorView &out) override {
    check(api_->scaled_causal_softmax_rows(instance_, &scores, scale, &out),
          "scaled_causal_softmax_rows");
  }

  bool supports_training() const override {
    return (capabilities_ & LITNICE_BACKEND_CAP_TRAINING) != 0u;
  }

  bool supports_exec_context_iteration() const override {
    return (capabilities_ & LITNICE_BACKEND_CAP_EXEC_CONTEXT) != 0u;
  }

  void start_exec_context_iteration() override {
    require_exec_context("exec context iteration");
    check(api_->start_exec_context_iteration(at(LITNICE_SLOT(start_exec_context_iteration))), "start_exec_context_iteration");
  }

  void finish_exec_context_iteration() override {
    require_exec_context("exec context iteration");
    check(api_->finish_exec_context_iteration(at(LITNICE_SLOT(finish_exec_context_iteration))),
          "finish_exec_context_iteration");
  }

  void start_exec_context_group() override {
    require_exec_context("exec context group");
    check(api_->start_exec_context_group(at(LITNICE_SLOT(start_exec_context_group))), "start_exec_context_group");
  }

  void finish_exec_context_group() override {
    require_exec_context("exec context group");
    check(api_->finish_exec_context_group(at(LITNICE_SLOT(finish_exec_context_group))), "finish_exec_context_group");
  }

  void gemm_batched_exec_context(const TensorView &a, const TensorView &b,
                                 TensorView &out) override {
    require_exec_context("exec context batched gemm");
    check(api_->gemm_batched_exec_context(at(LITNICE_SLOT(gemm_batched_exec_context)), &a, &b, &out),
          "gemm_batched_exec_context");
  }

  void gemm_batched_rhs_t_exec_context(const TensorView &a,
                                       const TensorView &b,
                                       TensorView &out) override {
    require_exec_context("exec context rhs-transposed batched gemm");
    check(api_->gemm_batched_rhs_t_exec_context(at(LITNICE_SLOT(gemm_batched_rhs_t_exec_context)), &a, &b, &out),
          "gemm_batched_rhs_t_exec_context");
  }

  void gemm_batched_lhs_t_exec_context(const TensorView &a,
                                       const TensorView &b,
                                       TensorView &out) override {
    require_exec_context("exec context lhs-transposed batched gemm");
    check(api_->gemm_batched_lhs_t_exec_context(at(LITNICE_SLOT(gemm_batched_lhs_t_exec_context)), &a, &b, &out),
          "gemm_batched_lhs_t_exec_context");
  }

  void scaled_causal_softmax_rows_exec_context(
      const TensorView &scores, float scale, TensorView &out) override {
    require_exec_context("exec context causal softmax");
    check(api_->scaled_causal_softmax_rows_exec_context(at(LITNICE_SLOT(scaled_causal_softmax_rows_exec_context)), &scores, scale,
                                                        &out),
          "scaled_causal_softmax_rows_exec_context");
  }

  void softmax_backward_causal_rows_exec_context(const TensorView &softmax,
                                                 const TensorView &dout,
                                                 TensorView &dx) override {
    require_exec_context("exec context causal softmax backward");
    check(api_->softmax_backward_causal_rows_exec_context(at(LITNICE_SLOT(softmax_backward_causal_rows_exec_context)), &softmax,
                                                          &dout, &dx),
          "softmax_backward_causal_rows_exec_context");
  }

  void softmax_backward_causal_rows(const TensorView &softmax,
                                    const TensorView &dout,
                                    TensorView &dx) override {
    check(api_->softmax_backward_causal_rows(at(LITNICE_SLOT(softmax_backward_causal_rows)), &softmax, &dout, &dx),
          "softmax_backward_causal_rows");
  }

  void apply_causal_mask_inplace(TensorView &scores, float neg_inf) override {
    check(api_->apply_causal_mask_inplace(instance_, &scores, neg_inf),
          "apply_causal_mask_inplace");
  }

  void rotary_embedding_inplace(TensorView &x, int64_t n_heads, float base,
                                bool inverse, int64_t first_position) override {
    check(api_->rotary_embedding_inplace(instance_, &x, n_heads, base,
                                         inverse ? 1u : 0u, first_position),
          "rotary_embedding_inplace");
  }

  uint32_t fused_ops() const override { return fused_ops_; }

  // A fused op without its bit is the base class's refusal, as before: the
  // program composes it from the core ops and should not get here.
  void causal_attention_forward(const TensorView &qkv, int64_t n_heads,
                                float scale, TensorView &out,
                                TensorView &stats) override {
    if (!has_fused(LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT)) {
      DeviceBackend::causal_attention_forward(qkv, n_heads, scale, out, stats);
      return;
    }
    check(api_->causal_attention_forward(at(LITNICE_SLOT(causal_attention_forward)), &qkv, n_heads, scale, &out,
                                         &stats),
          "causal_attention_forward");
  }

  void causal_attention_backward(const TensorView &qkv, const TensorView &out,
                                 const TensorView &dout,
                                 const TensorView &stats, int64_t n_heads,
                                 float scale, TensorView &dqkv) override {
    if (!has_fused(LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT)) {
      DeviceBackend::causal_attention_backward(qkv, out, dout, stats, n_heads,
                                               scale, dqkv);
      return;
    }
    check(api_->causal_attention_backward(at(LITNICE_SLOT(causal_attention_backward)), &qkv, &out, &dout, &stats,
                                          n_heads, scale, &dqkv),
          "causal_attention_backward");
  }

  void causal_attention_f32_forward(const TensorView &qkv, int64_t n_heads,
                                    float scale, TensorView &out,
                                    TensorView &stats) override {
    if (!has_fused(LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32)) {
      DeviceBackend::causal_attention_f32_forward(qkv, n_heads, scale, out, stats);
      return;
    }
    check(api_->causal_attention_f32_forward(at(LITNICE_SLOT(causal_attention_f32_forward)),
                                             &qkv, n_heads, scale, &out, &stats),
          "causal_attention_f32_forward");
  }

  void causal_attention_f32_backward(const TensorView &qkv, const TensorView &out,
                                     const TensorView &dout,
                                     const TensorView &stats, int64_t n_heads,
                                     float scale, TensorView &dqkv) override {
    if (!has_fused(LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32)) {
      DeviceBackend::causal_attention_f32_backward(qkv, out, dout, stats, n_heads,
                                                   scale, dqkv);
      return;
    }
    check(api_->causal_attention_f32_backward(at(LITNICE_SLOT(causal_attention_f32_backward)),
                                              &qkv, &out, &dout, &stats, n_heads, scale,
                                              &dqkv),
          "causal_attention_f32_backward");
  }

  void linear_forward(const TensorView &x, const TensorView &w,
                      const TensorView &bias, bool relu,
                      TensorView &out) override {
    if (!has_fused(LITNICE_BACKEND_FUSED_LINEAR)) {
      DeviceBackend::linear_forward(x, w, bias, relu, out);
      return;
    }
    check(api_->linear_forward(at(LITNICE_SLOT(linear_forward)), &x, &w, &bias, relu ? 1u : 0u, &out),
          "linear_forward");
  }

  void linear_backward_params(const TensorView &x, const TensorView &dy,
                              TensorView &dw, TensorView &dbias) override {
    if (!has_fused(LITNICE_BACKEND_FUSED_LINEAR)) {
      DeviceBackend::linear_backward_params(x, dy, dw, dbias);
      return;
    }
    check(api_->linear_backward_params(at(LITNICE_SLOT(linear_backward_params)), &x, &dy, &dw, &dbias),
          "linear_backward_params");
  }

  void linear_backward_params_accumulate(const TensorView &x,
                                         const TensorView &dy, TensorView &dw,
                                         TensorView &dbias) override {
    if (!has_fused(LITNICE_BACKEND_FUSED_LINEAR)) {
      DeviceBackend::linear_backward_params_accumulate(x, dy, dw, dbias);
      return;
    }
    check(api_->linear_backward_params_accumulate(at(LITNICE_SLOT(linear_backward_params_accumulate)), &x, &dy, &dw, &dbias),
          "linear_backward_params_accumulate");
  }

  void linear_forward_gelu(const TensorView &x, const TensorView &w,
                           const TensorView &bias, TensorView &out) override {
    if (!has_fused(LITNICE_BACKEND_FUSED_LINEAR_GELU)) {
      DeviceBackend::linear_forward_gelu(x, w, bias, out);
      return;
    }
    check(api_->linear_forward_gelu(at(LITNICE_SLOT(linear_forward_gelu)), &x, &w, &bias, &out),
          "linear_forward_gelu");
  }

  void linear_forward_gelu_aux(const TensorView &x, const TensorView &w,
                               const TensorView &bias, TensorView &out,
                               TensorView &aux) override {
    if (!has_fused(LITNICE_BACKEND_FUSED_LINEAR_GELU)) {
      DeviceBackend::linear_forward_gelu_aux(x, w, bias, out, aux);
      return;
    }
    check(api_->linear_forward_gelu_aux(at(LITNICE_SLOT(linear_forward_gelu_aux)), &x, &w, &bias, &out, &aux),
          "linear_forward_gelu_aux");
  }

  void linear_backward_input_dgelu(const TensorView &dy, const TensorView &w,
                                   const TensorView &aux,
                                   TensorView &dx) override {
    if (!has_fused(LITNICE_BACKEND_FUSED_LINEAR_GELU)) {
      DeviceBackend::linear_backward_input_dgelu(dy, w, aux, dx);
      return;
    }
    check(api_->linear_backward_input_dgelu(at(LITNICE_SLOT(linear_backward_input_dgelu)), &dy, &w, &aux, &dx),
          "linear_backward_input_dgelu");
  }

  void adamw_step(TensorView &params, const TensorView &grads, TensorView &m,
                  TensorView &v, uint64_t step, float learning_rate,
                  float beta1, float beta2, float weight_decay,
                  bool apply_weight_decay) override {
    check(api_->adamw_step(at(LITNICE_SLOT(adamw_step)), &params, &grads, &m, &v, step, learning_rate,
                           beta1, beta2, weight_decay, apply_weight_decay ? 1u : 0u),
          "adamw_step");
  }

  bool is_file2device_read_supported() const override {
    return (capabilities_ & LITNICE_BACKEND_CAP_FILE_TO_DEVICE) != 0u;
  }

  void read_file2device(const std::string &path, void *dst, uint64_t size,
                        uint64_t file_offset) override {
    if (!is_file2device_read_supported()) {
      throw std::runtime_error("DynamicLibraryBackend: backend " + library_ +
                               " has no read_file2device "
                               "(LITNICE_BACKEND_CAP_FILE_TO_DEVICE clear)");
    }
    check(api_->read_file2device(at(LITNICE_SLOT(read_file2device)), path.c_str(), dst, size, file_offset),
          "read_file2device");
  }

  void timing_mark_begin(uint32_t op_id) override {
    check(api_->timing_mark_begin(instance_, op_id), "timing_mark_begin");
  }

  void timing_mark_end() override {
    check(api_->timing_mark_end(instance_), "timing_mark_end");
  }

  LitniceBackendTimingReport timing_report() override {
    LitniceBackendTimingReport report{};
    check(api_->timing_report(instance_, &report), "timing_report");
    return report;
  }

  void timing_prepare(uint64_t max_marks) override {
    check(api_->timing_prepare(instance_, max_marks), "timing_prepare");
  }

  bool supports_test_entry() const override {
    return (capabilities_ & LITNICE_BACKEND_CAP_TEST_ENTRY) != 0u;
  }

  void test_entry(uint32_t op, const std::vector<const TensorView *> &tensors,
                  const std::vector<float> &scalars) override {
    if (!supports_test_entry()) {
      DeviceBackend::test_entry(op, tensors, scalars);
      return;
    }
    std::vector<const LitniceTensor *> views(tensors.begin(), tensors.end());
    check(api_->test_entry(at(LITNICE_SLOT(test_entry)), op, views.data(),
                           static_cast<uint32_t>(views.size()), scalars.data(),
                           static_cast<uint32_t>(scalars.size())),
          "test_entry");
  }

  BackendComposition composition() const override {
    BackendComposition c;
    c.base = library_;
    if (overlays_ != nullptr) {
      c.overlays = overlays_->libraries();
      c.lines = overlays_->composition();
    }
    return c;
  }

private:
  using Entry = backend_entries::Entry;
  using Group = backend_entries::Group;
  static const std::vector<Entry> &entries() { return backend_entries::all(); }

  bool is_set(const Entry &e) const { return backend_entries::is_set(table_, e); }

  // Why e is required, or nullptr when it is not.
  const char *required_by(const Entry &e) const {
    return backend_entries::required_by(e, capabilities_, fused_ops_);
  }

  void load_table() {
    auto *get_api = reinterpret_cast<LitniceBackendGetApiFn>(
        dlsym(library_handle_, "litnice_backend_get_api"));
    if (get_api == nullptr) {
      const char *err = dlerror();
      const std::string reason = err != nullptr ? err : "missing symbol";
      if (dlsym(library_handle_, "litnice_backend_overlay_get_api") != nullptr) {
        throw std::runtime_error("DynamicLibraryBackend: " + library_ +
                                 " exports litnice_backend_overlay_get_api: it is an "
                                 "overlay, not a backend (list it in backend.overlays)");
      }
      throw std::runtime_error("DynamicLibraryBackend: failed to resolve backend API: " +
                               reason);
    }
    const LitniceBackendApiV1 *exported = get_api();
    if (exported == nullptr) {
      throw std::runtime_error("DynamicLibraryBackend: backend " + library_ +
                               ": litnice_backend_get_api returned NULL");
    }
    if (exported->abi_version != LITNICE_BACKEND_ABI_VERSION) {
      throw std::runtime_error(
          "DynamicLibraryBackend: backend " + library_ + " has ABI version " +
          std::to_string(exported->abi_version) + "; this program supports version " +
          std::to_string(LITNICE_BACKEND_ABI_VERSION) +
          " (rebuild the backend against this program's plugin SDK)");
    }
    if (exported->struct_size < LITNICE_BACKEND_API_V1_MIN_SIZE) {
      throw std::runtime_error(
          "DynamicLibraryBackend: backend " + library_ + " has struct_size " +
          std::to_string(exported->struct_size) +
          ", smaller than LITNICE_BACKEND_API_V1_MIN_SIZE (" +
          std::to_string(LITNICE_BACKEND_API_V1_MIN_SIZE) + " bytes)");
    }
    // Only what the backend declares is read: entries past its struct_size
    // stay NULL in this zeroed copy.
    declared_size_ = exported->struct_size;
    std::memset(&table_, 0, sizeof(table_));
    std::memcpy(&table_, exported,
                std::min<size_t>(exported->struct_size, sizeof(table_)));
    api_ = &table_;
    for (const Entry &e : entries()) {
      if (e.group == Group::Core && !is_set(e)) refuse_null(e, "the mandatory core");
    }
  }

  void create_instance() {
    std::string first_error;
    for (Device candidate : {Device::GPU, Device::CPU}) {
      char err[512] = {0};
      instance_ = api_->create(static_cast<uint32_t>(candidate), err, sizeof(err));
      if (instance_ != nullptr) break;
      if (first_error.empty()) first_error = err;
    }
    if (instance_ == nullptr) {
      std::string msg = "DynamicLibraryBackend: backend create failed";
      if (!first_error.empty()) msg += ": " + first_error;
      throw std::runtime_error(msg);
    }
  }

  void read_capabilities() {
    uint32_t device = 0;
    check(api_->device(instance_, &device), "device");
    device_ = static_cast<Device>(device);
    check(api_->precision_variants(instance_, &precision_variants_), "precision_variants");
    check(api_->fused_ops(instance_, &fused_ops_), "fused_ops");
    check(api_->capabilities(instance_, &capabilities_), "capabilities");
  }

  void check_table() const {
    for (const Entry &e : entries()) {
      const char *why = required_by(e);
      if (why != nullptr && !is_set(e)) refuse_null(e, why);
    }
  }

  [[noreturn]] void refuse_null(const Entry &e, const char *why) const {
    const bool past = e.offset + sizeof(void (*)()) > declared_size_;
    throw std::runtime_error(
        "DynamicLibraryBackend: backend " + library_ + ": entry " + e.name +
        " is NULL" +
        (past ? " (past struct_size " + std::to_string(declared_size_) + ")" : "") +
        ", but " + why + " requires it");
  }

  void check(int rc, const char *entry) const {
    if (rc != 0) fail(entry);
  }

  void compose_overlays(const std::vector<std::string> &paths) {
    // The overlays' view of the base (LitniceBackendBase.api) is the base's
    // own table, kept as loaded: composition rewrites table_, never this.
    base_table_ = table_;
    BackendOverlays::Base base;
    base.library = library_;
    base.table = &base_table_;
    base.instance = instance_;
    base.device = static_cast<uint32_t>(device_);
    base.capabilities = capabilities_;
    base.fused_ops = fused_ops_;
    overlays_ = std::make_unique<BackendOverlays>(paths, base, table_, owners_);
    capabilities_ = overlays_->capabilities();
    fused_ops_ = overlays_->fused_ops();
    std::string summary = "base " + library_;
    for (const std::string &line : overlays_->composition()) summary += "; " + line;
    logger().log(backend_events::kBackendComposition, summary);
  }

  // The instance that owns an entry's slot: the base's, or an overlay's.
  void *at(size_t slot) const {
    const uint8_t owner = owners_[slot];
    return owner == 0 ? instance_ : overlays_->instance(owner);
  }

  // The backend's own message, as the program's in-process backends throw
  // it; the entry's name when the backend gives none. An entry an overlay
  // owns fails with that overlay's message, prefixed with its library.
  [[noreturn]] void fail(const char *entry) const {
    if (overlays_ != nullptr) {
      for (const Entry &e : entries()) {
        if (std::strcmp(e.name, entry) != 0) continue;
        const uint8_t owner = owners_[BackendOverlays::slot_of(e.offset)];
        if (owner != 0) throw std::runtime_error(overlays_->failure(owner, entry));
      }
    }
    const char *message = api_->last_error(instance_);
    if (message == nullptr || message[0] == '\0') {
      throw std::runtime_error("DynamicLibraryBackend: backend " + library_ + ": " +
                               entry + " failed");
    }
    throw std::runtime_error(message);
  }

  bool has_fused(uint32_t bit) const { return (fused_ops_ & bit) != 0u; }

  void require_exec_context(const char *what) const {
    if (!supports_exec_context_iteration()) {
      throw std::runtime_error(std::string("DynamicLibraryBackend: ") + what +
                               " is not supported");
    }
  }

  std::string library_;
  void *library_handle_ = nullptr;
  LitniceBackendApiV1 table_{};
  uint32_t declared_size_ = 0;  // the backend's struct_size
  // With overlays: the base's table as loaded (after the MIN-size copy, before
  // composition), which LitniceBackendBase.api points to.
  LitniceBackendApiV1 base_table_{};
  const LitniceBackendApiV1 *api_ = nullptr;  // &table_ once loaded
  void *instance_ = nullptr;
  Device device_ = Device::CPU;
  uint32_t precision_variants_ = 0;
  uint32_t fused_ops_ = 0;
  uint32_t capabilities_ = 0;
  BackendOverlays::Owners owners_{};  // all 0 (the base) without overlays
  std::unique_ptr<BackendOverlays> overlays_;
};
#undef LITNICE_SLOT
}

Device DefaultCpuBackend::device() const { return Device::CPU; }

void *DefaultCpuBackend::alloc(uint64_t bytes, uint32_t alignment) {
  if (bytes == 0) {
    return nullptr;
  }
  if (!is_power_of_two(alignment)) {
    throw std::invalid_argument("DefaultCpuBackend::alloc: invalid alignment");
  }

  const uint64_t extra =
      static_cast<uint64_t>(alignment - 1) + sizeof(AllocationHeader);
  void *base = std::malloc(static_cast<size_t>(bytes + extra));
  if (base == nullptr) {
    throw std::runtime_error("DefaultCpuBackend::alloc failed");
  }

  const auto raw =
      reinterpret_cast<std::uintptr_t>(base) + sizeof(AllocationHeader);
  const auto aligned =
      (raw + (alignment - 1)) & ~static_cast<std::uintptr_t>(alignment - 1);
  auto *header =
      reinterpret_cast<AllocationHeader *>(aligned - sizeof(AllocationHeader));
  header->base = base;
  return reinterpret_cast<void *>(aligned);
}

void DefaultCpuBackend::free(void *ptr) {
  if (ptr == nullptr) {
    return;
  }
  auto *header = reinterpret_cast<AllocationHeader *>(
      reinterpret_cast<std::uintptr_t>(ptr) - sizeof(AllocationHeader));
  std::free(header->base);
}

DeviceMemoryInfo DefaultCpuBackend::memory_info() const { return {}; }

uint32_t DefaultCpuBackend::precision_variants() const {
  return LITNICE_BACKEND_PRECISION_F32;
}

void DefaultCpuBackend::copy_host2device(void *dst, const void *src, uint64_t bytes) {
  if (bytes == 0) {
    return;
  }
  checker().check(CheckKind::Layout,
                  dst != nullptr && src != nullptr,
                  "DefaultCpuBackend copy_host2device", "null pointer");
  std::memcpy(dst, src, static_cast<size_t>(bytes));
}

void DefaultCpuBackend::copy_device2host(void *dst, const void *src, uint64_t bytes) {
  if (bytes == 0) {
    return;
  }
  checker().check(CheckKind::Layout,
                  dst != nullptr && src != nullptr,
                  "DefaultCpuBackend copy_device2host", "null pointer");
  std::memcpy(dst, src, static_cast<size_t>(bytes));
}

// Any rank, any dtype, any strides: both views are walked in row-major
// element order. Rows (the last axis) are copied as one block when both
// views have the same, dense last axis; otherwise element by element.
void DefaultCpuBackend::copy(const TensorView &src, TensorView &dst) {
  const char *who = "DefaultCpuBackend copy";
  checker().check(CheckKind::Contract, src.dtype() == dst.dtype(), who,
                  "dtype mismatch");
  checker().check(CheckKind::Contract, src.numel() == dst.numel(), who,
                  "numel mismatch");
  if (src.numel() == 0) {
    return;
  }
  if (src.is_contiguous() && dst.is_contiguous()) {
    std::memcpy(dst.data(), src.data(), static_cast<size_t>(src.bytes()));
    return;
  }
  const int64_t elem = static_cast<int64_t>(dtype_size(src.dtype()));
  const auto dense_last = [elem](const TensorView &v) {
    return v.rank() >= 1 && v.stride_bytes(v.rank() - 1) == elem;
  };
  const bool by_rows = dense_last(src) && dense_last(dst) &&
                       src.dim(src.rank() - 1) == dst.dim(dst.rank() - 1);
  const size_t suffix = by_rows ? 1 : 0;
  const size_t block_bytes = static_cast<size_t>(
      by_rows ? src.dim(src.rank() - 1) * elem : elem);
  const uint64_t blocks = view_geometry::prefix_count(src, suffix);
  const auto *src_base = static_cast<const uint8_t *>(src.data());
  auto *dst_base = static_cast<uint8_t *>(dst.data());
  for (uint64_t b = 0; b < blocks; ++b) {
    std::memcpy(dst_base + view_geometry::prefix_byte_offset(dst, b, suffix),
                src_base + view_geometry::prefix_byte_offset(src, b, suffix),
                block_bytes);
  }
}

void DefaultCpuBackend::cast(const TensorView &src, TensorView &dst) {
  const char *who = "DefaultCpuBackend cast";
  checker().check_same_shape(src, dst, who);
  const bool to_bf16 = src.dtype() == DType::F32 && dst.dtype() == DType::BF16;
  const bool to_f32 = src.dtype() == DType::BF16 && dst.dtype() == DType::F32;
  checker().check(CheckKind::Capability, to_bf16 || to_f32, who,
                  "supports F32 -> BF16 and BF16 -> F32");
  if (src.rank() == 0) {
    return;
  }
  const size_t last = src.rank() - 1;
  const uint64_t rows = view_geometry::prefix_count(src, 1);
  const int64_t cols = src.dim(last);
  const auto *src_base = static_cast<const uint8_t *>(src.data());
  auto *dst_base = static_cast<uint8_t *>(dst.data());
  for (uint64_t r = 0; r < rows; ++r) {
    const uint8_t *s =
        src_base +
        view_geometry::prefix_byte_offset(src, r, 1);
    uint8_t *d =
        dst_base +
        view_geometry::prefix_byte_offset(dst, r, 1);
    for (int64_t c = 0; c < cols; ++c) {
      const uint8_t *from = s + c * src.stride_bytes(last);
      uint8_t *to = d + c * dst.stride_bytes(last);
      if (to_bf16) {
        float value;
        std::memcpy(&value, from, sizeof(value));
        const uint16_t bits = f32_to_bf16_bits(value);
        std::memcpy(to, &bits, sizeof(bits));
      } else {
        uint16_t bits;
        std::memcpy(&bits, from, sizeof(bits));
        const float value = bf16_bits_to_f32(bits);
        std::memcpy(to, &value, sizeof(value));
      }
    }
  }
}

void DefaultCpuBackend::fill(TensorView &t, float v) {
  if (t.is_contiguous() && t.dtype() == DType::F32) {
    float *p = reinterpret_cast<float *>(t.data());
    const uint64_t n = t.numel();
    for (uint64_t i = 0; i < n; ++i) {
      p[i] = v;
    }
    return;
  }
  const uint64_t prefix_count = view_geometry::prefix_count(t, 1);
  const int64_t col_count = t.dim(t.rank() - 1);
  for (uint64_t p = 0; p < prefix_count; ++p) {
    for (int64_t c = 0; c < col_count; ++c) {
      CpuMemOperations::store_f32_prefix_last1(t, p, c, v);
    }
  }
}

void DefaultCpuBackend::add(const TensorView &a, const TensorView &b, TensorView &out) {
  if (a.is_contiguous() && b.is_contiguous() && out.is_contiguous() &&
      a.dtype() == DType::F32 && b.dtype() == DType::F32 &&
      out.dtype() == DType::F32) {
    const float *ap = reinterpret_cast<const float *>(a.data());
    const float *bp = reinterpret_cast<const float *>(b.data());
    float *op = reinterpret_cast<float *>(out.data());
    const uint64_t total = a.numel();
    if (total == b.numel() && total == out.numel()) {
      for (uint64_t i = 0; i < total; ++i) {
        op[i] = ap[i] + bp[i];
      }
      return;
    }
    const int64_t last_dim = a.rank() == 0 ? 1 : a.dim(a.rank() - 1);
    if (a.rank() == 3 && b.rank() == 2 && out.rank() == 3 &&
        a.dim(1) == b.dim(0) && a.dim(2) == b.dim(1) &&
        out.dim(0) == a.dim(0) && out.dim(1) == a.dim(1) &&
        out.dim(2) == a.dim(2) && last_dim > 0 &&
        b.numel() == static_cast<uint64_t>(a.dim(1) * a.dim(2)) &&
        total == out.numel()) {
      const uint64_t plane =
          static_cast<uint64_t>(a.dim(1)) * static_cast<uint64_t>(a.dim(2));
      for (uint64_t i = 0; i < total; ++i) {
        op[i] = ap[i] + bp[i % plane];
      }
      return;
    }
    throw std::runtime_error("DefaultCpuBackend::add: numel or broadcast shape mismatch");
  }
  if (a.rank() == 3 && b.rank() == 2 && out.rank() == 3 &&
      a.dim(1) == b.dim(0) && a.dim(2) == b.dim(1) &&
      out.dim(0) == a.dim(0) && out.dim(1) == a.dim(1) &&
      out.dim(2) == a.dim(2)) {
    const int64_t seq_len = a.dim(1);
    const int64_t col_count = a.dim(2);
    const uint64_t prefix_count = view_geometry::prefix_count(a, 1);
    for (uint64_t p = 0; p < prefix_count; ++p) {
      const int64_t semantic_row =
          static_cast<int64_t>(p % static_cast<uint64_t>(seq_len));
      for (int64_t c = 0; c < col_count; ++c) {
        const float av = CpuMemOperations::load_f32_prefix_last1(a, p, c);
        const float bv = CpuMemOperations::load_f32(b, semantic_row, c);
        CpuMemOperations::store_f32_prefix_last1(out, p, c, av + bv);
      }
    }
    return;
  }
  const uint64_t an = a.numel();
  checker().check(CheckKind::Contract,
                  an == b.numel() && an == out.numel(),
                  "DefaultCpuBackend add", "numel mismatch");
  const uint64_t prefix_count = view_geometry::prefix_count(a, 1);
  const int64_t col_count = a.dim(a.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      CpuMemOperations::store_f32_prefix_last1(
          out, r, c, CpuMemOperations::load_f32_prefix_last1(a, r, c) +
                         CpuMemOperations::load_f32_prefix_last1(b, r, c));
    }
  }
}

void DefaultCpuBackend::add_inplace(TensorView &a, const TensorView &b) {
  if (a.is_contiguous() && b.is_contiguous() && a.dtype() == DType::F32 &&
      b.dtype() == DType::F32) {
    const uint64_t n = a.numel();
    checker().check(CheckKind::Contract, n == b.numel(),
                    "DefaultCpuBackend add_inplace", "numel mismatch");
    float *ap = reinterpret_cast<float *>(a.data());
    const float *bp = reinterpret_cast<const float *>(b.data());
    for (uint64_t i = 0; i < n; ++i) {
      ap[i] += bp[i];
    }
    return;
  }
  const uint64_t prefix_count = view_geometry::prefix_count(a, 1);
  const int64_t col_count = a.dim(a.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      CpuMemOperations::store_f32_prefix_last1(
          a, r, c, CpuMemOperations::load_f32_prefix_last1(a, r, c) +
                       CpuMemOperations::load_f32_prefix_last1(b, r, c));
    }
  }
}

void DefaultCpuBackend::add_bias_rowwise(const TensorView &x,
                                  const TensorView &bias_1xC,
                                  TensorView &out) {
  if (x.is_contiguous() && bias_1xC.is_contiguous() && out.is_contiguous() &&
      x.dtype() == DType::F32 && bias_1xC.dtype() == DType::F32 &&
      out.dtype() == DType::F32) {
    const int64_t col_count = x.rank() == 0 ? 1 : x.dim(x.rank() - 1);
    const uint64_t total = x.numel();
    checker().check(CheckKind::Contract,
                    col_count > 0 &&
                        total % static_cast<uint64_t>(col_count) == 0 &&
                        bias_1xC.numel() == static_cast<uint64_t>(col_count) &&
                        out.numel() == total,
                    "DefaultCpuBackend add_bias_rowwise",
                    "semantic shape mismatch");
    const float *xp = reinterpret_cast<const float *>(x.data());
    const float *bp = reinterpret_cast<const float *>(bias_1xC.data());
    float *op = reinterpret_cast<float *>(out.data());
    for (uint64_t i = 0; i < total; ++i) {
      op[i] = xp[i] + bp[i % static_cast<uint64_t>(col_count)];
    }
    return;
  }
  const uint64_t prefix_count = view_geometry::prefix_count(x, 1);
  const int64_t col_count = x.dim(x.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      CpuMemOperations::store_f32_prefix_last1(
          out, r, c,
          CpuMemOperations::load_f32_prefix_last1(x, r, c) +
              CpuMemOperations::load_f32(bias_1xC, 0, c));
    }
  }
}

void DefaultCpuBackend::add_bias_relu_rowwise(const TensorView &x,
                                              const TensorView &bias_1xC,
                                              TensorView &out) {
  if (x.is_contiguous() && bias_1xC.is_contiguous() && out.is_contiguous() &&
      x.dtype() == DType::F32 && bias_1xC.dtype() == DType::F32 &&
      out.dtype() == DType::F32) {
    const int64_t col_count = x.rank() == 0 ? 1 : x.dim(x.rank() - 1);
    const uint64_t total = x.numel();
    checker().check(CheckKind::Contract,
                    col_count > 0 &&
                        total % static_cast<uint64_t>(col_count) == 0 &&
                        bias_1xC.numel() == static_cast<uint64_t>(col_count) &&
                        out.numel() == total,
                    "DefaultCpuBackend add_bias_relu_rowwise",
                    "semantic shape mismatch");
    const float *xp = reinterpret_cast<const float *>(x.data());
    const float *bp = reinterpret_cast<const float *>(bias_1xC.data());
    float *op = reinterpret_cast<float *>(out.data());
    for (uint64_t i = 0; i < total; ++i) {
      const float value = xp[i] + bp[i % static_cast<uint64_t>(col_count)];
      op[i] = value > 0.0f ? value : 0.0f;
    }
    return;
  }
  const uint64_t prefix_count = view_geometry::prefix_count(x, 1);
  const int64_t col_count = x.dim(x.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      const float value = CpuMemOperations::load_f32_prefix_last1(x, r, c) +
                          CpuMemOperations::load_f32(bias_1xC, 0, c);
      CpuMemOperations::store_f32_prefix_last1(
          out, r, c, value > 0.0f ? value : 0.0f);
    }
  }
}

void DefaultCpuBackend::add_bias_relu_rowwise_inplace(
    TensorView &x, const TensorView &bias_1xC) {
  if (x.is_contiguous() && bias_1xC.is_contiguous() &&
      x.dtype() == DType::F32 && bias_1xC.dtype() == DType::F32) {
    const int64_t col_count = x.rank() == 0 ? 1 : x.dim(x.rank() - 1);
    const uint64_t total = x.numel();
    checker().check(CheckKind::Contract,
                    col_count > 0 &&
                        total % static_cast<uint64_t>(col_count) == 0 &&
                        bias_1xC.numel() == static_cast<uint64_t>(col_count),
                    "DefaultCpuBackend add_bias_relu_rowwise_inplace",
                    "semantic shape mismatch");
    float *xp = reinterpret_cast<float *>(x.data());
    const float *bp = reinterpret_cast<const float *>(bias_1xC.data());
    for (uint64_t i = 0; i < total; ++i) {
      const float value = xp[i] + bp[i % static_cast<uint64_t>(col_count)];
      xp[i] = value > 0.0f ? value : 0.0f;
    }
    return;
  }
  const uint64_t prefix_count = view_geometry::prefix_count(x, 1);
  const int64_t col_count = x.dim(x.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      const float value = CpuMemOperations::load_f32_prefix_last1(x, r, c) +
                          CpuMemOperations::load_f32(bias_1xC, 0, c);
      CpuMemOperations::store_f32_prefix_last1(
          x, r, c, value > 0.0f ? value : 0.0f);
    }
  }
}

void DefaultCpuBackend::mul_scalar(const TensorView &x, float s, TensorView &out) {
  if (x.is_contiguous() && out.is_contiguous() && x.dtype() == DType::F32 &&
      out.dtype() == DType::F32) {
    const uint64_t n = x.numel();
    checker().check(CheckKind::Contract, n == out.numel(),
                    "DefaultCpuBackend mul_scalar", "numel mismatch");
    const float *xp = reinterpret_cast<const float *>(x.data());
    float *op = reinterpret_cast<float *>(out.data());
    for (uint64_t i = 0; i < n; ++i) {
      op[i] = xp[i] * s;
    }
    return;
  }
  const uint64_t prefix_count = view_geometry::prefix_count(x, 1);
  const int64_t col_count = x.dim(x.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      CpuMemOperations::store_f32_prefix_last1(
          out, r, c, CpuMemOperations::load_f32_prefix_last1(x, r, c) * s);
    }
  }
}

float DefaultCpuBackend::sum_squares_f32(const TensorView &x) {
  checker().check_supported(x, Device::CPU, DType::F32, true,
                            "DefaultCpuBackend sum_squares_f32 x");
  const float *p = reinterpret_cast<const float *>(x.data());
  const uint64_t n = x.numel();
  double sum_sq = 0.0;
  for (uint64_t i = 0; i < n; ++i) {
    const double v = static_cast<double>(p[i]);
    sum_sq += v * v;
  }
  return static_cast<float>(sum_sq);
}

void DefaultCpuBackend::relu(const TensorView &x, TensorView &out) {
  if (x.is_contiguous() && out.is_contiguous() && x.dtype() == DType::F32 &&
      out.dtype() == DType::F32) {
    const uint64_t n = x.numel();
    checker().check(CheckKind::Contract, n == out.numel(),
                    "DefaultCpuBackend relu", "numel mismatch");
    const float *xp = reinterpret_cast<const float *>(x.data());
    float *op = reinterpret_cast<float *>(out.data());
    for (uint64_t i = 0; i < n; ++i) {
      op[i] = xp[i] > 0.0f ? xp[i] : 0.0f;
    }
    return;
  }
  const uint64_t prefix_count = view_geometry::prefix_count(x, 1);
  const int64_t col_count = x.dim(x.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      const float value = CpuMemOperations::load_f32_prefix_last1(x, r, c);
      CpuMemOperations::store_f32_prefix_last1(out, r, c,
                                     value > 0.0f ? value : 0.0f);
    }
  }
}

void DefaultCpuBackend::relu_backward(const TensorView &preact, const TensorView &dout,
                               TensorView &dx) {
  if (preact.is_contiguous() && dout.is_contiguous() && dx.is_contiguous() &&
      preact.dtype() == DType::F32 && dout.dtype() == DType::F32 &&
      dx.dtype() == DType::F32) {
    const uint64_t n = preact.numel();
    checker().check(CheckKind::Contract,
                    n == dout.numel() && n == dx.numel(),
                    "DefaultCpuBackend relu_backward", "numel mismatch");
    const float *pp = reinterpret_cast<const float *>(preact.data());
    const float *dp = reinterpret_cast<const float *>(dout.data());
    float *xp = reinterpret_cast<float *>(dx.data());
    for (uint64_t i = 0; i < n; ++i) {
      xp[i] = pp[i] > 0.0f ? dp[i] : 0.0f;
    }
    return;
  }
  const uint64_t prefix_count = view_geometry::prefix_count(preact, 1);
  const int64_t col_count = preact.dim(preact.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      const float g = CpuMemOperations::load_f32_prefix_last1(preact, r, c) > 0.0f
                          ? CpuMemOperations::load_f32_prefix_last1(dout, r, c)
                          : 0.0f;
      CpuMemOperations::store_f32_prefix_last1(dx, r, c, g);
    }
  }
}

void DefaultCpuBackend::relu_backward_inplace(const TensorView &preact,
                                              TensorView &dout_dx) {
  if (preact.is_contiguous() && dout_dx.is_contiguous() &&
      preact.dtype() == DType::F32 && dout_dx.dtype() == DType::F32) {
    const uint64_t n = preact.numel();
    checker().check(CheckKind::Contract, n == dout_dx.numel(),
                    "DefaultCpuBackend relu_backward_inplace",
                    "numel mismatch");
    const float *pp = reinterpret_cast<const float *>(preact.data());
    float *dp = reinterpret_cast<float *>(dout_dx.data());
    for (uint64_t i = 0; i < n; ++i) {
      dp[i] = pp[i] > 0.0f ? dp[i] : 0.0f;
    }
    return;
  }
  const uint64_t prefix_count =
      view_geometry::prefix_count(preact, 1);
  const int64_t col_count = preact.dim(preact.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      const float g =
          CpuMemOperations::load_f32_prefix_last1(preact, r, c) > 0.0f
              ? CpuMemOperations::load_f32_prefix_last1(dout_dx, r, c)
              : 0.0f;
      CpuMemOperations::store_f32_prefix_last1(dout_dx, r, c, g);
    }
  }
}

namespace {

// GELU, tanh form, and its derivative, in FP32.
constexpr float kGeluSqrt2OverPi = 0.7978845608028654f;
constexpr float kGeluCubic = 0.044715f;

float gelu_tanh(float v) {
  const float t = std::tanh(kGeluSqrt2OverPi * (v + kGeluCubic * v * v * v));
  return 0.5f * v * (1.0f + t);
}

float gelu_tanh_grad(float v) {
  const float t = std::tanh(kGeluSqrt2OverPi * (v + kGeluCubic * v * v * v));
  return 0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * kGeluSqrt2OverPi *
                                 (1.0f + 3.0f * kGeluCubic * v * v);
}

} // namespace

void DefaultCpuBackend::add_bias_gelu_rowwise(const TensorView &x,
                                              const TensorView &bias_1xC,
                                              TensorView &pre,
                                              TensorView &out) {
  const bool store_pre = pre.data() != nullptr;
  const uint64_t prefix_count = view_geometry::prefix_count(x, 1);
  const int64_t col_count = x.dim(x.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      const float value = CpuMemOperations::load_f32_prefix_last1(x, r, c) +
                          CpuMemOperations::load_f32(bias_1xC, 0, c);
      if (store_pre) {
        CpuMemOperations::store_f32_prefix_last1(pre, r, c, value);
      }
      CpuMemOperations::store_f32_prefix_last1(out, r, c, gelu_tanh(value));
    }
  }
}

void DefaultCpuBackend::gelu_backward(const TensorView &pre,
                                      const TensorView &dout, TensorView &dx) {
  const uint64_t prefix_count = view_geometry::prefix_count(pre, 1);
  const int64_t col_count = pre.dim(pre.rank() - 1);
  for (uint64_t r = 0; r < prefix_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      const float g =
          CpuMemOperations::load_f32_prefix_last1(dout, r, c) *
          gelu_tanh_grad(CpuMemOperations::load_f32_prefix_last1(pre, r, c));
      CpuMemOperations::store_f32_prefix_last1(dx, r, c, g);
    }
  }
}

void DefaultCpuBackend::row_sum(const TensorView &x, TensorView &out_1xC) {
  if (x.is_contiguous() && out_1xC.is_contiguous() && x.dtype() == DType::F32 &&
      out_1xC.dtype() == DType::F32) {
    const int64_t col_count = x.rank() == 0 ? 1 : x.dim(x.rank() - 1);
    const uint64_t total = x.numel();
    checker().check(CheckKind::Contract,
                    col_count > 0 &&
                        total % static_cast<uint64_t>(col_count) == 0 &&
                        out_1xC.numel() == static_cast<uint64_t>(col_count),
                    "DefaultCpuBackend row_sum", "semantic shape mismatch");
    const uint64_t prefix_count = total / static_cast<uint64_t>(col_count);
    const float *xp = reinterpret_cast<const float *>(x.data());
    float *op = reinterpret_cast<float *>(out_1xC.data());
    for (int64_t c = 0; c < col_count; ++c) {
      float acc = 0.0f;
      for (uint64_t p = 0; p < prefix_count; ++p) {
        acc += xp[p * static_cast<uint64_t>(col_count) +
                  static_cast<uint64_t>(c)];
      }
      op[c] = acc;
    }
    return;
  }
  const uint64_t prefix_count = view_geometry::prefix_count(x, 1);
  const int64_t col_count = x.dim(x.rank() - 1);
  for (int64_t c = 0; c < col_count; ++c) {
    float acc = 0.0f;
    for (uint64_t r = 0; r < prefix_count; ++r) {
      acc += CpuMemOperations::load_f32_prefix_last1(x, r, c);
    }
    CpuMemOperations::store_f32(out_1xC, 0, c, acc);
  }
}

void DefaultCpuBackend::gemm(const TensorView &a, const TensorView &b,
                             TensorView &out) {
  const int64_t row_count = a.shape().dim(0);
  const int64_t inner_dim = a.shape().dim(1);
  const int64_t col_count = b.shape().dim(1);
  for (int64_t r = 0; r < row_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      float acc = 0.0f;
      for (int64_t k = 0; k < inner_dim; ++k) {
        acc += CpuMemOperations::load_f32(a, r, k) * CpuMemOperations::load_f32(b, k, c);
      }
      CpuMemOperations::store_f32(out, r, c, acc);
    }
  }
}

void DefaultCpuBackend::gemm_ranked_matrix_rhs(const TensorView &a,
                                               const TensorView &b,
                                               TensorView &out) {
  const uint64_t prefix_count = view_geometry::prefix_count(a, 2);
  const int64_t m = a.dim(a.rank() - 2);
  const int64_t k = a.dim(a.rank() - 1);
  const int64_t n = b.dim(1);
  for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
    for (int64_t r = 0; r < m; ++r) {
      for (int64_t c = 0; c < n; ++c) {
        float acc = 0.0f;
        for (int64_t kk = 0; kk < k; ++kk) {
          acc += CpuMemOperations::load_f32_prefix_last2(a, prefix, r, kk) *
                 CpuMemOperations::load_f32(b, kk, c);
        }
        CpuMemOperations::store_f32_prefix_last2(out, prefix, r, c, acc);
      }
    }
  }
}

void DefaultCpuBackend::gemm_ranked_matrix_rhs_t(const TensorView &a,
                                                 const TensorView &b,
                                                 TensorView &out) {
  const uint64_t prefix_count = view_geometry::prefix_count(a, 2);
  const int64_t m = a.dim(a.rank() - 2);
  const int64_t k = a.dim(a.rank() - 1);
  const int64_t n = b.dim(0);
  for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
    for (int64_t r = 0; r < m; ++r) {
      for (int64_t c = 0; c < n; ++c) {
        float acc = 0.0f;
        for (int64_t kk = 0; kk < k; ++kk) {
          acc += CpuMemOperations::load_f32_prefix_last2(a, prefix, r, kk) *
                 CpuMemOperations::load_f32(b, c, kk);
        }
        CpuMemOperations::store_f32_prefix_last2(out, prefix, r, c, acc);
      }
    }
  }
}

void DefaultCpuBackend::gemm_ranked_reduce_lhs_t_accumulate(const TensorView &a,
                                                            const TensorView &b,
                                                            TensorView &out) {
  const uint64_t prefix_count = view_geometry::prefix_count(a, 2);
  const int64_t shared_dim = a.dim(a.rank() - 2);
  const int64_t out_rows = a.dim(a.rank() - 1);
  const int64_t out_cols = b.dim(b.rank() - 1);
  for (int64_t r = 0; r < out_rows; ++r) {
    for (int64_t c = 0; c < out_cols; ++c) {
      float acc = 0.0f;
      for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
        for (int64_t k = 0; k < shared_dim; ++k) {
          acc += CpuMemOperations::load_f32_prefix_last2(a, prefix, k, r) *
                 CpuMemOperations::load_f32_prefix_last2(b, prefix, k, c);
        }
      }
      CpuMemOperations::store_f32(out, r, c,
                                  CpuMemOperations::load_f32(out, r, c) + acc);
    }
  }
}

void DefaultCpuBackend::gemm_ranked_reduce_lhs_t(const TensorView &a,
                                                 const TensorView &b,
                                                 TensorView &out) {
  const uint64_t prefix_count = view_geometry::prefix_count(a, 2);
  const int64_t shared_dim = a.dim(a.rank() - 2);
  const int64_t out_rows = a.dim(a.rank() - 1);
  const int64_t out_cols = b.dim(b.rank() - 1);
  for (int64_t r = 0; r < out_rows; ++r) {
    for (int64_t c = 0; c < out_cols; ++c) {
      float acc = 0.0f;
      for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
        for (int64_t k = 0; k < shared_dim; ++k) {
          acc += CpuMemOperations::load_f32_prefix_last2(a, prefix, k, r) *
                 CpuMemOperations::load_f32_prefix_last2(b, prefix, k, c);
        }
      }
      CpuMemOperations::store_f32(out, r, c, acc);
    }
  }
}

void DefaultCpuBackend::gemm_batched(const TensorView &a, const TensorView &b,
                                     TensorView &out) {
  const uint64_t prefix_count = view_geometry::prefix_count(a, 2);
  const int64_t m = a.dim(a.rank() - 2);
  const int64_t k = a.dim(a.rank() - 1);
  const int64_t n = b.dim(b.rank() - 1);
  for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
    for (int64_t r = 0; r < m; ++r) {
      for (int64_t c = 0; c < n; ++c) {
        float acc = 0.0f;
        for (int64_t kk = 0; kk < k; ++kk) {
          acc += CpuMemOperations::load_f32_prefix_last2(a, prefix, r, kk) *
                 CpuMemOperations::load_f32_prefix_last2(b, prefix, kk, c);
        }
        CpuMemOperations::store_f32_prefix_last2(out, prefix, r, c, acc);
      }
    }
  }
}

void DefaultCpuBackend::gemm_batched_lhs_t(const TensorView &a,
                                           const TensorView &b,
                                           TensorView &out) {
  const uint64_t prefix_count = view_geometry::prefix_count(a, 2);
  const int64_t shared_dim = a.dim(a.rank() - 2);
  const int64_t out_rows = a.dim(a.rank() - 1);
  const int64_t out_cols = b.dim(b.rank() - 1);
  for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
    for (int64_t r = 0; r < out_rows; ++r) {
      for (int64_t c = 0; c < out_cols; ++c) {
        float acc = 0.0f;
        for (int64_t k = 0; k < shared_dim; ++k) {
          acc += CpuMemOperations::load_f32_prefix_last2(a, prefix, k, r) *
                 CpuMemOperations::load_f32_prefix_last2(b, prefix, k, c);
        }
        CpuMemOperations::store_f32_prefix_last2(out, prefix, r, c, acc);
      }
    }
  }
}

void DefaultCpuBackend::gemm_batched_rhs_t(const TensorView &a,
                                           const TensorView &b,
                                           TensorView &out) {
  const uint64_t prefix_count = view_geometry::prefix_count(a, 2);
  const int64_t m = a.dim(a.rank() - 2);
  const int64_t k = a.dim(a.rank() - 1);
  const int64_t n = b.dim(b.rank() - 2);
  for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
    for (int64_t r = 0; r < m; ++r) {
      for (int64_t c = 0; c < n; ++c) {
        float acc = 0.0f;
        for (int64_t kk = 0; kk < k; ++kk) {
          acc += CpuMemOperations::load_f32_prefix_last2(a, prefix, r, kk) *
                 CpuMemOperations::load_f32_prefix_last2(b, prefix, c, kk);
        }
        CpuMemOperations::store_f32_prefix_last2(out, prefix, r, c, acc);
      }
    }
  }
}

void DefaultCpuBackend::transpose(const TensorView &x, TensorView &out) {
  const int64_t row_count = x.shape().dim(0);
  const int64_t col_count = x.shape().dim(1);
  for (int64_t r = 0; r < row_count; ++r) {
    for (int64_t c = 0; c < col_count; ++c) {
      CpuMemOperations::store_f32(out, c, r, CpuMemOperations::load_f32(x, r, c));
    }
  }
}

void DefaultCpuBackend::layernorm_forward(const TensorView &x,
                                   const TensorView &gamma_1xC,
                                   const TensorView &beta_1xC,
                                   TensorView &out) {
  const uint64_t prefix_count = view_geometry::prefix_count(x, 1);
  const int64_t model_dim = x.dim(x.rank() - 1);
  const float eps = 1e-5f;
  for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
    double mean = 0.0;
    for (int64_t c = 0; c < model_dim; ++c) {
      mean += CpuMemOperations::load_f32_prefix_last1(x, prefix, c);
    }
    mean /= static_cast<double>(model_dim);

    double var = 0.0;
    for (int64_t c = 0; c < model_dim; ++c) {
      const double d =
          static_cast<double>(CpuMemOperations::load_f32_prefix_last1(x, prefix, c)) - mean;
      var += d * d;
    }
    var /= static_cast<double>(model_dim);
    const float inv_std = 1.0f / std::sqrt(static_cast<float>(var) + eps);

    for (int64_t c = 0; c < model_dim; ++c) {
      const float xn = (CpuMemOperations::load_f32_prefix_last1(x, prefix, c) -
                        static_cast<float>(mean)) *
                       inv_std;
      const float y = xn * CpuMemOperations::load_f32(gamma_1xC, 0, c) +
                      CpuMemOperations::load_f32(beta_1xC, 0, c);
      CpuMemOperations::store_f32_prefix_last1(out, prefix, c, y);
    }
  }
}

void DefaultCpuBackend::layernorm_backward(const TensorView &x,
                                    const TensorView &gamma_1xC,
                                    const TensorView &dout, TensorView &dx,
                                    TensorView &dgamma_1xC,
                                    TensorView &dbeta_1xC) {
  const uint64_t prefix_count = view_geometry::prefix_count(x, 1);
  const int64_t model_dim = x.dim(x.rank() - 1);
  const float eps = 1e-5f;
  for (int64_t c = 0; c < model_dim; ++c) {
    CpuMemOperations::store_f32(dgamma_1xC, 0, c, 0.0f);
    CpuMemOperations::store_f32(dbeta_1xC, 0, c, 0.0f);
  }
  for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
    double mean = 0.0;
    for (int64_t c = 0; c < model_dim; ++c) {
      mean += CpuMemOperations::load_f32_prefix_last1(x, prefix, c);
    }
    mean /= static_cast<double>(model_dim);

    double var = 0.0;
    for (int64_t c = 0; c < model_dim; ++c) {
      const double d =
          static_cast<double>(CpuMemOperations::load_f32_prefix_last1(x, prefix, c)) - mean;
      var += d * d;
    }
    var /= static_cast<double>(model_dim);
    const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));

    double sum_dxhat = 0.0;
    double sum_dxhat_xhat = 0.0;
    for (int64_t c = 0; c < model_dim; ++c) {
      const double xhat =
          (static_cast<double>(CpuMemOperations::load_f32_prefix_last1(x, prefix, c)) - mean) *
          inv_std;
      const double g = static_cast<double>(CpuMemOperations::load_f32(gamma_1xC, 0, c));
      const double dyi =
          static_cast<double>(CpuMemOperations::load_f32_prefix_last1(dout, prefix, c));
      const double dxhat = dyi * g;
      sum_dxhat += dxhat;
      sum_dxhat_xhat += dxhat * xhat;
      CpuMemOperations::store_f32(dgamma_1xC, 0, c,
                        CpuMemOperations::load_f32(dgamma_1xC, 0, c) +
                            static_cast<float>(dyi * xhat));
      CpuMemOperations::store_f32(dbeta_1xC, 0, c,
                        CpuMemOperations::load_f32(dbeta_1xC, 0, c) +
                            static_cast<float>(dyi));
    }

    for (int64_t c = 0; c < model_dim; ++c) {
      const double xhat =
          (static_cast<double>(CpuMemOperations::load_f32_prefix_last1(x, prefix, c)) - mean) *
          inv_std;
      const double g = static_cast<double>(CpuMemOperations::load_f32(gamma_1xC, 0, c));
      const double dyi =
          static_cast<double>(CpuMemOperations::load_f32_prefix_last1(dout, prefix, c));
      const double dxhat = dyi * g;
      const double n = static_cast<double>(model_dim);
      const double dxi =
          (inv_std / n) * (n * dxhat - sum_dxhat - xhat * sum_dxhat_xhat);
      CpuMemOperations::store_f32_prefix_last1(dx, prefix, c, static_cast<float>(dxi));
    }
  }
}

void DefaultCpuBackend::embedding_lookup(const TensorView &table, const TensorView &ids,
                                  TensorView &out) {
  CpuMemOperations::check_index_dtype(ids, "DefaultCpuBackend::embedding_lookup");
  const int64_t vocab_size = table.dim(0);
  const int64_t model_dim = table.dim(1);
  const uint64_t token_count = ids.numel();
  const size_t out_last_axis = out.rank() - 1;
  for (uint64_t t = 0; t < token_count; ++t) {
    const int64_t idx = CpuMemOperations::load_index_linear(ids, t);
    if (idx < 0 || idx >= vocab_size) {
      throw std::runtime_error("DefaultCpuBackend::embedding_lookup: embedding id out of range");
    }
    uint8_t *dst =
        reinterpret_cast<uint8_t *>(out.data()) +
        view_geometry::prefix_byte_offset(out, t, 1);
    for (int64_t d = 0; d < model_dim; ++d) {
      const float v = CpuMemOperations::load_f32(table, idx, d);
      std::memcpy(dst + d * out.stride_bytes(out_last_axis), &v, sizeof(float));
    }
  }
}

void DefaultCpuBackend::accumulate_embedding_grads(const TensorView &ids,
                                            const TensorView &d_cur,
                                            TensorView &d_tok) {
  CpuMemOperations::check_index_dtype(ids, "DefaultCpuBackend::accumulate_embedding_grads");
  const uint64_t token_count = ids.numel();
  const int64_t model_dim = d_cur.dim(d_cur.rank() - 1);
  const int64_t vocab_size = d_tok.dim(0);
  for (uint64_t t = 0; t < token_count; ++t) {
    const int64_t idx = CpuMemOperations::load_index_linear(ids, t);
    if (idx < 0 || idx >= vocab_size) {
      throw std::runtime_error(
          "DefaultCpuBackend::accumulate_embedding_grads: token id out of range");
    }
    for (int64_t d = 0; d < model_dim; ++d) {
      const float g = CpuMemOperations::load_f32_prefix_last1(d_cur, t, d);
      CpuMemOperations::store_f32(d_tok, idx, d, CpuMemOperations::load_f32(d_tok, idx, d) + g);
    }
  }
}

void DefaultCpuBackend::cross_entropy_mean(const TensorView &logits,
                                    const TensorView &targets,
                                    TensorView &out_loss) {
  CpuMemOperations::check_index_dtype(targets, "DefaultCpuBackend::cross_entropy_mean");
  const uint64_t token_count = targets.numel();
  const int64_t vocab_size = logits.dim(logits.rank() - 1);
  double sum = 0.0;
  for (uint64_t t = 0; t < token_count; ++t) {
    const int64_t target = CpuMemOperations::load_index_linear(targets, t);
    if (target < 0 || target >= vocab_size) {
      throw std::runtime_error("DefaultCpuBackend::cross_entropy_mean: target out of range");
    }
    float max_logit = CpuMemOperations::load_f32_prefix_last1(logits, t, 0);
    for (int64_t c = 1; c < vocab_size; ++c) {
      max_logit = std::max(max_logit, CpuMemOperations::load_f32_prefix_last1(logits, t, c));
    }
    double lse = 0.0;
    for (int64_t c = 0; c < vocab_size; ++c) {
      lse += std::exp(static_cast<double>(
          CpuMemOperations::load_f32_prefix_last1(logits, t, c) - max_logit));
    }
    const double log_denom = static_cast<double>(max_logit) + std::log(lse);
    sum += log_denom -
           static_cast<double>(CpuMemOperations::load_f32_prefix_last1(logits, t, target));
  }
  CpuMemOperations::store_f32(out_loss, 0, 0,
                    static_cast<float>(sum / static_cast<double>(token_count)));
}

void DefaultCpuBackend::cross_entropy_mean_backward_inplace(TensorView &logits,
                                                     const TensorView &targets,
                                                     TensorView &out_loss) {
  cross_entropy_mean(logits, targets, out_loss);
  backward_from_logits_targets(logits, targets);
}

float DefaultCpuBackend::read_scalar_f32(const TensorView &x) {
  return CpuMemOperations::load_f32(x, 0, 0);
}

void DefaultCpuBackend::backward_from_logits_targets(TensorView &logits,
                                              const TensorView &targets) {
  CpuMemOperations::check_index_dtype(targets, "DefaultCpuBackend::backward_from_logits_targets");
  const uint64_t token_count = targets.numel();
  const int64_t vocab_size = logits.dim(logits.rank() - 1);
  const float inv_token_rows = 1.0f / static_cast<float>(token_count);
  for (uint64_t t = 0; t < token_count; ++t) {
    const int64_t target = CpuMemOperations::load_index_linear(targets, t);
    if (target < 0 || target >= vocab_size) {
      throw std::runtime_error("DefaultCpuBackend::backward_from_logits_targets: target out of range");
    }
    float max_logit = CpuMemOperations::load_f32_prefix_last1(logits, t, 0);
    for (int64_t c = 1; c < vocab_size; ++c) {
      max_logit = std::max(max_logit, CpuMemOperations::load_f32_prefix_last1(logits, t, c));
    }
    double sum = 0.0;
    for (int64_t c = 0; c < vocab_size; ++c) {
      sum += std::exp(static_cast<double>(
          CpuMemOperations::load_f32_prefix_last1(logits, t, c) - max_logit));
    }
    if (sum <= 0.0) {
      throw std::runtime_error("DefaultCpuBackend::backward_from_logits_targets: softmax sum <= 0");
    }
    for (int64_t c = 0; c < vocab_size; ++c) {
      const float p = static_cast<float>(
          std::exp(static_cast<double>(
                       CpuMemOperations::load_f32_prefix_last1(logits, t, c) - max_logit)) /
          sum);
      float gradient = p;
      if (c == target) {
        gradient -= 1.0f;
      }
      CpuMemOperations::store_f32_prefix_last1(logits, t, c, gradient * inv_token_rows);
    }
  }
}

void DefaultCpuBackend::softmax_rows(const TensorView &x, TensorView &out) {
  if (x.rank() >= 2 && out.rank() == x.rank()) {
    const uint64_t prefix_count = view_geometry::prefix_count(x, 1);
    const int64_t col_count = x.dim(x.rank() - 1);
    for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
      float max_value = CpuMemOperations::load_f32_prefix_last1(x, prefix, 0);
      for (int64_t c = 1; c < col_count; ++c) {
        max_value =
            std::max(max_value, CpuMemOperations::load_f32_prefix_last1(x, prefix, c));
      }
      double sum = 0.0;
      for (int64_t c = 0; c < col_count; ++c) {
        const float exponent = std::exp(
            CpuMemOperations::load_f32_prefix_last1(x, prefix, c) - max_value);
        CpuMemOperations::store_f32_prefix_last1(out, prefix, c, exponent);
        sum += static_cast<double>(exponent);
      }
      if (sum <= 0.0) {
        throw std::runtime_error("DefaultCpuBackend::softmax_rows: softmax sum <= 0");
      }
      const float inv_sum = static_cast<float>(1.0 / sum);
      for (int64_t c = 0; c < col_count; ++c) {
        CpuMemOperations::store_f32_prefix_last1(
            out, prefix, c,
            CpuMemOperations::load_f32_prefix_last1(out, prefix, c) * inv_sum);
      }
    }
    return;
  }
  const int64_t row_count = x.shape().dim(0);
  const int64_t col_count = x.shape().dim(1);
  for (int64_t r = 0; r < row_count; ++r) {
    float max_value = CpuMemOperations::load_f32(x, r, 0);
    for (int64_t c = 1; c < col_count; ++c) {
      max_value = std::max(max_value, CpuMemOperations::load_f32(x, r, c));
    }
    double sum = 0.0;
    for (int64_t c = 0; c < col_count; ++c) {
      const float exponent = std::exp(CpuMemOperations::load_f32(x, r, c) - max_value);
      CpuMemOperations::store_f32(out, r, c, exponent);
      sum += static_cast<double>(exponent);
    }
    if (sum <= 0.0) {
      throw std::runtime_error("DefaultCpuBackend::softmax_rows: softmax sum <= 0");
    }
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (int64_t c = 0; c < col_count; ++c) {
      CpuMemOperations::store_f32(out, r, c,
                        CpuMemOperations::load_f32(out, r, c) * inv_sum);
    }
  }
}

void DefaultCpuBackend::softmax_backward_rows(const TensorView &softmax,
                                       const TensorView &dout,
                                       TensorView &dx) {
  if (softmax.rank() >= 2 && dx.rank() == softmax.rank()) {
    const uint64_t prefix_count = view_geometry::prefix_count(softmax, 1);
    const int64_t col_count = softmax.dim(softmax.rank() - 1);
    for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
      float dot = 0.0f;
      for (int64_t c = 0; c < col_count; ++c) {
        dot += CpuMemOperations::load_f32_prefix_last1(softmax, prefix, c) *
               CpuMemOperations::load_f32_prefix_last1(dout, prefix, c);
      }
      for (int64_t c = 0; c < col_count; ++c) {
        const float s = CpuMemOperations::load_f32_prefix_last1(softmax, prefix, c);
        const float g = s * (CpuMemOperations::load_f32_prefix_last1(dout, prefix, c) - dot);
        CpuMemOperations::store_f32_prefix_last1(dx, prefix, c, g);
      }
    }
    return;
  }
  const int64_t row_count = softmax.shape().dim(0);
  const int64_t col_count = softmax.shape().dim(1);
  for (int64_t r = 0; r < row_count; ++r) {
    float dot = 0.0f;
    for (int64_t c = 0; c < col_count; ++c) {
      dot += CpuMemOperations::load_f32(softmax, r, c) * CpuMemOperations::load_f32(dout, r, c);
    }
    for (int64_t c = 0; c < col_count; ++c) {
      const float s = CpuMemOperations::load_f32(softmax, r, c);
      const float g = s * (CpuMemOperations::load_f32(dout, r, c) - dot);
      CpuMemOperations::store_f32(dx, r, c, g);
    }
  }
}

void DefaultCpuBackend::scaled_causal_softmax_rows(const TensorView &scores,
                                                   float scale,
                                                   TensorView &out) {
  const uint64_t prefix_count =
      view_geometry::prefix_count(scores, 1);
  const int64_t col_count = scores.dim(scores.rank() - 1);
  for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
    const int64_t local_row = static_cast<int64_t>(prefix % col_count);
    float max_value = -std::numeric_limits<float>::max();
    for (int64_t c = 0; c <= local_row; ++c) {
      max_value = std::max(
          max_value,
          CpuMemOperations::load_f32_prefix_last1(scores, prefix, c) * scale);
    }

    double sum = 0.0;
    for (int64_t c = 0; c < col_count; ++c) {
      float value = 0.0f;
      if (c <= local_row) {
        value = std::exp(
            CpuMemOperations::load_f32_prefix_last1(scores, prefix, c) *
                scale -
            max_value);
        sum += static_cast<double>(value);
      }
      CpuMemOperations::store_f32_prefix_last1(out, prefix, c, value);
    }
    if (sum <= 0.0) {
      throw std::runtime_error(
          "DefaultCpuBackend::scaled_causal_softmax_rows: softmax sum <= 0");
    }
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (int64_t c = 0; c <= local_row; ++c) {
      CpuMemOperations::store_f32_prefix_last1(
          out, prefix, c,
          CpuMemOperations::load_f32_prefix_last1(out, prefix, c) * inv_sum);
    }
  }
}

bool DefaultCpuBackend::supports_exec_context_iteration() const {
  return false;
}

void DefaultCpuBackend::start_exec_context_iteration() {
  throw std::runtime_error(
      "DefaultCpuBackend: exec context iteration is not supported");
}

void DefaultCpuBackend::finish_exec_context_iteration() {
  throw std::runtime_error(
      "DefaultCpuBackend: exec context iteration is not supported");
}

void DefaultCpuBackend::start_exec_context_group() {
  throw std::runtime_error(
      "DefaultCpuBackend: exec context group is not supported");
}

void DefaultCpuBackend::finish_exec_context_group() {
  throw std::runtime_error(
      "DefaultCpuBackend: exec context group is not supported");
}

void DefaultCpuBackend::gemm_batched_exec_context(const TensorView &,
                                                  const TensorView &,
                                                  TensorView &) {
  throw std::runtime_error(
      "DefaultCpuBackend: exec context batched gemm is not supported");
}

void DefaultCpuBackend::gemm_batched_rhs_t_exec_context(
    const TensorView &, const TensorView &, TensorView &) {
  throw std::runtime_error(
      "DefaultCpuBackend: exec context rhs-transposed batched gemm is not supported");
}

void DefaultCpuBackend::gemm_batched_lhs_t_exec_context(
    const TensorView &, const TensorView &, TensorView &) {
  throw std::runtime_error(
      "DefaultCpuBackend: exec context lhs-transposed batched gemm is not supported");
}

void DefaultCpuBackend::scaled_causal_softmax_rows_exec_context(
    const TensorView &, float, TensorView &) {
  throw std::runtime_error(
      "DefaultCpuBackend: exec context causal softmax is not supported");
}

void DefaultCpuBackend::softmax_backward_causal_rows_exec_context(
    const TensorView &, const TensorView &, TensorView &) {
  throw std::runtime_error(
      "DefaultCpuBackend: exec context causal softmax backward is not supported");
}

void DefaultCpuBackend::softmax_backward_causal_rows(const TensorView &softmax,
                                                     const TensorView &dout,
                                                     TensorView &dx) {
  const uint64_t prefix_count =
      view_geometry::prefix_count(softmax, 1);
  const int64_t col_count = softmax.dim(softmax.rank() - 1);
  for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
    const int64_t local_row = static_cast<int64_t>(prefix % col_count);
    float dot = 0.0f;
    for (int64_t c = 0; c <= local_row; ++c) {
      dot += CpuMemOperations::load_f32_prefix_last1(softmax, prefix, c) *
             CpuMemOperations::load_f32_prefix_last1(dout, prefix, c);
    }
    for (int64_t c = 0; c < col_count; ++c) {
      float g = 0.0f;
      if (c <= local_row) {
        const float s =
            CpuMemOperations::load_f32_prefix_last1(softmax, prefix, c);
        g = s * (CpuMemOperations::load_f32_prefix_last1(dout, prefix, c) -
                 dot);
      }
      CpuMemOperations::store_f32_prefix_last1(dx, prefix, c, g);
    }
  }
}

void DefaultCpuBackend::apply_causal_mask_inplace(TensorView &scores, float neg_inf) {
  if (scores.rank() >= 2) {
    const uint64_t prefix_count = view_geometry::prefix_count(scores, 2);
    const int64_t token_rows = scores.dim(scores.rank() - 2);
    const int64_t token_cols = scores.dim(scores.rank() - 1);
    checker().check(CheckKind::Contract, token_rows == token_cols,
                    "DefaultCpuBackend apply_causal_mask_inplace",
                    "scores must end with [T,T]");
    for (uint64_t prefix = 0; prefix < prefix_count; ++prefix) {
      for (int64_t i = 0; i < token_rows; ++i) {
        for (int64_t j = i + 1; j < token_cols; ++j) {
          CpuMemOperations::store_f32_prefix_last2(scores, prefix, i, j, neg_inf);
        }
      }
    }
    return;
  }
  const int64_t token_rows = scores.shape().dim(0);
  for (int64_t i = 0; i < token_rows; ++i) {
    for (int64_t j = i + 1; j < token_rows; ++j) {
      CpuMemOperations::store_f32(scores, i, j, neg_inf);
    }
  }
}

void DefaultCpuBackend::rotary_embedding_inplace(TensorView &x,
                                                 int64_t n_heads, float base,
                                                 bool inverse,
                                                 int64_t first_position) {
  const Checker &checks = checker();
  const char *who = "DefaultCpuBackend rotary_embedding_inplace";
  checks.check(CheckKind::Contract, x.rank() >= 2, who,
               "x must be [..., S, D]");
  const int64_t seq_len = x.dim(x.rank() - 2);
  const int64_t model_dim = x.dim(x.rank() - 1);
  checks.check(CheckKind::Contract, n_heads > 0 && model_dim % n_heads == 0,
               who, "D must divide by n_heads");
  const int64_t head_dim = model_dim / n_heads;
  checks.check(CheckKind::Contract, head_dim % 2 == 0, who,
               "head_dim must be even");
  const int64_t half = head_dim / 2;
  std::vector<float> inv_freq(static_cast<size_t>(half));
  for (int64_t i = 0; i < half; ++i) {
    inv_freq[static_cast<size_t>(i)] =
        std::pow(base, -2.0f * static_cast<float>(i) /
                           static_cast<float>(head_dim));
  }
  const float sign = inverse ? -1.0f : 1.0f;
  const uint64_t row_count = view_geometry::prefix_count(x, 1);
  for (uint64_t row = 0; row < row_count; ++row) {
    const float pos = static_cast<float>(
        first_position +
        static_cast<int64_t>(row % static_cast<uint64_t>(seq_len)));
    for (int64_t h = 0; h < n_heads; ++h) {
      for (int64_t i = 0; i < half; ++i) {
        const float angle = pos * inv_freq[static_cast<size_t>(i)];
        const float c = std::cos(angle);
        const float s = sign * std::sin(angle);
        const int64_t c1 = h * head_dim + i;
        const int64_t c2 = c1 + half;
        const float x1 = CpuMemOperations::load_f32_prefix_last1(x, row, c1);
        const float x2 = CpuMemOperations::load_f32_prefix_last1(x, row, c2);
        CpuMemOperations::store_f32_prefix_last1(x, row, c1, x1 * c - x2 * s);
        CpuMemOperations::store_f32_prefix_last1(x, row, c2, x1 * s + x2 * c);
      }
    }
  }
}

void DefaultCpuBackend::adamw_step(TensorView &params, const TensorView &grads,
                            TensorView &m, TensorView &v, uint64_t step,
                            float learning_rate, float beta1, float beta2,
                            float weight_decay, bool apply_weight_decay) {
  const Checker &checks = checker();
  const char *who = "DefaultCpuBackend adamw_step";
  checks.check(CheckKind::Contract, step >= 1, who, "step must be >= 1");
  checks.check_supported(params, Device::CPU, DType::F32, true,
                         "DefaultCpuBackend adamw_step params");
  checks.check_supported(grads, Device::CPU, DType::F32, true,
                         "DefaultCpuBackend adamw_step grads");
  checks.check_supported(m, Device::CPU, DType::F32, true,
                         "DefaultCpuBackend adamw_step m");
  checks.check_supported(v, Device::CPU, DType::F32, true,
                         "DefaultCpuBackend adamw_step v");

  checks.check_same_shape(params, grads, "DefaultCpuBackend adamw_step grads");
  checks.check_same_shape(params, m, "DefaultCpuBackend adamw_step m");
  checks.check_same_shape(params, v, "DefaultCpuBackend adamw_step v");
  checks.check_positive(learning_rate, who, "learning_rate");
  checks.check_range(beta1, 0.0, 1.0, Interval::ClosedOpen, who, "beta1");
  checks.check_range(beta2, 0.0, 1.0, Interval::ClosedOpen, who, "beta2");

  const int64_t n = params.shape().dim(0) * params.shape().dim(1);
  const double t = static_cast<double>(step);
  const float b1_corr =
      1.0f - static_cast<float>(std::pow(static_cast<double>(beta1), t));
  const float b2_corr =
      1.0f - static_cast<float>(std::pow(static_cast<double>(beta2), t));
  checks.check(CheckKind::Numeric, b1_corr > 0.0f && b2_corr > 0.0f, who,
               "invalid bias correction");

  float *p = params.f32();
  const float *g = grads.f32();
  float *m1 = m.f32();
  float *m2 = v.f32();
  constexpr float kEps = 1e-8f;
  for (int64_t i = 0; i < n; ++i) {
    const float grad = g[i];
    m1[i] = beta1 * m1[i] + (1.0f - beta1) * grad;
    m2[i] = beta2 * m2[i] + (1.0f - beta2) * grad * grad;

    const float mhat = m1[i] / b1_corr;
    const float vhat = m2[i] / b2_corr;
    const float adam = mhat / (std::sqrt(vhat) + kEps);
    const float decay = apply_weight_decay ? (weight_decay * p[i]) : 0.0f;
    p[i] -= learning_rate * (adam + decay);
  }
}

bool DefaultCpuBackend::is_file2device_read_supported() const { return true; }

void DefaultCpuBackend::read_file2device(const std::string &path, void *dst,
                                  uint64_t size, uint64_t file_offset) {
  if (size == 0) {
    return;
  }
  checker().check(CheckKind::Layout, dst != nullptr,
                  "DefaultCpuBackend read_file2device", "null destination");

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("DefaultCpuBackend::read_file2device: failed to open file");
  }
  in.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);
  if (!in) {
    throw std::runtime_error("DefaultCpuBackend::read_file2device: failed to seek file");
  }
  in.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(size));
  if (in.gcount() != static_cast<std::streamsize>(size)) {
    throw std::runtime_error("DefaultCpuBackend::read_file2device: short read");
  }
}

void DeviceBackend::causal_attention_forward(const TensorView &, int64_t,
                                             float, TensorView &,
                                             TensorView &) {
  throw std::runtime_error(
      "DeviceBackend: causal_attention_forward is not implemented by this "
      "backend (no LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT)");
}

void DeviceBackend::causal_attention_f32_forward(const TensorView &, int64_t,
                                                 float, TensorView &,
                                                 TensorView &) {
  throw std::runtime_error(
      "DeviceBackend: causal_attention_f32_forward is not implemented by this "
      "backend (no LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32)");
}

void DeviceBackend::causal_attention_f32_backward(const TensorView &,
                                                  const TensorView &,
                                                  const TensorView &,
                                                  const TensorView &, int64_t,
                                                  float, TensorView &) {
  throw std::runtime_error(
      "DeviceBackend: causal_attention_f32_backward is not implemented by this "
      "backend (no LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32)");
}

void DeviceBackend::causal_attention_backward(const TensorView &,
                                              const TensorView &,
                                              const TensorView &,
                                              const TensorView &, int64_t,
                                              float, TensorView &) {
  throw std::runtime_error(
      "DeviceBackend: causal_attention_backward is not implemented by this "
      "backend (no LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT)");
}

void DeviceBackend::linear_forward(const TensorView &, const TensorView &,
                                   const TensorView &, bool, TensorView &) {
  throw std::runtime_error(
      "DeviceBackend: linear_forward is not implemented by this backend (no "
      "LITNICE_BACKEND_FUSED_LINEAR)");
}

void DeviceBackend::linear_backward_params(const TensorView &,
                                           const TensorView &, TensorView &,
                                           TensorView &) {
  throw std::runtime_error(
      "DeviceBackend: linear_backward_params is not implemented by this "
      "backend (no LITNICE_BACKEND_FUSED_LINEAR)");
}

void DeviceBackend::linear_backward_params_accumulate(const TensorView &,
                                                      const TensorView &,
                                                      TensorView &,
                                                      TensorView &) {
  throw std::runtime_error(
      "DeviceBackend: linear_backward_params_accumulate is not implemented by "
      "this backend (no LITNICE_BACKEND_FUSED_LINEAR)");
}

void DeviceBackend::linear_forward_gelu(const TensorView &, const TensorView &,
                                        const TensorView &, TensorView &) {
  throw std::runtime_error(
      "DeviceBackend: linear_forward_gelu is not implemented by this backend "
      "(no LITNICE_BACKEND_FUSED_LINEAR_GELU)");
}

void DeviceBackend::linear_forward_gelu_aux(const TensorView &,
                                            const TensorView &,
                                            const TensorView &, TensorView &,
                                            TensorView &) {
  throw std::runtime_error(
      "DeviceBackend: linear_forward_gelu_aux is not implemented by this "
      "backend (no LITNICE_BACKEND_FUSED_LINEAR_GELU)");
}

void DeviceBackend::linear_backward_input_dgelu(const TensorView &,
                                                const TensorView &,
                                                const TensorView &,
                                                TensorView &) {
  throw std::runtime_error(
      "DeviceBackend: linear_backward_input_dgelu is not implemented by this "
      "backend (no LITNICE_BACKEND_FUSED_LINEAR_GELU)");
}

void DeviceBackend::test_entry(uint32_t op, const std::vector<const TensorView *> &,
                               const std::vector<float> &) {
  throw std::runtime_error("DeviceBackend: test_entry (test op " + std::to_string(op) +
                           ") is not provided by this backend (no "
                           "LITNICE_BACKEND_CAP_TEST_ENTRY)");
}

std::unique_ptr<DeviceBackend> DeviceBackend::create_instance(
    const Config &cfg, const std::vector<IBackendObserver *> &observers) {
  std::unique_ptr<DeviceBackend> backend;
  if (!cfg.backend.overlays.empty() && cfg.backend.library.empty()) {
    throw std::runtime_error(
        "DeviceBackend: backend.overlays needs backend.library: overlays add to a "
        "backend library, not to the built-in CPU backend");
  }
  if (!cfg.backend.library.empty()) {
    backend = std::make_unique<DynamicLibraryBackend>(cfg.backend.library,
                                                      cfg.backend.overlays);
  } else {
    backend = std::make_unique<DefaultCpuBackend>();
  }
  if (observers.empty()) return backend;
  for (IBackendObserver *observer : observers) {
    if (observer != nullptr) observer->on_backend_ready(*backend);
  }
  return std::make_unique<ObservedBackend>(std::move(backend), observers);
}
