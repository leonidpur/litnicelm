// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "memory/memory_resource_info.hpp"
#include "backend_timing.hpp"

#include <config.hpp>
#include "tensor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class IBackendObserver;

// What a backend is made of: backend.library and the overlays of
// backend.overlays, for the load log, inspect and setup-check messages.
struct BackendComposition {
  std::string base = "the built-in CPU backend";
  std::vector<std::string> overlays;  // in list order
  std::vector<std::string> lines;     // per overlay: the bits and entries it adds
};

class DeviceBackend {
public:
  static std::unique_ptr<DeviceBackend> create_instance(
      const Config &cfg,
      const std::vector<IBackendObserver *> &observers = {});

  virtual ~DeviceBackend() = default;
  virtual Device device() const = 0;
  virtual void *alloc(uint64_t bytes, uint32_t alignment) = 0;
  virtual void free(void *ptr) = 0;
  virtual DeviceMemoryInfo memory_info() const = 0;
  // The LITNICE_BACKEND_PRECISION_* bits of the kernel variants this backend has.
  virtual uint32_t precision_variants() const = 0;
  virtual void copy_host2device(void *dst, const void *src, uint64_t bytes) = 0;
  virtual void copy_device2host(void *dst, const void *src, uint64_t bytes) = 0;
  virtual void copy(const TensorView &src, TensorView &dst) = 0;
  // Same shape, F32 -> BF16 or BF16 -> F32; F32 -> BF16 rounds to nearest
  // even and keeps NaN (with its sign) and Inf, like f32_to_bf16_bits.
  virtual void cast(const TensorView &src, TensorView &dst) = 0;
  virtual void fill(TensorView &t, float v) = 0;
  virtual void add(const TensorView &a, const TensorView &b, TensorView &out) = 0;
  virtual void add_inplace(TensorView &a, const TensorView &b) = 0;
  virtual void add_bias_rowwise(const TensorView &x, const TensorView &bias_1xC,
                                TensorView &out) = 0;
  virtual void add_bias_relu_rowwise(const TensorView &x,
                                     const TensorView &bias_1xC,
                                     TensorView &out) = 0;
  virtual void add_bias_relu_rowwise_inplace(TensorView &x,
                                             const TensorView &bias_1xC) = 0;
  virtual void mul_scalar(const TensorView &x, float s, TensorView &out) = 0;
  virtual float sum_squares_f32(const TensorView &x) = 0;
  virtual void relu(const TensorView &x, TensorView &out) = 0;
  virtual void relu_backward(const TensorView &preact, const TensorView &dout,
                             TensorView &dx) = 0;
  virtual void relu_backward_inplace(const TensorView &preact,
                                     TensorView &dout_dx) = 0;
  // GELU, tanh form (include/backend_plugin_api.h has the contracts); an empty pre skips
  // storing the pre-activation.
  virtual void add_bias_gelu_rowwise(const TensorView &x,
                                     const TensorView &bias_1xC,
                                     TensorView &pre, TensorView &out) = 0;
  virtual void gelu_backward(const TensorView &pre, const TensorView &dout,
                             TensorView &dx) = 0;
  virtual void row_sum(const TensorView &x, TensorView &out_1xC) = 0;
  virtual void gemm(const TensorView &a, const TensorView &b, TensorView &out) = 0;
  virtual void gemm_ranked_matrix_rhs(const TensorView &a, const TensorView &b,
                                      TensorView &out) = 0;
  virtual void gemm_ranked_matrix_rhs_t(const TensorView &a, const TensorView &b,
                                        TensorView &out) = 0;
  virtual void gemm_ranked_reduce_lhs_t(const TensorView &a, const TensorView &b,
                                        TensorView &out) = 0;
  // out (F32) += a^T b, the accumulating form of gemm_ranked_reduce_lhs_t.
  virtual void gemm_ranked_reduce_lhs_t_accumulate(const TensorView &a,
                                                   const TensorView &b,
                                                   TensorView &out) = 0;
  virtual void gemm_batched(const TensorView &a, const TensorView &b,
                            TensorView &out) = 0;
  virtual void gemm_batched_lhs_t(const TensorView &a, const TensorView &b,
                                  TensorView &out) = 0;
  virtual void gemm_batched_rhs_t(const TensorView &a, const TensorView &b,
                                  TensorView &out) = 0;
  virtual void transpose(const TensorView &x, TensorView &out) = 0;
  virtual void layernorm_forward(const TensorView &x,
                                 const TensorView &gamma_1xC,
                                 const TensorView &beta_1xC,
                                 TensorView &out) = 0;
  virtual void layernorm_backward(const TensorView &x,
                                  const TensorView &gamma_1xC,
                                  const TensorView &dout, TensorView &dx,
                                  TensorView &dgamma_1xC,
                                  TensorView &dbeta_1xC) = 0;
  virtual void embedding_lookup(const TensorView &table, const TensorView &ids,
                                TensorView &out) = 0;
  virtual void accumulate_embedding_grads(const TensorView &ids,
                                          const TensorView &d_cur,
                                          TensorView &d_tok) = 0;
  virtual void cross_entropy_mean(const TensorView &logits,
                                  const TensorView &targets,
                                  TensorView &out_loss) = 0;
  virtual void cross_entropy_mean_backward_inplace(TensorView &logits,
                                                   const TensorView &targets,
                                                   TensorView &out_loss) = 0;
  virtual float read_scalar_f32(const TensorView &x) = 0;
  virtual void backward_from_logits_targets(TensorView &logits,
                                            const TensorView &targets) = 0;
  virtual void softmax_rows(const TensorView &x, TensorView &out) = 0;
  virtual void softmax_backward_rows(const TensorView &softmax,
                                     const TensorView &dout,
                                     TensorView &dx) = 0;
  virtual void scaled_causal_softmax_rows(const TensorView &scores,
                                          float scale, TensorView &out) = 0;
  // Whether train may run on this backend: the in-process backends always;
  // a backend library when it sets LITNICE_BACKEND_CAP_TRAINING.
  virtual bool supports_training() const { return true; }
  virtual BackendComposition composition() const { return BackendComposition{}; }
  virtual bool supports_exec_context_iteration() const = 0;
  virtual void start_exec_context_iteration() = 0;
  virtual void finish_exec_context_iteration() = 0;
  virtual void start_exec_context_group() = 0;
  virtual void finish_exec_context_group() = 0;
  virtual void gemm_batched_exec_context(const TensorView &a,
                                         const TensorView &b,
                                         TensorView &out) = 0;
  virtual void gemm_batched_lhs_t_exec_context(const TensorView &a,
                                              const TensorView &b,
                                              TensorView &out) = 0;
  virtual void gemm_batched_rhs_t_exec_context(const TensorView &a,
                                              const TensorView &b,
                                              TensorView &out) = 0;
  virtual void scaled_causal_softmax_rows_exec_context(
      const TensorView &scores, float scale, TensorView &out) = 0;
  virtual void softmax_backward_causal_rows_exec_context(
      const TensorView &softmax, const TensorView &dout, TensorView &dx) = 0;
  virtual void softmax_backward_causal_rows(const TensorView &softmax,
                                            const TensorView &dout,
                                            TensorView &dx) = 0;
  virtual void apply_causal_mask_inplace(TensorView &scores,
                                         float neg_inf = -1e9f) = 0;
  // Row s of x [..., S, D] is at absolute position first_position + s.
  virtual void rotary_embedding_inplace(TensorView &x, int64_t n_heads,
                                        float base, bool inverse,
                                        int64_t first_position) = 0;
  // Optional fused ops (include/backend_plugin_api.h has their contracts): the
  // LITNICE_BACKEND_FUSED_* bits; by default none, and the ops throw.
  virtual uint32_t fused_ops() const { return 0; }
  virtual void causal_attention_forward(const TensorView &qkv, int64_t n_heads,
                                        float scale, TensorView &out,
                                        TensorView &stats);
  virtual void causal_attention_backward(const TensorView &qkv,
                                         const TensorView &out,
                                         const TensorView &dout,
                                         const TensorView &stats,
                                         int64_t n_heads, float scale,
                                         TensorView &dqkv);
  // LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32: the same ops, every tensor F32.
  virtual void causal_attention_f32_forward(const TensorView &qkv, int64_t n_heads,
                                    float scale, TensorView &out,
                                    TensorView &stats);
  virtual void causal_attention_f32_backward(const TensorView &qkv, const TensorView &out,
                                     const TensorView &dout,
                                     const TensorView &stats, int64_t n_heads,
                                     float scale, TensorView &dqkv);
  virtual void linear_forward(const TensorView &x, const TensorView &w,
                              const TensorView &bias, bool relu,
                              TensorView &out);
  virtual void linear_backward_params(const TensorView &x,
                                      const TensorView &dy, TensorView &dw,
                                      TensorView &dbias);
  virtual void linear_backward_params_accumulate(const TensorView &x,
                                                 const TensorView &dy,
                                                 TensorView &dw,
                                                 TensorView &dbias);
  virtual void linear_forward_gelu(const TensorView &x, const TensorView &w,
                                   const TensorView &bias, TensorView &out);
  virtual void linear_forward_gelu_aux(const TensorView &x,
                                       const TensorView &w,
                                       const TensorView &bias,
                                       TensorView &out, TensorView &aux);
  virtual void linear_backward_input_dgelu(const TensorView &dy,
                                           const TensorView &w,
                                           const TensorView &aux,
                                           TensorView &dx);
  virtual void adamw_step(TensorView &params, const TensorView &grads,
                          TensorView &m, TensorView &v, uint64_t step,
                          float learning_rate, float beta1, float beta2,
                          float weight_decay, bool apply_weight_decay) = 0;
  virtual bool is_file2device_read_supported() const = 0;
  virtual void read_file2device(const std::string &path, void *dst,
                                uint64_t size, uint64_t file_offset) = 0;
  // The generic test entry (LITNICE_BACKEND_CAP_TEST_ENTRY): test op `op`
  // (LITNICE_BACKEND_TEST_OP_*) on tensors and scalars. Only test algos call
  // it; no in-process backend has it.
  virtual bool supports_test_entry() const { return false; }
  virtual void test_entry(uint32_t op, const std::vector<const TensorView *> &tensors,
                          const std::vector<float> &scalars);
  virtual void timing_mark_begin(uint32_t op_id) {
    host_backend_timer_.mark_begin(op_id);
  }
  virtual void timing_mark_end() { host_backend_timer_.mark_end(); }
  virtual LitniceBackendTimingReport timing_report() {
    return host_backend_timer_.report();
  }
  virtual void timing_prepare(uint64_t max_marks) {
    (void)max_marks;
    host_backend_timer_.reset();
  }

private:
  HostBackendTimer host_backend_timer_;
};

class DefaultCpuBackend final : public DeviceBackend {
public:
  DefaultCpuBackend() = default;
  Device device() const override;
  void *alloc(uint64_t bytes, uint32_t alignment) override;
  void free(void *ptr) override;
  DeviceMemoryInfo memory_info() const override;
  uint32_t precision_variants() const override;
  void copy_host2device(void *dst, const void *src, uint64_t bytes) override;
  void copy_device2host(void *dst, const void *src, uint64_t bytes) override;
  void copy(const TensorView &src, TensorView &dst) override;
  void cast(const TensorView &src, TensorView &dst) override;
  void fill(TensorView &t, float v) override;
  void add(const TensorView &a, const TensorView &b, TensorView &out) override;
  void add_inplace(TensorView &a, const TensorView &b) override;
  void add_bias_rowwise(const TensorView &x, const TensorView &bias_1xC,
                        TensorView &out) override;
  void add_bias_relu_rowwise(const TensorView &x,
                             const TensorView &bias_1xC,
                             TensorView &out) override;
  void add_bias_relu_rowwise_inplace(TensorView &x,
                                     const TensorView &bias_1xC) override;
  void mul_scalar(const TensorView &x, float s, TensorView &out) override;
  float sum_squares_f32(const TensorView &x) override;
  void relu(const TensorView &x, TensorView &out) override;
  void relu_backward(const TensorView &preact, const TensorView &dout,
                     TensorView &dx) override;
  void relu_backward_inplace(const TensorView &preact,
                             TensorView &dout_dx) override;
  void add_bias_gelu_rowwise(const TensorView &x, const TensorView &bias_1xC,
                             TensorView &pre, TensorView &out) override;
  void gelu_backward(const TensorView &pre, const TensorView &dout,
                     TensorView &dx) override;
  void row_sum(const TensorView &x, TensorView &out_1xC) override;
  void gemm(const TensorView &a, const TensorView &b, TensorView &out) override;
  void gemm_ranked_matrix_rhs(const TensorView &a, const TensorView &b,
                              TensorView &out) override;
  void gemm_ranked_matrix_rhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) override;
  void gemm_ranked_reduce_lhs_t(const TensorView &a, const TensorView &b,
                                TensorView &out) override;
  void gemm_ranked_reduce_lhs_t_accumulate(const TensorView &a,
                                           const TensorView &b,
                                           TensorView &out) override;
  void gemm_batched(const TensorView &a, const TensorView &b,
                    TensorView &out) override;
  void gemm_batched_lhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) override;
  void gemm_batched_rhs_t(const TensorView &a, const TensorView &b,
                          TensorView &out) override;
  void transpose(const TensorView &x, TensorView &out) override;
  void layernorm_forward(const TensorView &x, const TensorView &gamma_1xC,
                         const TensorView &beta_1xC, TensorView &out) override;
  void layernorm_backward(const TensorView &x, const TensorView &gamma_1xC,
                          const TensorView &dout, TensorView &dx,
                          TensorView &dgamma_1xC,
                          TensorView &dbeta_1xC) override;
  void embedding_lookup(const TensorView &table, const TensorView &ids,
                        TensorView &out) override;
  void accumulate_embedding_grads(const TensorView &ids, const TensorView &d_cur,
                                  TensorView &d_tok) override;
  void cross_entropy_mean(const TensorView &logits, const TensorView &targets,
                          TensorView &out_loss) override;
  void cross_entropy_mean_backward_inplace(TensorView &logits,
                                           const TensorView &targets,
                                           TensorView &out_loss) override;
  float read_scalar_f32(const TensorView &x) override;
  void backward_from_logits_targets(TensorView &logits,
                                    const TensorView &targets) override;
  void softmax_rows(const TensorView &x, TensorView &out) override;
  void softmax_backward_rows(const TensorView &softmax, const TensorView &dout,
                             TensorView &dx) override;
  void scaled_causal_softmax_rows(const TensorView &scores, float scale,
                                  TensorView &out) override;
  bool supports_exec_context_iteration() const override;
  void start_exec_context_iteration() override;
  void finish_exec_context_iteration() override;
  void start_exec_context_group() override;
  void finish_exec_context_group() override;
  void gemm_batched_exec_context(const TensorView &a, const TensorView &b,
                                 TensorView &out) override;
  void gemm_batched_lhs_t_exec_context(const TensorView &a,
                                       const TensorView &b,
                                       TensorView &out) override;
  void gemm_batched_rhs_t_exec_context(const TensorView &a,
                                       const TensorView &b,
                                       TensorView &out) override;
  void scaled_causal_softmax_rows_exec_context(
      const TensorView &scores, float scale, TensorView &out) override;
  void softmax_backward_causal_rows_exec_context(
      const TensorView &softmax, const TensorView &dout,
      TensorView &dx) override;
  void softmax_backward_causal_rows(const TensorView &softmax,
                                    const TensorView &dout,
                                    TensorView &dx) override;
  void apply_causal_mask_inplace(TensorView &scores,
                                 float neg_inf = -1e9f) override;
  void rotary_embedding_inplace(TensorView &x, int64_t n_heads, float base,
                                bool inverse, int64_t first_position) override;
  void adamw_step(TensorView &params, const TensorView &grads, TensorView &m,
                  TensorView &v, uint64_t step, float learning_rate,
                  float beta1, float beta2, float weight_decay,
                  bool apply_weight_decay) override;
  bool is_file2device_read_supported() const override;
  void read_file2device(const std::string &path, void *dst, uint64_t size,
                        uint64_t file_offset) override;
};
