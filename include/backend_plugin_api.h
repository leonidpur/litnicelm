// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm
#pragma once

// The backend plugin ABI (docs/PLUGINS.md): a backend is the device. The
// program loads one backend library (backend.library), resolves
// litnice_backend_get_api() and runs every tensor op through the returned
// table. Plain C: a backend can be written in any language that can export a
// C function, and built against the installed plugin SDK alone.
//
// STATUS: EXPERIMENTAL. Version 1 is stable within itself (entries are only
// appended, see "Versioning"); a later version may change anything, and the
// program loads only the version it was built with.
//
// Versioning. abi_version must equal LITNICE_BACKEND_ABI_VERSION, and
// struct_size is sizeof(LitniceBackendApiV1) as the backend was compiled. New
// entries are appended at the end without a version change; the program reads
// an entry only when it lies inside struct_size, and treats one past it as
// NULL. struct_size must be at least LITNICE_BACKEND_API_V1_MIN_SIZE, the size
// of the first release of version 1, which never changes; every entry
// appended after it belongs to an optional group with its own bit. A removed
// entry or a changed signature or layout is a new version. ABI versions 2 to
// 27 are reserved (27 was the program's earlier C++ backend interface, whose
// tables carry their version at the same offset); the next version is 28.
//
// Errors. Every call except destroy and last_error returns 0 on success and
// nonzero on failure. After a failure, last_error(backend) returns a
// NUL-terminated message (valid until the next call on that instance), which
// the program reports with the entry's name. create reports its failure in
// err. Nothing may unwind (a C++ exception, a longjmp) out of a table
// function.
//
// Ownership. Device memory comes from alloc and is freed only with free on
// the same instance; the program never frees it otherwise. Host memory passed
// to a call belongs to the program and is only borrowed for that call; so are
// the TensorViewStruct pointers and what they point to. The backend owns its
// own streams, contexts and handles.
//
// Ordering and synchronization. Calls on one instance take effect in the
// order they are made: a backend may queue work, but each call sees the
// results of the calls before it. These calls return with their result on the
// host: copy_device2host, read_scalar_f32, sum_squares_f32, memory_info and
// timing_report. copy_host2device returns once src may be reused.
//
// Threads. The program calls one instance from one thread at a time.
// Instances must not share mutable state. litnice_backend_get_api may be
// called from any thread and returns the same static table every time.
//
// Capabilities. precision_variants, fused_ops and capabilities report what
// the instance implements; their values are fixed for its lifetime and must
// be true: a set bit promises every entry of its group, for every precision
// variant the backend reports. An entry may be NULL only when its group's bit
// is clear (or, for an entry marked "training", when
// LITNICE_BACKEND_CAP_TRAINING is clear). The program checks the table once
// after create and refuses a backend that breaks this, naming the entry. It
// never substitutes its own implementation for an op the backend advertises;
// where a fused bit is clear it composes the result from the core entries.
//
// Entries without a group are the mandatory core: what inference (infer,
// infer_batch, inspect) needs. Training needs LITNICE_BACKEND_CAP_TRAINING
// and the entries marked "training"; without it the program refuses `train`.
//
// Selection. Every bit below says how the program comes to use it.
// "Selected explicitly by <option>": the feature runs only when that config
// option or command asks for it; the program then checks the bit at setup and
// refuses with the bit's name when no loaded library provides it. A set bit
// alone never changes what the program runs. "Base only": the bit and its
// entries can come only from backend.library, never from an overlay.
//
// Overlays. backend.overlays lists libraries that add groups to the backend
// (litnice_backend_overlay_get_api, LitniceBackendOverlayV1 below). Overlays
// only add: an overlay may set only bits the base backend does not set, only
// bits selected explicitly, and only the entries of the groups it enables;
// every group it enables must be complete from that overlay. It never
// replaces an entry of the base. Allocation, copies, timing and native
// handles stay the base's. The program refuses anything else at load, naming
// the entry and the library.
//
// Tensors. Every tensor argument is a TensorViewStruct (dims and byte strides,
// a LITNICE_DTYPE_* dtype and a LITNICE_DEVICE_* device). Shapes are given as
// [..., R, C]: leading dims are a batch prefix. "Rounded once" means the
// result is computed in FP32 and converted to the output's dtype a single
// time. A backend checks what it supports (dtype, device, layout) and fails
// the call with a message otherwise.

#include <stddef.h>
#include <stdint.h>

#include "litnice_types.h"
#include "litnicelm_utils/tensor_view_struct.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LITNICE_BACKEND_ABI_VERSION 1u
// The smallest struct_size the program accepts: sizeof(LitniceBackendApiV1)
// at the first release of version 1. Frozen.
#define LITNICE_BACKEND_API_V1_MIN_SIZE 600u

// precision_variants bits: the kernel variants the backend implements. Base
// only.
// F32: every tensor FP32. Selected explicitly by `precision: fp32`.
#define LITNICE_BACKEND_PRECISION_F32 (1u << 0)
// BF16ACT: activations and activation gradients BF16; parameters, their
// gradients and optimizer state FP32. Selected explicitly by
// `precision: bf16_mixed`.
#define LITNICE_BACKEND_PRECISION_BF16ACT (1u << 1)

// fused_ops bits: optional fused ops.
// Causal attention over heads side by side, BF16 activations only:
// causal_attention_forward, causal_attention_backward (training). Selected
// explicitly by `model_algo.attention: cudnn_flash` (preset max_fused); an
// overlay may add it.
#define LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT (1u << 0)
// Linear layers with the bias (and ReLU) and the bias gradient fused into the
// GEMMs, both precision variants: linear_forward, linear_backward_params and
// linear_backward_params_accumulate (training). Selected explicitly by
// `model_algo.projections: fused_linear` and `model_algo.ffn_linear:
// fused_linear` (presets portable_fused, max_fused); an overlay may add it.
#define LITNICE_BACKEND_FUSED_LINEAR (1u << 1)
// Linear layers with the bias and GELU (tanh form) fused into the forward
// GEMM, and the GELU derivative into the input-gradient GEMM, both precision
// variants: linear_forward_gelu; linear_forward_gelu_aux and
// linear_backward_input_dgelu (training). Selected explicitly by
// `model_algo.ffn_linear: fused_linear` with `model.activation: gelu_tanh`
// (presets portable_fused, max_fused); an overlay may add it.
#define LITNICE_BACKEND_FUSED_LINEAR_GELU (1u << 2)
// Causal attention over heads side by side, every tensor FP32:
// causal_attention_f32_forward, causal_attention_f32_backward (training).
// Selected explicitly by `model_algo.attention: flash_f32` (precision fp32);
// an overlay may add it. (Appended after LITNICE_BACKEND_API_V1_MIN_SIZE.)
#define LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32 (1u << 3)

// capabilities bits.
// Training: the entries marked "training" (backward ops, the optimizer, the
// loss). Without it the program runs inference only and refuses `train`.
// Selected explicitly by the `train` command.
#define LITNICE_BACKEND_CAP_TRAINING (1u << 0)
// Execution contexts: the *_exec_context entries, which let independent
// per-head work run concurrently. Selected explicitly by
// `model_algo.attention: fused_inplace_multistream`.
#define LITNICE_BACKEND_CAP_EXEC_CONTEXT (1u << 1)
// read_file2device: reading a file region straight into device memory. The
// program's commands do not call it at present; it is optional. Selected
// explicitly (no option selects it yet).
#define LITNICE_BACKEND_CAP_FILE_TO_DEVICE (1u << 2)
// native_handle: the backend's native device handles, for overlays that
// launch work on the same device and stream. The program itself never calls
// it. Base only. (Appended after LITNICE_BACKEND_API_V1_MIN_SIZE.)
#define LITNICE_BACKEND_CAP_NATIVE_HANDLE (1u << 3)
// test_entry: one generic entry for the program's tests (below). Selected
// explicitly by test algos only (`model_algo.residual: test_fused`, in builds
// with LITNICELM_TEST_ALGOS). (Appended after LITNICE_BACKEND_API_V1_MIN_SIZE.)
#define LITNICE_BACKEND_CAP_TEST_ENTRY (1u << 4)

// native_handle kinds. out points to out_size bytes that receive the handle.
// CUDA_STREAM: the cudaStream_t the next op runs on (0 is the legacy default
// stream); queried per call, since it changes inside exec-context groups.
#define LITNICE_NATIVE_HANDLE_CUDA_STREAM 1u
// CUDA_DEVICE: the device ordinal, an int.
#define LITNICE_NATIVE_HANDLE_CUDA_DEVICE 2u

// test_entry ops. SCALED_ADD: tensors {x, y, out} of one shape, F32 or BF16
// (all one dtype), scalars {alpha}: out = x + alpha * y, rounded once.
#define LITNICE_BACKEND_TEST_OP_SCALED_ADD 1u

typedef struct LitniceBackendMemoryInfo {
  uint32_t available;   // 1 when free_bytes and total_bytes are meaningful
  uint32_t reserved;    // zero
  uint64_t free_bytes;
  uint64_t total_bytes;
} LitniceBackendMemoryInfo;

#define LITNICE_BACKEND_TIMING_MAX_OPS 64u

// Per-op wall time between timing_mark_begin and timing_mark_end.
typedef struct LitniceBackendTimingTotal {
  uint32_t op_id;   // the value given to timing_mark_begin
  uint32_t reserved;
  uint64_t count;
  uint64_t total_nanoseconds;
} LitniceBackendTimingTotal;

typedef struct LitniceBackendTimingReport {
  LitniceBackendTimingTotal totals[LITNICE_BACKEND_TIMING_MAX_OPS];
  uint32_t total_count;  // valid entries in totals
  uint32_t reserved;
  uint64_t marked_span_nanoseconds;  // first begin to last end
  uint64_t dropped_marks;            // unmatched or out-of-range marks
} LitniceBackendTimingReport;

typedef struct TensorViewStruct LitniceTensor;

typedef struct LitniceBackendApiV1 {
  uint32_t abi_version;  // LITNICE_BACKEND_ABI_VERSION
  uint32_t struct_size;  // sizeof(LitniceBackendApiV1)

  // ---- Instance ----------------------------------------------------------
  // A new instance on device (LITNICE_DEVICE_*), or NULL with a message in
  // err (at most err_len bytes, NUL-terminated). The program tries the GPU,
  // then the CPU, and uses the first instance it gets.
  void *(*create)(uint32_t device, char *err, uint32_t err_len);
  void (*destroy)(void *backend);
  // The message of the instance's last failed call (never NULL).
  const char *(*last_error)(void *backend);
  int (*device)(void *backend, uint32_t *out_device);
  int (*precision_variants)(void *backend, uint32_t *out_bits);
  int (*fused_ops)(void *backend, uint32_t *out_bits);
  int (*capabilities)(void *backend, uint32_t *out_bits);
  // available = 0 when the device has no meaningful free/total figures.
  int (*memory_info)(void *backend, LitniceBackendMemoryInfo *out);

  // ---- Memory and copies -------------------------------------------------
  // alignment is a power of two; bytes may be 0.
  int (*alloc)(void *backend, uint64_t bytes, uint32_t alignment,
               void **out_ptr);
  int (*free)(void *backend, void *ptr);
  int (*copy_host2device)(void *backend, void *dst, const void *src,
                          uint64_t bytes);
  int (*copy_device2host)(void *backend, void *dst, const void *src,
                          uint64_t bytes);
  // Same dtype and shape; either side may be strided.
  int (*copy)(void *backend, const LitniceTensor *src, const LitniceTensor *dst);
  // F32 -> BF16 (round to nearest even, NaN and Inf kept) or BF16 -> F32.
  int (*cast)(void *backend, const LitniceTensor *src, const LitniceTensor *dst);
  int (*fill)(void *backend, const LitniceTensor *t, float v);

  // ---- Core ops (inference) ----------------------------------------------
  int (*add)(void *backend, const LitniceTensor *a, const LitniceTensor *b,
             const LitniceTensor *out);
  // x [..., C] + bias [1, C] F32 -> out.
  int (*add_bias_rowwise)(void *backend, const LitniceTensor *x,
                          const LitniceTensor *bias_1xC,
                          const LitniceTensor *out);
  // x = relu(x + bias).
  int (*add_bias_relu_rowwise_inplace)(void *backend, const LitniceTensor *x,
                                       const LitniceTensor *bias_1xC);
  // GELU, tanh form: gelu(v) = 0.5 v (1 + tanh(sqrt(2/pi) (v + 0.044715 v^3))),
  // computed in FP32 for either precision variant.
  // x [..., C] + bias [1, C] F32 -> out = gelu(x + bias), rounded once to
  // out's dtype; pre = x + bias, rounded once to pre's dtype (the
  // pre-activation for gelu_backward), or not stored when pre->ptr is NULL.
  // x may be the same tensor as pre or out.
  int (*add_bias_gelu_rowwise)(void *backend, const LitniceTensor *x,
                               const LitniceTensor *bias_1xC,
                               const LitniceTensor *pre,
                               const LitniceTensor *out);
  int (*mul_scalar)(void *backend, const LitniceTensor *x, float s,
                    const LitniceTensor *out);
  // a [..., M, K] x b [K, N] -> out [..., M, N].
  int (*gemm_ranked_matrix_rhs)(void *backend, const LitniceTensor *a,
                                const LitniceTensor *b,
                                const LitniceTensor *out);
  // Per batch prefix: a [..., M, K] x b [..., K, N] -> out [..., M, N].
  int (*gemm_batched)(void *backend, const LitniceTensor *a,
                      const LitniceTensor *b, const LitniceTensor *out);
  // Per batch prefix: a [..., M, K] x b^T, b [..., N, K] -> out [..., M, N].
  int (*gemm_batched_rhs_t)(void *backend, const LitniceTensor *a,
                            const LitniceTensor *b, const LitniceTensor *out);
  // Rows of x [..., C] normalized (eps 1e-5), * gamma + beta (both [1, C] F32).
  int (*layernorm_forward)(void *backend, const LitniceTensor *x,
                           const LitniceTensor *gamma_1xC,
                           const LitniceTensor *beta_1xC,
                           const LitniceTensor *out);
  // out[..., :] = table[ids[...], :]; ids I32.
  int (*embedding_lookup)(void *backend, const LitniceTensor *table,
                          const LitniceTensor *ids, const LitniceTensor *out);
  int (*softmax_rows)(void *backend, const LitniceTensor *x,
                      const LitniceTensor *out);
  // out = softmax(scale * scores) per row, with row r of each [S, S] matrix
  // masked after column r.
  int (*scaled_causal_softmax_rows)(void *backend, const LitniceTensor *scores,
                                    float scale, const LitniceTensor *out);
  // Entries of each [S, S] matrix above the diagonal set to neg_inf.
  int (*apply_causal_mask_inplace)(void *backend, const LitniceTensor *scores,
                                   float neg_inf);
  // Rotates channel pairs (i, i + head_dim/2) of every head of x [..., S, D]
  // by angle pos * base^(-2i/head_dim), where row s has the absolute position
  // pos = first_position + s; inverse != 0 rotates by the negative angle (the
  // transpose, used for gradients).
  int (*rotary_embedding_inplace)(void *backend, const LitniceTensor *x,
                                  int64_t n_heads, float base, uint32_t inverse,
                                  int64_t first_position);

  // ---- Training (LITNICE_BACKEND_CAP_TRAINING) ---------------------------
  int (*add_inplace)(void *backend, const LitniceTensor *a,
                     const LitniceTensor *b);
  // The sum of squares of an F32 tensor, on the host.
  int (*sum_squares_f32)(void *backend, const LitniceTensor *x, float *out);
  // The value of a one-element F32 tensor, on the host.
  int (*read_scalar_f32)(void *backend, const LitniceTensor *x, float *out);
  int (*relu)(void *backend, const LitniceTensor *x, const LitniceTensor *out);
  int (*relu_backward)(void *backend, const LitniceTensor *preact,
                       const LitniceTensor *dout, const LitniceTensor *dx);
  int (*relu_backward_inplace)(void *backend, const LitniceTensor *preact,
                               const LitniceTensor *dout_dx);
  // dx = dout * gelu'(pre), rounded once to dx's dtype; dx may be the same
  // tensor as dout.
  int (*gelu_backward)(void *backend, const LitniceTensor *pre,
                       const LitniceTensor *dout, const LitniceTensor *dx);
  // Column sums of x [..., C] -> out [1, C] F32.
  int (*row_sum)(void *backend, const LitniceTensor *x,
                 const LitniceTensor *out_1xC);
  // a [..., M, K] x b^T, b [N, K] -> out [..., M, N].
  int (*gemm_ranked_matrix_rhs_t)(void *backend, const LitniceTensor *a,
                                  const LitniceTensor *b,
                                  const LitniceTensor *out);
  // a^T b over all batch-prefix rows: a [..., M, K], b [..., M, N] -> out
  // [K, N] F32, overwritten.
  int (*gemm_ranked_reduce_lhs_t)(void *backend, const LitniceTensor *a,
                                  const LitniceTensor *b,
                                  const LitniceTensor *out);
  // As gemm_ranked_reduce_lhs_t, but out (F32) += a^T b instead of being
  // overwritten: weight gradients summed over a step's batches.
  int (*gemm_ranked_reduce_lhs_t_accumulate)(void *backend,
                                             const LitniceTensor *a,
                                             const LitniceTensor *b,
                                             const LitniceTensor *out);
  // Per batch prefix: a^T b, a [..., K, M], b [..., K, N] -> out [..., M, N].
  int (*gemm_batched_lhs_t)(void *backend, const LitniceTensor *a,
                            const LitniceTensor *b, const LitniceTensor *out);
  // dx, dgamma and dbeta (both F32, overwritten) of layernorm_forward.
  int (*layernorm_backward)(void *backend, const LitniceTensor *x,
                            const LitniceTensor *gamma_1xC,
                            const LitniceTensor *dout, const LitniceTensor *dx,
                            const LitniceTensor *dgamma_1xC,
                            const LitniceTensor *dbeta_1xC);
  // d_tok[ids[...], :] += d_cur[..., :] (F32).
  int (*accumulate_embedding_grads)(void *backend, const LitniceTensor *ids,
                                    const LitniceTensor *d_cur,
                                    const LitniceTensor *d_tok);
  // Mean cross-entropy of logits [..., V] against I32 targets -> out_loss
  // [1, 1] F32.
  int (*cross_entropy_mean)(void *backend, const LitniceTensor *logits,
                            const LitniceTensor *targets,
                            const LitniceTensor *out_loss);
  // As cross_entropy_mean, and logits replaced by the loss's gradient.
  int (*cross_entropy_mean_backward_inplace)(void *backend,
                                             const LitniceTensor *logits,
                                             const LitniceTensor *targets,
                                             const LitniceTensor *out_loss);
  // logits replaced by the mean cross-entropy's gradient.
  int (*backward_from_logits_targets)(void *backend,
                                      const LitniceTensor *logits,
                                      const LitniceTensor *targets);
  int (*softmax_backward_rows)(void *backend, const LitniceTensor *softmax,
                               const LitniceTensor *dout,
                               const LitniceTensor *dx);
  // softmax_backward_rows for the causal softmax (masked entries give 0).
  int (*softmax_backward_causal_rows)(void *backend,
                                      const LitniceTensor *softmax,
                                      const LitniceTensor *dout,
                                      const LitniceTensor *dx);
  // One AdamW update of params (F32) from grads (F32) and the moments m, v
  // (F32); weight decay only when apply_weight_decay != 0.
  int (*adamw_step)(void *backend, const LitniceTensor *params,
                    const LitniceTensor *grads, const LitniceTensor *m,
                    const LitniceTensor *v, uint64_t step, float learning_rate,
                    float beta1, float beta2, float weight_decay,
                    uint32_t apply_weight_decay);
  // Not used by the program's commands; kept for backend tests: out = a x b
  // (2-D), out = x^T (2-D), out = relu(x + bias).
  int (*gemm)(void *backend, const LitniceTensor *a, const LitniceTensor *b,
              const LitniceTensor *out);
  int (*transpose)(void *backend, const LitniceTensor *x,
                   const LitniceTensor *out);
  int (*add_bias_relu_rowwise)(void *backend, const LitniceTensor *x,
                               const LitniceTensor *bias_1xC,
                               const LitniceTensor *out);

  // ---- Execution contexts (LITNICE_BACKEND_CAP_EXEC_CONTEXT) -------------
  // An iteration spans one layer's per-head work; within it, each group's
  // ops may run concurrently with other groups; finish_* waits for them.
  int (*start_exec_context_iteration)(void *backend);
  int (*finish_exec_context_iteration)(void *backend);
  int (*start_exec_context_group)(void *backend);
  int (*finish_exec_context_group)(void *backend);
  int (*gemm_batched_exec_context)(void *backend, const LitniceTensor *a,
                                   const LitniceTensor *b,
                                   const LitniceTensor *out);
  int (*gemm_batched_rhs_t_exec_context)(void *backend, const LitniceTensor *a,
                                         const LitniceTensor *b,
                                         const LitniceTensor *out);
  int (*scaled_causal_softmax_rows_exec_context)(void *backend,
                                                 const LitniceTensor *scores,
                                                 float scale,
                                                 const LitniceTensor *out);
  // training
  int (*gemm_batched_lhs_t_exec_context)(void *backend, const LitniceTensor *a,
                                         const LitniceTensor *b,
                                         const LitniceTensor *out);
  // training
  int (*softmax_backward_causal_rows_exec_context)(
      void *backend, const LitniceTensor *softmax, const LitniceTensor *dout,
      const LitniceTensor *dx);

  // ---- Fused causal attention (LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT)
  // qkv [B, S, 3D] (Q | K | V, heads side by side; rows may be strided) ->
  // out [B, S, D] = softmax(scale * Q K^T + causal mask) V per head. stats
  // [B, H, S] F32 receives each row's softmax log-sum-exp for backward; a
  // NULL stats->ptr skips it (inference).
  int (*causal_attention_forward)(void *backend, const LitniceTensor *qkv,
                                  int64_t n_heads, float scale,
                                  const LitniceTensor *out,
                                  const LitniceTensor *stats);
  // training. dout [B, S, D] -> dqkv [B, S, 3D], given the forward's qkv, out
  // and stats.
  int (*causal_attention_backward)(void *backend, const LitniceTensor *qkv,
                                   const LitniceTensor *out,
                                   const LitniceTensor *dout,
                                   const LitniceTensor *stats, int64_t n_heads,
                                   float scale, const LitniceTensor *dqkv);

  // ---- Fused linear (LITNICE_BACKEND_FUSED_LINEAR) -----------------------
  // x [..., in] (contiguous rows), w [in, out] (the compute weight), bias
  // [1, out] F32 -> out [..., out] = x w + bias, then ReLU when relu != 0;
  // the bias is added before the single rounding of out.
  int (*linear_forward)(void *backend, const LitniceTensor *x,
                        const LitniceTensor *w, const LitniceTensor *bias,
                        uint32_t relu, const LitniceTensor *out);
  // training. dw [in, out] = x^T dy and dbias [1, out] = column sums of dy
  // over all rows, both F32 and overwritten.
  int (*linear_backward_params)(void *backend, const LitniceTensor *x,
                                const LitniceTensor *dy, const LitniceTensor *dw,
                                const LitniceTensor *dbias);
  // training. As linear_backward_params, but dw += x^T dy; dbias is still
  // overwritten.
  int (*linear_backward_params_accumulate)(void *backend,
                                           const LitniceTensor *x,
                                           const LitniceTensor *dy,
                                           const LitniceTensor *dw,
                                           const LitniceTensor *dbias);

  // ---- Fused linear + GELU (LITNICE_BACKEND_FUSED_LINEAR_GELU) -----------
  // As linear_forward, with GELU (see add_bias_gelu_rowwise) in place of the
  // optional ReLU.
  int (*linear_forward_gelu)(void *backend, const LitniceTensor *x,
                             const LitniceTensor *w, const LitniceTensor *bias,
                             const LitniceTensor *out);
  // training. As linear_forward_gelu, and aux [..., out] = x w + bias,
  // rounded once to aux's dtype (the pre-activation for
  // linear_backward_input_dgelu).
  int (*linear_forward_gelu_aux)(void *backend, const LitniceTensor *x,
                                 const LitniceTensor *w,
                                 const LitniceTensor *bias,
                                 const LitniceTensor *out,
                                 const LitniceTensor *aux);
  // training. dy [..., out], w [in, out], aux [..., in] (the pre-activation
  // that linear_forward_gelu_aux stored for this layer's input) -> dx
  // [..., in] = (dy w^T) * gelu'(aux), the product in FP32 and dx rounded
  // once.
  int (*linear_backward_input_dgelu)(void *backend, const LitniceTensor *dy,
                                     const LitniceTensor *w,
                                     const LitniceTensor *aux,
                                     const LitniceTensor *dx);

  // ---- File to device (LITNICE_BACKEND_CAP_FILE_TO_DEVICE) ---------------
  // size bytes of the file at path, from file_offset, into device memory dst.
  int (*read_file2device)(void *backend, const char *path, void *dst,
                          uint64_t size, uint64_t file_offset);

  // ---- Timing ------------------------------------------------------------
  // Op timing for profiling (logging.profile_backend_ops). timing_prepare
  // resets the totals and reserves room for max_marks marks; each
  // mark_begin/mark_end pair adds the time between them to op_id's total.
  // A backend without timing may implement these as no-ops and report
  // nothing.
  int (*timing_prepare)(void *backend, uint64_t max_marks);
  int (*timing_mark_begin)(void *backend, uint32_t op_id);
  int (*timing_mark_end)(void *backend);
  int (*timing_report)(void *backend, LitniceBackendTimingReport *out);

  // ---- Appended after LITNICE_BACKEND_API_V1_MIN_SIZE --------------------
  // Each is read only when struct_size covers it, and belongs to its bit.

  // ---- Native handles (LITNICE_BACKEND_CAP_NATIVE_HANDLE) ----------------
  // The handle of kind (LITNICE_NATIVE_HANDLE_*) into out (out_size bytes).
  // Nonzero for a kind the backend does not have or a wrong out_size.
  int (*native_handle)(void *backend, uint32_t kind, void *out,
                       uint32_t out_size);

  // ---- Test entry (LITNICE_BACKEND_CAP_TEST_ENTRY) -----------------------
  // Runs test op `op` (LITNICE_BACKEND_TEST_OP_*) on n_tensors tensors and
  // n_scalars scalars, as that op defines them; nonzero for an op the backend
  // does not have. For the program's tests of new ops and overlays: one slot,
  // so tests need no new entries.
  int (*test_entry)(void *backend, uint32_t op,
                    const LitniceTensor *const *tensors, uint32_t n_tensors,
                    const float *scalars, uint32_t n_scalars);

  // ---- Fused causal attention, FP32 (LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32)
  // The contracts of causal_attention_forward / _backward, with every tensor
  // F32: qkv [B, S, 3D] (Q | K | V, heads side by side; rows may be strided)
  // -> out [B, S, D] = softmax(scale * Q K^T + causal mask) V per head (head
  // h is columns [h*D/n_heads, (h+1)*D/n_heads) of each part). stats
  // [B, H, S] receives each row's log-sum-exp, stats[b, h, i] =
  // ln(sum over j <= i of exp(scale * q_i . k_j)), for backward; a NULL
  // stats->ptr skips it (inference).
  int (*causal_attention_f32_forward)(void *backend, const LitniceTensor *qkv,
                                      int64_t n_heads, float scale,
                                      const LitniceTensor *out,
                                      const LitniceTensor *stats);
  // training. dout [B, S, D] -> dqkv [B, S, 3D] (every element written),
  // given the forward's qkv, out and stats.
  int (*causal_attention_f32_backward)(void *backend, const LitniceTensor *qkv,
                                       const LitniceTensor *out,
                                       const LitniceTensor *dout,
                                       const LitniceTensor *stats,
                                       int64_t n_heads, float scale,
                                       const LitniceTensor *dqkv);
} LitniceBackendApiV1;

// The one symbol a backend library exports.
typedef const LitniceBackendApiV1 *(*LitniceBackendGetApiFn)(void);
const LitniceBackendApiV1 *litnice_backend_get_api(void);

// ---- Overlays ------------------------------------------------------------
// The base backend as an overlay sees it: the base's own table (every entry
// the base declares, later ones NULL; never an overlay's entry) and its
// instance. An overlay may call
// any entry of it on that instance (alloc and free for scratch memory,
// native_handle for the stream), from its own entries and from create and
// destroy. Valid from the overlay's create until its destroy returns.
typedef struct LitniceBackendBase {
  uint32_t struct_size;  // sizeof(LitniceBackendBase)
  uint32_t device;       // the base instance's LITNICE_DEVICE_*
  const LitniceBackendApiV1 *api;
  void *instance;
} LitniceBackendBase;

// What an overlay library exports (litnice_backend_overlay_get_api).
// create makes an overlay instance for the base's device, or returns NULL
// with a message in err. ops holds the entries the overlay adds (the rules:
// "Overlays" above). In ops, last_error is required (the message of the
// overlay's failing entry); capabilities and fused_ops give the bits the
// overlay adds (NULL: none); device, if set, must report the base's device;
// precision_variants, create and destroy must be NULL; abi_version and
// struct_size of ops are ignored (ops_struct_size governs). The program
// creates overlays after the base, in list order, and destroys them in
// reverse order before the base.
typedef struct LitniceBackendOverlayV1 {
  uint32_t abi_version;  // LITNICE_BACKEND_ABI_VERSION
  uint32_t struct_size;  // sizeof(LitniceBackendOverlayV1)
  void *(*create)(uint32_t device, const LitniceBackendBase *base, char *err,
                  uint32_t err_len);
  void (*destroy)(void *overlay);
  const LitniceBackendApiV1 *ops;
  uint32_t ops_struct_size;  // sizeof(LitniceBackendApiV1) as compiled
  uint32_t reserved;         // zero
} LitniceBackendOverlayV1;

// The smallest LitniceBackendOverlayV1 struct_size the program accepts:
// its size at the first release. Frozen.
#define LITNICE_BACKEND_OVERLAY_V1_MIN_SIZE 40u

typedef const LitniceBackendOverlayV1 *(*LitniceBackendOverlayGetApiFn)(void);
const LitniceBackendOverlayV1 *litnice_backend_overlay_get_api(void);

#ifdef __cplusplus
}
#endif
