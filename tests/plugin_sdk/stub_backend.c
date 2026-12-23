/* Copyright 2026 Leonid Purgalin
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * https://github.com/leonidpur/litnicelm */

/* A minimal out-of-tree backend (tests/plugin_sdk_test.sh): plain C11, built
 * from the installed plugin SDK alone (Litnicelm::plugin_c_api). Host memory,
 * F32 only, naive loops: the mandatory core of include/backend_plugin_api.h
 * and nothing else (no training, no fused ops, no execution contexts), so the
 * program may run inference with it and must refuse train and bf16_mixed.
 *
 * STUB_VARIANT builds the broken tables the program must refuse at load:
 *   1 abi_version 999          2 struct_size too small
 *   3 a NULL core entry         4 a fused bit with its entry NULL
 *   5 an op that fails (its last_error must reach the program's message)
 *   6 LITNICE_BACKEND_CAP_TRAINING set with the training entries NULL
 * and two around LITNICE_BACKEND_API_V1_MIN_SIZE:
 *   7 struct_size exactly the minimum (600): loads; later entries are NULL
 *   8 the same, with LITNICE_BACKEND_CAP_NATIVE_HANDLE set: refused, since
 *     native_handle lies past its struct_size */

#include "backend_plugin_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef STUB_VARIANT
#define STUB_VARIANT 0
#endif

/* The layout the program was built with (tests/backend_abi_layout_test.cpp
 * pins the same numbers). */
_Static_assert(offsetof(LitniceBackendApiV1, struct_size) == 4, "layout");
_Static_assert(offsetof(LitniceBackendApiV1, create) == 8, "layout");
_Static_assert(sizeof(LitniceBackendApiV1) >= LITNICE_BACKEND_API_V1_MIN_SIZE, "layout");
_Static_assert(offsetof(LitniceBackendApiV1, timing_report) == 592, "layout");

typedef struct Stub {
  char error[256];
} Stub;

static int fail(void *b, const char *message) {
  snprintf(((Stub *)b)->error, sizeof(((Stub *)b)->error), "stub backend: %s", message);
  return 1;
}

/* ---- Tensor addressing ---------------------------------------------------
 * Offset of element `linear` over the first rank - suffix dims (row-major),
 * plus element (r, c) of the last two dims, or c of the last one. */
static int64_t prefix_offset(const LitniceTensor *t, uint64_t linear, uint32_t suffix) {
  int64_t off = 0;
  for (uint32_t axis = t->ndim - suffix; axis-- > 0;) {
    const uint64_t d = (uint64_t)t->dims[axis];
    off += (int64_t)(linear % d) * t->strides_bytes[axis];
    linear /= d;
  }
  return off;
}
static uint64_t prefix_count(const LitniceTensor *t, uint32_t suffix) {
  uint64_t n = 1;
  for (uint32_t axis = 0; axis + suffix < t->ndim; ++axis) n *= (uint64_t)t->dims[axis];
  return n;
}
static uint64_t numel(const LitniceTensor *t) { return prefix_count(t, 0); }
static int64_t last(const LitniceTensor *t) { return t->ndim ? t->dims[t->ndim - 1] : 1; }

static float *at1(const LitniceTensor *t, uint64_t row, int64_t c) {
  return (float *)((char *)t->ptr + prefix_offset(t, row, 1) +
                   c * t->strides_bytes[t->ndim - 1]);
}
static float *at2(const LitniceTensor *t, uint64_t prefix, int64_t r, int64_t c) {
  return (float *)((char *)t->ptr + prefix_offset(t, prefix, 2) +
                   r * t->strides_bytes[t->ndim - 2] + c * t->strides_bytes[t->ndim - 1]);
}
/* Element `linear` over all dims. */
static float *at(const LitniceTensor *t, uint64_t linear) {
  return (float *)((char *)t->ptr + prefix_offset(t, linear, 0));
}

static int f32(void *b, const LitniceTensor *t, const char *op) {
  if (t->dtype_id != LITNICE_DTYPE_F32 || t->device_id != LITNICE_DEVICE_CPU) {
    char m[128];
    snprintf(m, sizeof m, "%s: F32 host tensors only", op);
    return fail(b, m);
  }
  return 0;
}
#define F32(t, op) do { if (f32(b, (t), (op))) return 1; } while (0)

/* ---- Instance ------------------------------------------------------------ */
static void *stub_create(uint32_t device, char *err, uint32_t err_len) {
  if (device != LITNICE_DEVICE_CPU) {
    snprintf(err, err_len, "stub backend: cpu only");
    return NULL;
  }
  Stub *s = (Stub *)calloc(1, sizeof(Stub));
  if (s == NULL) snprintf(err, err_len, "stub backend: out of memory");
  return s;
}
static void stub_destroy(void *b) { free(b); }
static const char *stub_last_error(void *b) { return ((Stub *)b)->error; }
static int stub_device(void *b, uint32_t *o) { (void)b; *o = LITNICE_DEVICE_CPU; return 0; }
static int stub_precision_variants(void *b, uint32_t *o) {
  (void)b; *o = LITNICE_BACKEND_PRECISION_F32; return 0;
}
static int stub_fused_ops(void *b, uint32_t *o) {
  (void)b;
  *o = STUB_VARIANT == 4 ? LITNICE_BACKEND_FUSED_LINEAR : 0u;
  return 0;
}
static int stub_capabilities(void *b, uint32_t *o) {
  (void)b;
  *o = STUB_VARIANT == 6   ? LITNICE_BACKEND_CAP_TRAINING
       : STUB_VARIANT == 8 ? LITNICE_BACKEND_CAP_NATIVE_HANDLE
                           : 0u;
  return 0;
}
static int stub_memory_info(void *b, LitniceBackendMemoryInfo *o) {
  (void)b; memset(o, 0, sizeof *o); return 0;
}

/* ---- Memory and copies --------------------------------------------------- */
static int stub_alloc(void *b, uint64_t bytes, uint32_t alignment, void **o) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) return fail(b, "alloc: bad alignment");
  *o = NULL;
  if (bytes == 0) return 0;
  const uint64_t rounded = (bytes + alignment - 1) / alignment * alignment;
  *o = aligned_alloc(alignment < sizeof(void *) ? sizeof(void *) : alignment, (size_t)rounded);
  return *o == NULL ? fail(b, "alloc: out of memory") : 0;
}
static int stub_free(void *b, void *p) { (void)b; free(p); return 0; }
static int stub_memcpy(void *b, void *dst, const void *src, uint64_t n) {
  (void)b; if (n) memcpy(dst, src, (size_t)n); return 0;
}
static int stub_copy(void *b, const LitniceTensor *src, const LitniceTensor *dst) {
  if (src->dtype_id != dst->dtype_id || numel(src) != numel(dst)) return fail(b, "copy: shape or dtype");
  const size_t elem = src->dtype_id == LITNICE_DTYPE_BF16 ? 2 : 4;
  for (uint64_t i = 0, n = numel(src); i < n; ++i)
    memcpy((char *)dst->ptr + prefix_offset(dst, i, 0), (const char *)src->ptr + prefix_offset(src, i, 0), elem);
  return 0;
}
static int stub_cast(void *b, const LitniceTensor *src, const LitniceTensor *dst) {
  (void)src; (void)dst; return fail(b, "cast: F32 only, no BF16");
}
static int stub_fill(void *b, const LitniceTensor *t, float v) {
  F32(t, "fill");
  for (uint64_t i = 0, n = numel(t); i < n; ++i) *at(t, i) = v;
  return 0;
}

/* ---- Core ops ------------------------------------------------------------ */
/* out = a + b, b broadcast over a's leading dims when smaller ([B,S,D] + [S,D]). */
static int stub_add(void *b, const LitniceTensor *x, const LitniceTensor *y, const LitniceTensor *o) {
  F32(x, "add"); F32(y, "add"); F32(o, "add");
  const uint64_t n = numel(x), m = numel(y);
  if (m == 0 || n % m != 0 || numel(o) != n) return fail(b, "add: shapes");
  for (uint64_t i = 0; i < n; ++i) *at(o, i) = *at(x, i) + *at(y, i % m);
  return 0;
}
static int bias_op(void *b, const LitniceTensor *x, const LitniceTensor *bias,
                   const LitniceTensor *pre, const LitniceTensor *o, int act) {
  F32(x, "bias"); F32(bias, "bias"); F32(o, "bias");
  const int64_t C = last(x);
  for (uint64_t r = 0, R = prefix_count(x, 1); r < R; ++r) {
    for (int64_t c = 0; c < C; ++c) {
      const float v = *at1(x, r, c) + *at2(bias, 0, 0, c);
      float y = v;
      if (act == 1) y = v > 0.0f ? v : 0.0f;
      if (act == 2) y = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
      if (pre != NULL && pre->ptr != NULL) *at1(pre, r, c) = v;
      *at1(o, r, c) = y;
    }
  }
  return 0;
}
static int stub_add_bias_rowwise(void *b, const LitniceTensor *x, const LitniceTensor *bias, const LitniceTensor *o) {
  return bias_op(b, x, bias, NULL, o, 0);
}
static int stub_add_bias_relu_rowwise_inplace(void *b, const LitniceTensor *x, const LitniceTensor *bias) {
  return bias_op(b, x, bias, NULL, x, 1);
}
static int stub_add_bias_gelu_rowwise(void *b, const LitniceTensor *x, const LitniceTensor *bias,
                                      const LitniceTensor *pre, const LitniceTensor *o) {
  return bias_op(b, x, bias, pre, o, 2);
}
static int stub_mul_scalar(void *b, const LitniceTensor *x, float s, const LitniceTensor *o) {
  F32(x, "mul_scalar"); F32(o, "mul_scalar");
  for (uint64_t i = 0, n = numel(x); i < n; ++i) *at(o, i) = *at(x, i) * s;
  return 0;
}
/* rhs: 0 = b [K, N]; 1 = b [..., K, N] per prefix; 2 = b [..., N, K] per prefix. */
static int gemm_op(void *b, const LitniceTensor *x, const LitniceTensor *y, const LitniceTensor *o, int rhs) {
  F32(x, "gemm"); F32(y, "gemm"); F32(o, "gemm");
  const int64_t M = x->dims[x->ndim - 2], K = x->dims[x->ndim - 1];
  const int64_t N = rhs == 2 ? y->dims[y->ndim - 2] : y->dims[y->ndim - 1];
  for (uint64_t p = 0, P = prefix_count(x, 2); p < P; ++p)
    for (int64_t r = 0; r < M; ++r)
      for (int64_t c = 0; c < N; ++c) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
          const float w = rhs == 0 ? *at2(y, 0, k, c) : rhs == 1 ? *at2(y, p, k, c) : *at2(y, p, c, k);
          acc += *at2(x, p, r, k) * w;
        }
        *at2(o, p, r, c) = acc;
      }
  return 0;
}
static int stub_gemm_ranked_matrix_rhs(void *b, const LitniceTensor *x, const LitniceTensor *y, const LitniceTensor *o) {
  return gemm_op(b, x, y, o, 0);
}
static int stub_gemm_batched(void *b, const LitniceTensor *x, const LitniceTensor *y, const LitniceTensor *o) {
  return gemm_op(b, x, y, o, 1);
}
static int stub_gemm_batched_rhs_t(void *b, const LitniceTensor *x, const LitniceTensor *y, const LitniceTensor *o) {
  return gemm_op(b, x, y, o, 2);
}
static int stub_layernorm_forward(void *b, const LitniceTensor *x, const LitniceTensor *g,
                                  const LitniceTensor *be, const LitniceTensor *o) {
  F32(x, "layernorm"); F32(o, "layernorm");
  const int64_t C = last(x);
  for (uint64_t r = 0, R = prefix_count(x, 1); r < R; ++r) {
    double mean = 0.0, var = 0.0;
    for (int64_t c = 0; c < C; ++c) mean += *at1(x, r, c);
    mean /= (double)C;
    for (int64_t c = 0; c < C; ++c) { const double d = *at1(x, r, c) - mean; var += d * d; }
    var /= (double)C;
    const float inv_std = 1.0f / sqrtf((float)var + 1e-5f);
    for (int64_t c = 0; c < C; ++c)
      *at1(o, r, c) = (*at1(x, r, c) - (float)mean) * inv_std * *at2(g, 0, 0, c) + *at2(be, 0, 0, c);
  }
  return 0;
}
static int stub_embedding_lookup(void *b, const LitniceTensor *table, const LitniceTensor *ids,
                                 const LitniceTensor *o) {
  F32(table, "embedding_lookup");
  if (ids->dtype_id != LITNICE_DTYPE_I32) return fail(b, "embedding_lookup: ids must be I32");
  const int64_t V = table->dims[0], D = table->dims[1];
  for (uint64_t t = 0, n = numel(ids); t < n; ++t) {
    int32_t id;
    memcpy(&id, (const char *)ids->ptr + prefix_offset(ids, t, 0), sizeof id);
    if (id < 0 || id >= V) return fail(b, "embedding_lookup: id out of range");
    for (int64_t d = 0; d < D; ++d) *at1(o, t, d) = *at2(table, 0, id, d);
  }
  return 0;
}
/* Softmax of each row over its first `cols` entries (scaled); the rest 0. */
static int softmax_op(void *b, const LitniceTensor *x, float scale, const LitniceTensor *o, int causal) {
  F32(x, "softmax"); F32(o, "softmax");
  const int64_t C = last(x);
#if STUB_VARIANT == 5
  (void)scale; (void)causal; (void)C;
  return fail(b, "softmax: planted failure");
#endif
  for (uint64_t r = 0, R = prefix_count(x, 1); r < R; ++r) {
    const int64_t n = causal ? (int64_t)(r % (uint64_t)C) + 1 : C;
    float mx = -INFINITY;
    for (int64_t c = 0; c < n; ++c) if (*at1(x, r, c) * scale > mx) mx = *at1(x, r, c) * scale;
    double sum = 0.0;
    for (int64_t c = 0; c < C; ++c) {
      const float e = c < n ? expf(*at1(x, r, c) * scale - mx) : 0.0f;
      *at1(o, r, c) = e;
      sum += e;
    }
    const float inv = (float)(1.0 / sum);
    for (int64_t c = 0; c < n; ++c) *at1(o, r, c) *= inv;
  }
  return 0;
}
static int stub_softmax_rows(void *b, const LitniceTensor *x, const LitniceTensor *o) {
  return softmax_op(b, x, 1.0f, o, 0);
}
static int stub_scaled_causal_softmax_rows(void *b, const LitniceTensor *s, float scale, const LitniceTensor *o) {
  return softmax_op(b, s, scale, o, 1);
}
static int stub_apply_causal_mask_inplace(void *b, const LitniceTensor *s, float neg_inf) {
  F32(s, "apply_causal_mask_inplace");
  const int64_t T = s->dims[s->ndim - 1];
  for (uint64_t p = 0, P = prefix_count(s, 2); p < P; ++p)
    for (int64_t i = 0; i < T; ++i)
      for (int64_t j = i + 1; j < T; ++j) *at2(s, p, i, j) = neg_inf;
  return 0;
}
static int stub_rotary_embedding_inplace(void *b, const LitniceTensor *x, int64_t n_heads, float base,
                                         uint32_t inverse, int64_t first_position) {
  F32(x, "rotary_embedding_inplace");
  const int64_t S = x->dims[x->ndim - 2], D = last(x), hd = D / n_heads, half = hd / 2;
  const float sign = inverse ? -1.0f : 1.0f;
  for (uint64_t r = 0, R = prefix_count(x, 1); r < R; ++r) {
    const float pos = (float)(first_position + (int64_t)(r % (uint64_t)S));
    for (int64_t h = 0; h < n_heads; ++h)
      for (int64_t i = 0; i < half; ++i) {
        const float angle = pos * powf(base, -2.0f * (float)i / (float)hd);
        const float c = cosf(angle), s = sign * sinf(angle);
        float *x1 = at1(x, r, h * hd + i), *x2 = at1(x, r, h * hd + i + half);
        const float a = *x1, bb = *x2;
        *x1 = a * c - bb * s;
        *x2 = a * s + bb * c;
      }
  }
  return 0;
}

/* ---- Timing: none -------------------------------------------------------- */
static int stub_timing_prepare(void *b, uint64_t n) { (void)b; (void)n; return 0; }
static int stub_timing_mark_begin(void *b, uint32_t op) { (void)b; (void)op; return 0; }
static int stub_timing_mark_end(void *b) { (void)b; return 0; }
static int stub_timing_report(void *b, LitniceBackendTimingReport *o) {
  (void)b; memset(o, 0, sizeof *o); return 0;
}

static const LitniceBackendApiV1 table = {
    .abi_version = STUB_VARIANT == 1 ? 999u : LITNICE_BACKEND_ABI_VERSION,
    .struct_size = STUB_VARIANT == 2 ? (uint32_t)offsetof(LitniceBackendApiV1, timing_report)
                   : (STUB_VARIANT == 7 || STUB_VARIANT == 8)
                       ? LITNICE_BACKEND_API_V1_MIN_SIZE
                       : (uint32_t)sizeof(LitniceBackendApiV1),
    .create = stub_create,
    .destroy = stub_destroy,
    .last_error = stub_last_error,
    .device = stub_device,
    .precision_variants = stub_precision_variants,
    .fused_ops = stub_fused_ops,
    .capabilities = stub_capabilities,
    .memory_info = stub_memory_info,
    .alloc = stub_alloc,
    .free = stub_free,
    .copy_host2device = stub_memcpy,
    .copy_device2host = stub_memcpy,
    .copy = stub_copy,
    .cast = stub_cast,
    .fill = stub_fill,
    .add = stub_add,
    .add_bias_rowwise = stub_add_bias_rowwise,
    .add_bias_relu_rowwise_inplace = stub_add_bias_relu_rowwise_inplace,
    .add_bias_gelu_rowwise = stub_add_bias_gelu_rowwise,
    .mul_scalar = stub_mul_scalar,
    .gemm_ranked_matrix_rhs = stub_gemm_ranked_matrix_rhs,
    .gemm_batched = stub_gemm_batched,
    .gemm_batched_rhs_t = stub_gemm_batched_rhs_t,
    .layernorm_forward = STUB_VARIANT == 3 ? NULL : stub_layernorm_forward,
    .embedding_lookup = stub_embedding_lookup,
    .softmax_rows = stub_softmax_rows,
    .scaled_causal_softmax_rows = stub_scaled_causal_softmax_rows,
    .apply_causal_mask_inplace = stub_apply_causal_mask_inplace,
    .rotary_embedding_inplace = stub_rotary_embedding_inplace,
    .timing_prepare = stub_timing_prepare,
    .timing_mark_begin = stub_timing_mark_begin,
    .timing_mark_end = stub_timing_mark_end,
    .timing_report = stub_timing_report,
};

const LitniceBackendApiV1 *litnice_backend_get_api(void) { return &table; }
