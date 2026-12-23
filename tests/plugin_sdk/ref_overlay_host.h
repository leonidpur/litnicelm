/* Copyright 2026 Leonid Purgalin
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * https://github.com/leonidpur/litnicelm */

/* Host copies of tensors for the reference overlays, in plain C11 over the
 * plugin SDK alone. A reference overlay runs on any base device: it copies
 * each operand's byte span (first to last element, strides kept) to the host
 * through the base's copy_device2host, computes in double on the host, and
 * writes each result span back through copy_host2device. A result's span is
 * read first, so the bytes between its rows that belong to other tensors are
 * written back unchanged. Two results of one call must not share bytes.
 *
 * Elements are F32 or BF16 (LITNICE_DTYPE_*); BF16 results are rounded to
 * nearest even from F32, so a result is rounded once from double to F32 and,
 * for BF16, once more from that F32. */

#ifndef LITNICE_REF_OVERLAY_HOST_H
#define LITNICE_REF_OVERLAY_HOST_H

#include "backend_plugin_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct HostTensor {
  LitniceTensor t;     /* the operand, ptr moved into host memory */
  const void *device;  /* the operand's first byte on the base's device */
  char *span;          /* host copy of [lowest byte, highest byte] */
  uint64_t bytes;
  int64_t lo;          /* byte offset of the first element from span start */
} HostTensor;

static inline size_t ref_dtype_size(uint32_t dtype) {
  return dtype == LITNICE_DTYPE_BF16 ? 2u : 4u;
}

static inline int64_t ref_numel(const LitniceTensor *t) {
  int64_t n = 1;
  for (uint32_t d = 0; d < t->ndim; ++d) n *= t->dims[d];
  return n;
}

/* Rows (the product of all dims but the last) and the last dim. */
static inline int64_t ref_rows(const LitniceTensor *t) {
  return t->ndim == 0 ? 1 : ref_numel(t) / t->dims[t->ndim - 1];
}
static inline int64_t ref_cols(const LitniceTensor *t) {
  return t->ndim == 0 ? 1 : t->dims[t->ndim - 1];
}

/* Byte offset of element (row, col) from the first element: row counts the
 * leading dims in row-major order. */
static inline int64_t ref_offset(const LitniceTensor *t, int64_t row, int64_t col) {
  int64_t off = col * t->strides_bytes[t->ndim - 1];
  for (int64_t d = (int64_t)t->ndim - 2; d >= 0; --d) {
    off += (row % t->dims[d]) * t->strides_bytes[d];
    row /= t->dims[d];
  }
  return off;
}

static inline float ref_bf16_to_f32(uint16_t h) {
  const uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

/* Round to nearest even; NaN stays NaN, Inf stays Inf. */
static inline uint16_t ref_f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof u);
  if ((u & 0x7f800000u) == 0x7f800000u) {
    return (uint16_t)((u >> 16) | ((u & 0xffffu) != 0u ? 0x40u : 0u));
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static inline double ref_get(const HostTensor *h, int64_t row, int64_t col) {
  const char *p = (const char *)h->t.ptr + ref_offset(&h->t, row, col);
  if (h->t.dtype_id == LITNICE_DTYPE_BF16) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return (double)ref_bf16_to_f32(v);
  }
  float v;
  memcpy(&v, p, sizeof v);
  return (double)v;
}

static inline void ref_set(HostTensor *h, int64_t row, int64_t col, double value) {
  char *p = (char *)h->t.ptr + ref_offset(&h->t, row, col);
  const float f = (float)value;
  if (h->t.dtype_id == LITNICE_DTYPE_BF16) {
    const uint16_t v = ref_f32_to_bf16(f);
    memcpy(p, &v, sizeof v);
  } else {
    memcpy(p, &f, sizeof f);
  }
}

/* Copies t's span to the host. 0, or 1 with a message in err. */
static inline int ref_fetch(const LitniceBackendBase *base, const LitniceTensor *t,
                            const char *name, HostTensor *h, char *err, size_t err_len) {
  memset(h, 0, sizeof *h);
  if (t == NULL || t->ptr == NULL || t->ndim == 0 || t->ndim > LITNICELM_MAX_TENSOR_RANK ||
      (t->dtype_id != LITNICE_DTYPE_F32 && t->dtype_id != LITNICE_DTYPE_BF16)) {
    snprintf(err, err_len, "%s must be a non-empty F32 or BF16 tensor", name);
    return 1;
  }
  int64_t lo = 0, hi = 0;
  for (uint32_t d = 0; d < t->ndim; ++d) {
    if (t->dims[d] <= 0) {
      snprintf(err, err_len, "%s has an empty dim", name);
      return 1;
    }
    const int64_t reach = (t->dims[d] - 1) * t->strides_bytes[d];
    if (reach < 0) lo += reach; else hi += reach;
  }
  hi += (int64_t)ref_dtype_size(t->dtype_id);
  h->bytes = (uint64_t)(hi - lo);
  h->lo = -lo;
  h->span = (char *)malloc(h->bytes);
  if (h->span == NULL) {
    snprintf(err, err_len, "out of memory");
    return 1;
  }
  h->device = (const char *)t->ptr + lo;
  if (base->api->copy_device2host(base->instance, h->span, h->device, h->bytes) != 0) {
    snprintf(err, err_len, "base copy_device2host of %s failed: %s", name,
             base->api->last_error(base->instance));
    free(h->span);
    h->span = NULL;
    return 1;
  }
  h->t = *t;
  h->t.ptr = h->span + h->lo;
  return 0;
}

/* Writes h's span back to the device. */
static inline int ref_store(const LitniceBackendBase *base, const HostTensor *h,
                            const char *name, char *err, size_t err_len) {
  if (base->api->copy_host2device(base->instance, (void *)h->device, h->span, h->bytes) != 0) {
    snprintf(err, err_len, "base copy_host2device of %s failed: %s", name,
             base->api->last_error(base->instance));
    return 1;
  }
  return 0;
}

/* 1 when the device spans of a and b share a byte. */
static inline int ref_overlap(const HostTensor *a, const HostTensor *b) {
  const char *a0 = (const char *)a->device, *b0 = (const char *)b->device;
  return a0 < b0 + b->bytes && b0 < a0 + a->bytes;
}

static inline void ref_release(HostTensor *h) {
  free(h->span);
  h->span = NULL;
}

/* gelu(v) = 0.5 v (1 + tanh(sqrt(2/pi) (v + 0.044715 v^3))), and its
 * derivative. */
static inline double ref_gelu(double v) {
  const double k = 0.7978845608028654;
  return 0.5 * v * (1.0 + tanh(k * (v + 0.044715 * v * v * v)));
}
static inline double ref_gelu_grad(double v) {
  const double k = 0.7978845608028654;
  const double t = tanh(k * (v + 0.044715 * v * v * v));
  return 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044715 * v * v);
}

/* Writes "<label> calls N" to the file $env names, if set. */
static inline void ref_write_count(const char *env, const char *label, unsigned long calls) {
  const char *path = getenv(env);
  if (path == NULL || path[0] == '\0') return;
  FILE *f = fopen(path, "w");
  if (f == NULL) return;
  fprintf(f, "%s calls %lu\n", label, calls);
  fclose(f);
}

#endif
