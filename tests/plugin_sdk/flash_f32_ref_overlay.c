/* Copyright 2026 Leonid Purgalin
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * https://github.com/leonidpur/litnicelm */

/* A reference backend overlay in plain C11, built from the installed plugin
 * SDK alone: it adds LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32
 * (causal_attention_f32_forward / _backward, include/backend_plugin_api.h)
 * to a host-memory backend such as the CPU backend, with naive host math
 * (accumulation in double, rounded once to F32). It is the contract's
 * executable reference, not a fast implementation; tests/flash_f32_e2e.sh
 * runs model_algo.attention: flash_f32 through it.
 *
 * Any head size, any batch and sequence length; F32 tensors in host memory
 * (LITNICE_DEVICE_CPU), the last dim of every tensor contiguous. At destroy
 * it writes "flash_f32 calls N" (forward and backward calls) to
 * $LITNICE_TEST_FLASH_F32_COUNT, if set. */

#include "backend_plugin_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct RefOverlay {
  unsigned long calls;
  char error[256];
} RefOverlay;

static int fail(RefOverlay *o, const char *message) {
  snprintf(o->error, sizeof o->error, "flash_f32 reference overlay: %s", message);
  return 1;
}

static void *ref_create(uint32_t device, const LitniceBackendBase *base, char *err,
                        uint32_t err_len) {
  (void)base;
  if (device != LITNICE_DEVICE_CPU) {
    snprintf(err, err_len, "flash_f32 reference overlay: host memory only (a CPU base backend)");
    return NULL;
  }
  RefOverlay *o = (RefOverlay *)calloc(1, sizeof(RefOverlay));
  if (o == NULL) snprintf(err, err_len, "flash_f32 reference overlay: out of memory");
  return o;
}

static void ref_destroy(void *p) {
  RefOverlay *o = (RefOverlay *)p;
  const char *path = getenv("LITNICE_TEST_FLASH_F32_COUNT");
  if (path != NULL && path[0] != '\0') {
    FILE *f = fopen(path, "w");
    if (f != NULL) {
      fprintf(f, "flash_f32 calls %lu\n", o->calls);
      fclose(f);
    }
  }
  free(o);
}

static const char *ref_last_error(void *p) { return ((RefOverlay *)p)->error; }

static int ref_fused_ops(void *p, uint32_t *out) {
  (void)p;
  *out = LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32;
  return 0;
}

/* A [B, S, C] F32 host tensor with a contiguous last dim. */
typedef struct View3 {
  char *ptr;
  int64_t B, S, C;
  int64_t sb, ss;  /* byte strides of dims 0 and 1 */
} View3;

static int view3(RefOverlay *o, const LitniceTensor *t, const char *name, View3 *v) {
  char msg[160];
  if (t == NULL || t->ndim != 3 || t->dtype_id != LITNICE_DTYPE_F32 ||
      t->device_id != LITNICE_DEVICE_CPU || t->strides_bytes[2] != (int64_t)sizeof(float)) {
    snprintf(msg, sizeof msg, "%s must be a rank-3 F32 host tensor with a contiguous last dim",
             name);
    return fail(o, msg);
  }
  v->ptr = (char *)t->ptr;
  v->B = t->dims[0];
  v->S = t->dims[1];
  v->C = t->dims[2];
  v->sb = t->strides_bytes[0];
  v->ss = t->strides_bytes[1];
  return 0;
}

static float *at3(const View3 *v, int64_t b, int64_t s, int64_t c) {
  return (float *)(v->ptr + b * v->sb + s * v->ss) + c;
}

/* stats [B, H, S] F32 host. */
static int stats_view(RefOverlay *o, const LitniceTensor *t, int64_t B, int64_t H, int64_t S,
                      View3 *v) {
  if (view3(o, t, "stats", v) != 0) return 1;
  if (v->B != B || v->S != H || v->C != S) return fail(o, "stats must be [B, H, S]");
  return 0;
}

/* Shapes shared by forward and backward; *dh gets the head size. */
static int check_shapes(RefOverlay *o, const View3 *qkv, const View3 *out, int64_t n_heads,
                        int64_t *dh) {
  const int64_t D = qkv->C / 3;
  if (qkv->C != 3 * D || n_heads <= 0 || D % n_heads != 0) {
    return fail(o, "qkv must be [B, S, 3D] with D divisible by n_heads");
  }
  if (out->B != qkv->B || out->S != qkv->S || out->C != D) return fail(o, "out must be [B, S, D]");
  *dh = D / n_heads;
  return 0;
}

static double dot_rows(const float *a, const float *b, int64_t n) {
  double s = 0.0;
  for (int64_t d = 0; d < n; ++d) s += (double)a[d] * (double)b[d];
  return s;
}

static int ref_forward(void *p, const LitniceTensor *qkv_t, int64_t n_heads, float scale,
                       const LitniceTensor *out_t, const LitniceTensor *stats_t) {
  RefOverlay *o = (RefOverlay *)p;
  ++o->calls;
  View3 qkv, out, stats;
  int64_t dh = 0;
  if (view3(o, qkv_t, "qkv", &qkv) != 0 || view3(o, out_t, "out", &out) != 0 ||
      check_shapes(o, &qkv, &out, n_heads, &dh) != 0) {
    return 1;
  }
  const int with_stats = stats_t != NULL && stats_t->ptr != NULL;
  if (with_stats && stats_view(o, stats_t, qkv.B, n_heads, qkv.S, &stats) != 0) return 1;
  const int64_t D = out.C, S = qkv.S;
  double *w = (double *)malloc((size_t)S * sizeof(double));
  double *acc = (double *)malloc((size_t)dh * sizeof(double));
  if (w == NULL || acc == NULL) {
    free(w);
    free(acc);
    return fail(o, "out of memory");
  }
  for (int64_t b = 0; b < qkv.B; ++b) {
    for (int64_t h = 0; h < n_heads; ++h) {
      for (int64_t i = 0; i < S; ++i) {
        const float *q = at3(&qkv, b, i, h * dh);
        double m = -INFINITY;
        for (int64_t j = 0; j <= i; ++j) {
          w[j] = (double)scale * dot_rows(q, at3(&qkv, b, j, D + h * dh), dh);
          if (w[j] > m) m = w[j];
        }
        double l = 0.0;
        for (int64_t j = 0; j <= i; ++j) {
          w[j] = exp(w[j] - m);
          l += w[j];
        }
        for (int64_t d = 0; d < dh; ++d) acc[d] = 0.0;
        for (int64_t j = 0; j <= i; ++j) {
          const float *v = at3(&qkv, b, j, 2 * D + h * dh);
          for (int64_t d = 0; d < dh; ++d) acc[d] += w[j] * (double)v[d];
        }
        float *y = at3(&out, b, i, h * dh);
        for (int64_t d = 0; d < dh; ++d) y[d] = (float)(acc[d] / l);
        if (with_stats) *at3(&stats, b, h, i) = (float)(m + log(l));
      }
    }
  }
  free(w);
  free(acc);
  return 0;
}

static int ref_backward(void *p, const LitniceTensor *qkv_t, const LitniceTensor *out_t,
                        const LitniceTensor *dout_t, const LitniceTensor *stats_t,
                        int64_t n_heads, float scale, const LitniceTensor *dqkv_t) {
  RefOverlay *o = (RefOverlay *)p;
  ++o->calls;
  View3 qkv, out, dout, stats, dqkv;
  int64_t dh = 0;
  if (view3(o, qkv_t, "qkv", &qkv) != 0 || view3(o, out_t, "out", &out) != 0 ||
      view3(o, dout_t, "dout", &dout) != 0 || view3(o, dqkv_t, "dqkv", &dqkv) != 0 ||
      check_shapes(o, &qkv, &out, n_heads, &dh) != 0) {
    return 1;
  }
  if (stats_t == NULL || stats_t->ptr == NULL) return fail(o, "backward needs stats");
  if (stats_view(o, stats_t, qkv.B, n_heads, qkv.S, &stats) != 0) return 1;
  if (dout.B != out.B || dout.S != out.S || dout.C != out.C) return fail(o, "dout must be [B, S, D]");
  if (dqkv.B != qkv.B || dqkv.S != qkv.S || dqkv.C != qkv.C) return fail(o, "dqkv must be [B, S, 3D]");
  const int64_t D = out.C, S = qkv.S;
  /* Per (b, h): dq, dk, dv as S x dh doubles. */
  double *g = (double *)malloc((size_t)(3 * S * dh) * sizeof(double));
  if (g == NULL) return fail(o, "out of memory");
  for (int64_t b = 0; b < qkv.B; ++b) {
    for (int64_t h = 0; h < n_heads; ++h) {
      double *dq = g, *dk = g + S * dh, *dv = g + 2 * S * dh;
      memset(g, 0, (size_t)(3 * S * dh) * sizeof(double));
      for (int64_t i = 0; i < S; ++i) {
        const float *q = at3(&qkv, b, i, h * dh);
        const float *go = at3(&dout, b, i, h * dh);
        const double lse = (double)*at3(&stats, b, h, i);
        const double delta = dot_rows(go, at3(&out, b, i, h * dh), dh);
        for (int64_t j = 0; j <= i; ++j) {
          const float *k = at3(&qkv, b, j, D + h * dh);
          const float *v = at3(&qkv, b, j, 2 * D + h * dh);
          const double pij = exp((double)scale * dot_rows(q, k, dh) - lse);
          const double ds = pij * (dot_rows(go, v, dh) - delta);
          for (int64_t d = 0; d < dh; ++d) {
            dq[i * dh + d] += (double)scale * ds * (double)k[d];
            dk[j * dh + d] += (double)scale * ds * (double)q[d];
            dv[j * dh + d] += pij * (double)go[d];
          }
        }
      }
      for (int64_t i = 0; i < S; ++i) {
        for (int64_t d = 0; d < dh; ++d) {
          *at3(&dqkv, b, i, h * dh + d) = (float)dq[i * dh + d];
          *at3(&dqkv, b, i, D + h * dh + d) = (float)dk[i * dh + d];
          *at3(&dqkv, b, i, 2 * D + h * dh + d) = (float)dv[i * dh + d];
        }
      }
    }
  }
  free(g);
  return 0;
}

static const LitniceBackendApiV1 ops = {
    .last_error = ref_last_error,
    .fused_ops = ref_fused_ops,
    .causal_attention_f32_forward = ref_forward,
    .causal_attention_f32_backward = ref_backward,
};

static const LitniceBackendOverlayV1 overlay = {
    .abi_version = LITNICE_BACKEND_ABI_VERSION,
    .struct_size = (uint32_t)sizeof(LitniceBackendOverlayV1),
    .create = ref_create,
    .destroy = ref_destroy,
    .ops = &ops,
    .ops_struct_size = (uint32_t)sizeof(LitniceBackendApiV1),
    .reserved = 0u,
};

const LitniceBackendOverlayV1 *litnice_backend_overlay_get_api(void) { return &overlay; }
