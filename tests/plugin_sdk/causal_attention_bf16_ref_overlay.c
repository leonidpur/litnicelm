/* Copyright 2026 Leonid Purgalin
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * https://github.com/leonidpur/litnicelm */

/* A reference backend overlay in plain C11, built from the installed plugin
 * SDK alone: it adds LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT
 * (causal_attention_forward / _backward, include/backend_plugin_api.h) to
 * any base backend, with naive host math (accumulation in double, results
 * rounded to BF16 to nearest even) on host copies of the operands
 * (ref_overlay_host.h). It is the contract's executable reference, not a
 * fast implementation; tests/causal_attention_bf16_e2e.sh runs
 * model_algo.attention: cudnn_flash and the preset max_fused through it.
 * BF16 activations need a base with LITNICE_BACKEND_PRECISION_BF16ACT.
 *
 * BF16 qkv, out, dout and dqkv, F32 stats; any head size, batch and sequence
 * length; any strides. At destroy it writes "causal_attention_bf16 calls N"
 * to $LITNICE_TEST_ATTENTION_BF16_COUNT, if set. */

#include "ref_overlay_host.h"

typedef struct RefOverlay {
  LitniceBackendBase base;
  unsigned long calls;
  char error[256];
} RefOverlay;

static int fail(RefOverlay *o, const char *message) {
  snprintf(o->error, sizeof o->error, "causal_attention_bf16 reference overlay: %s", message);
  return 1;
}

static void *ref_create(uint32_t device, const LitniceBackendBase *base, char *err,
                        uint32_t err_len) {
  (void)device;
  RefOverlay *o = (RefOverlay *)calloc(1, sizeof(RefOverlay));
  if (o == NULL) {
    snprintf(err, err_len, "causal_attention_bf16 reference overlay: out of memory");
    return NULL;
  }
  o->base = *base;
  return o;
}

static void ref_destroy(void *p) {
  RefOverlay *o = (RefOverlay *)p;
  ref_write_count("LITNICE_TEST_ATTENTION_BF16_COUNT", "causal_attention_bf16", o->calls);
  free(o);
}

static const char *ref_last_error(void *p) { return ((RefOverlay *)p)->error; }

static int ref_fused_ops(void *p, uint32_t *out) {
  (void)p;
  *out = LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT;
  return 0;
}

static int fetch(RefOverlay *o, const LitniceTensor *t, const char *name, HostTensor *h) {
  char msg[200];
  if (ref_fetch(&o->base, t, name, h, msg, sizeof msg) != 0) return fail(o, msg);
  return 0;
}

static int store(RefOverlay *o, const HostTensor *h, const char *name) {
  char msg[200];
  if (ref_store(&o->base, h, name, msg, sizeof msg) != 0) return fail(o, msg);
  return 0;
}

/* A rank-3 tensor of the given dtype. */
static int rank3(RefOverlay *o, const HostTensor *h, uint32_t dtype, const char *what) {
  if (h->t.ndim != 3 || h->t.dtype_id != dtype) return fail(o, what);
  return 0;
}

static double at(const HostTensor *h, int64_t b, int64_t s, int64_t c) {
  return ref_get(h, b * h->t.dims[1] + s, c);
}
static void put(HostTensor *h, int64_t b, int64_t s, int64_t c, double v) {
  ref_set(h, b * h->t.dims[1] + s, c, v);
}

/* Shapes shared by forward and backward; *dh gets the head size. */
static int check_shapes(RefOverlay *o, const HostTensor *qkv, const HostTensor *out,
                        int64_t n_heads, int64_t *dh) {
  if (rank3(o, qkv, LITNICE_DTYPE_BF16, "qkv must be a rank-3 BF16 tensor") ||
      rank3(o, out, LITNICE_DTYPE_BF16, "out must be a rank-3 BF16 tensor")) {
    return 1;
  }
  const int64_t D = qkv->t.dims[2] / 3;
  if (qkv->t.dims[2] != 3 * D || n_heads <= 0 || D % n_heads != 0) {
    return fail(o, "qkv must be [B, S, 3D] with D divisible by n_heads");
  }
  if (out->t.dims[0] != qkv->t.dims[0] || out->t.dims[1] != qkv->t.dims[1] ||
      out->t.dims[2] != D) {
    return fail(o, "out must be [B, S, D]");
  }
  *dh = D / n_heads;
  return 0;
}

static int check_stats(RefOverlay *o, const HostTensor *stats, const HostTensor *qkv,
                       int64_t n_heads) {
  if (rank3(o, stats, LITNICE_DTYPE_F32, "stats must be a rank-3 F32 tensor")) return 1;
  if (stats->t.dims[0] != qkv->t.dims[0] || stats->t.dims[1] != n_heads ||
      stats->t.dims[2] != qkv->t.dims[1]) {
    return fail(o, "stats must be [B, H, S]");
  }
  return 0;
}

/* q_i . k_j of head h (offsets a and b in the last dim). */
static double dot(const HostTensor *x, int64_t bi, int64_t i, int64_t a, const HostTensor *y,
                  int64_t j, int64_t b, int64_t dh) {
  double s = 0.0;
  for (int64_t d = 0; d < dh; ++d) s += at(x, bi, i, a + d) * at(y, bi, j, b + d);
  return s;
}

static int ref_forward(void *p, const LitniceTensor *qkv_t, int64_t n_heads, float scale,
                       const LitniceTensor *out_t, const LitniceTensor *stats_t) {
  RefOverlay *o = (RefOverlay *)p;
  ++o->calls;
  const int with_stats = stats_t != NULL && stats_t->ptr != NULL;
  HostTensor qkv, out, stats;
  memset(&qkv, 0, sizeof qkv); memset(&out, 0, sizeof out); memset(&stats, 0, sizeof stats);
  int64_t dh = 0;
  int rc = fetch(o, qkv_t, "qkv", &qkv) || fetch(o, out_t, "out", &out) ||
           (with_stats && fetch(o, stats_t, "stats", &stats)) ||
           check_shapes(o, &qkv, &out, n_heads, &dh) ||
           (with_stats && check_stats(o, &stats, &qkv, n_heads)) ||
           (with_stats && ref_overlap(&out, &stats) && fail(o, "out and stats overlap"));
  const int64_t B = qkv.t.dims[0], S = qkv.t.dims[1], D = out.t.dims[2];
  double *w = rc == 0 ? (double *)malloc((size_t)S * sizeof(double)) : NULL;
  if (rc == 0 && w == NULL) rc = fail(o, "out of memory");
  for (int64_t b = 0; rc == 0 && b < B; ++b) {
    for (int64_t h = 0; h < n_heads; ++h) {
      for (int64_t i = 0; i < S; ++i) {
        double m = -INFINITY;
        for (int64_t j = 0; j <= i; ++j) {
          w[j] = (double)scale * dot(&qkv, b, i, h * dh, &qkv, j, D + h * dh, dh);
          if (w[j] > m) m = w[j];
        }
        double l = 0.0;
        for (int64_t j = 0; j <= i; ++j) {
          w[j] = exp(w[j] - m);
          l += w[j];
        }
        for (int64_t d = 0; d < dh; ++d) {
          double acc = 0.0;
          for (int64_t j = 0; j <= i; ++j) acc += w[j] * at(&qkv, b, j, 2 * D + h * dh + d);
          put(&out, b, i, h * dh + d, acc / l);
        }
        if (with_stats) put(&stats, b, h, i, m + log(l));
      }
    }
  }
  if (rc == 0) rc = store(o, &out, "out") || (with_stats && store(o, &stats, "stats"));
  free(w);
  ref_release(&qkv); ref_release(&out); ref_release(&stats);
  return rc;
}

static int ref_backward(void *p, const LitniceTensor *qkv_t, const LitniceTensor *out_t,
                        const LitniceTensor *dout_t, const LitniceTensor *stats_t,
                        int64_t n_heads, float scale, const LitniceTensor *dqkv_t) {
  RefOverlay *o = (RefOverlay *)p;
  ++o->calls;
  HostTensor qkv, out, dout, stats, dqkv;
  memset(&qkv, 0, sizeof qkv); memset(&out, 0, sizeof out); memset(&dout, 0, sizeof dout);
  memset(&stats, 0, sizeof stats); memset(&dqkv, 0, sizeof dqkv);
  int64_t dh = 0;
  int rc = (stats_t == NULL || stats_t->ptr == NULL) ? fail(o, "backward needs stats") : 0;
  rc = rc || fetch(o, qkv_t, "qkv", &qkv) || fetch(o, out_t, "out", &out) ||
       fetch(o, dout_t, "dout", &dout) || fetch(o, stats_t, "stats", &stats) ||
       fetch(o, dqkv_t, "dqkv", &dqkv) || check_shapes(o, &qkv, &out, n_heads, &dh) ||
       check_stats(o, &stats, &qkv, n_heads) ||
       rank3(o, &dout, LITNICE_DTYPE_BF16, "dout must be a rank-3 BF16 tensor") ||
       rank3(o, &dqkv, LITNICE_DTYPE_BF16, "dqkv must be a rank-3 BF16 tensor");
  if (rc == 0 && (dout.t.dims[0] != out.t.dims[0] || dout.t.dims[1] != out.t.dims[1] ||
                  dout.t.dims[2] != out.t.dims[2])) {
    rc = fail(o, "dout must be [B, S, D]");
  }
  if (rc == 0 && (dqkv.t.dims[0] != qkv.t.dims[0] || dqkv.t.dims[1] != qkv.t.dims[1] ||
                  dqkv.t.dims[2] != qkv.t.dims[2])) {
    rc = fail(o, "dqkv must be [B, S, 3D]");
  }
  const int64_t B = qkv.t.dims[0], S = qkv.t.dims[1], D = out.t.dims[2];
  /* Per (b, h): dq, dk, dv as S x dh doubles. */
  double *g = rc == 0 ? (double *)malloc((size_t)(3 * S * dh) * sizeof(double)) : NULL;
  if (rc == 0 && g == NULL) rc = fail(o, "out of memory");
  for (int64_t b = 0; rc == 0 && b < B; ++b) {
    for (int64_t h = 0; h < n_heads; ++h) {
      double *dq = g, *dk = g + S * dh, *dv = g + 2 * S * dh;
      memset(g, 0, (size_t)(3 * S * dh) * sizeof(double));
      for (int64_t i = 0; i < S; ++i) {
        const double lse = at(&stats, b, h, i);
        const double delta = dot(&dout, b, i, h * dh, &out, i, h * dh, dh);
        for (int64_t j = 0; j <= i; ++j) {
          const double pij =
              exp((double)scale * dot(&qkv, b, i, h * dh, &qkv, j, D + h * dh, dh) - lse);
          const double ds = pij * (dot(&dout, b, i, h * dh, &qkv, j, 2 * D + h * dh, dh) - delta);
          for (int64_t d = 0; d < dh; ++d) {
            dq[i * dh + d] += (double)scale * ds * at(&qkv, b, j, D + h * dh + d);
            dk[j * dh + d] += (double)scale * ds * at(&qkv, b, i, h * dh + d);
            dv[j * dh + d] += pij * at(&dout, b, i, h * dh + d);
          }
        }
      }
      for (int64_t i = 0; i < S; ++i) {
        for (int64_t d = 0; d < dh; ++d) {
          put(&dqkv, b, i, h * dh + d, dq[i * dh + d]);
          put(&dqkv, b, i, D + h * dh + d, dk[i * dh + d]);
          put(&dqkv, b, i, 2 * D + h * dh + d, dv[i * dh + d]);
        }
      }
    }
  }
  if (rc == 0) rc = store(o, &dqkv, "dqkv");
  free(g);
  ref_release(&qkv); ref_release(&out); ref_release(&dout); ref_release(&stats);
  ref_release(&dqkv);
  return rc;
}

static const LitniceBackendApiV1 ops = {
    .last_error = ref_last_error,
    .fused_ops = ref_fused_ops,
    .causal_attention_forward = ref_forward,
    .causal_attention_backward = ref_backward,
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
