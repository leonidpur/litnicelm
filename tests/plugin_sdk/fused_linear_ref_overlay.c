/* Copyright 2026 Leonid Purgalin
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * https://github.com/leonidpur/litnicelm */

/* A reference backend overlay in plain C11, built from the installed plugin
 * SDK alone: it adds LITNICE_BACKEND_FUSED_LINEAR (linear_forward,
 * linear_backward_params, linear_backward_params_accumulate;
 * include/backend_plugin_api.h) to any base backend, with naive host math
 * (accumulation in double) on host copies of the operands
 * (ref_overlay_host.h). It is the contract's executable reference, not a
 * fast implementation; tests/fused_linear_e2e.sh runs model_algo.projections
 * and model_algo.ffn_linear fused_linear through it.
 *
 * F32 or BF16 x, w and out (x and w the same dtype), F32 bias, dw and dbias;
 * any strides. At destroy it writes "fused_linear calls N" to
 * $LITNICE_TEST_FUSED_LINEAR_COUNT, if set. */

#include "ref_overlay_host.h"

typedef struct RefOverlay {
  LitniceBackendBase base;
  unsigned long calls;
  char error[256];
} RefOverlay;

static int fail(RefOverlay *o, const char *message) {
  snprintf(o->error, sizeof o->error, "fused_linear reference overlay: %s", message);
  return 1;
}

static void *ref_create(uint32_t device, const LitniceBackendBase *base, char *err,
                        uint32_t err_len) {
  (void)device;
  RefOverlay *o = (RefOverlay *)calloc(1, sizeof(RefOverlay));
  if (o == NULL) {
    snprintf(err, err_len, "fused_linear reference overlay: out of memory");
    return NULL;
  }
  o->base = *base;
  return o;
}

static void ref_destroy(void *p) {
  RefOverlay *o = (RefOverlay *)p;
  ref_write_count("LITNICE_TEST_FUSED_LINEAR_COUNT", "fused_linear", o->calls);
  free(o);
}

static const char *ref_last_error(void *p) { return ((RefOverlay *)p)->error; }

static int ref_fused_ops(void *p, uint32_t *out) {
  (void)p;
  *out = LITNICE_BACKEND_FUSED_LINEAR;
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

static int ref_forward(void *p, const LitniceTensor *x_t, const LitniceTensor *w_t,
                       const LitniceTensor *b_t, uint32_t relu, const LitniceTensor *out_t) {
  RefOverlay *o = (RefOverlay *)p;
  ++o->calls;
  HostTensor x, w, b, out;
  memset(&x, 0, sizeof x); memset(&w, 0, sizeof w);
  memset(&b, 0, sizeof b); memset(&out, 0, sizeof out);
  int rc = fetch(o, x_t, "x", &x) || fetch(o, w_t, "w", &w) || fetch(o, b_t, "bias", &b) ||
           fetch(o, out_t, "out", &out);
  if (rc == 0) {
    const int64_t rows = ref_rows(&x.t), in = ref_cols(&x.t), n = ref_cols(&w.t);
    if (w.t.ndim != 2 || w.t.dims[0] != in || ref_cols(&out.t) != n ||
        ref_rows(&out.t) != rows || ref_numel(&b.t) != n || b.t.dtype_id != LITNICE_DTYPE_F32) {
      rc = fail(o, "x [..., in], w [in, out], bias [1, out] F32, out [..., out]");
    } else {
      for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < n; ++c) {
          double acc = 0.0;
          for (int64_t i = 0; i < in; ++i) acc += ref_get(&x, r, i) * ref_get(&w, i, c);
          acc += ref_get(&b, 0, c);
          if (relu != 0u && acc < 0.0) acc = 0.0;
          ref_set(&out, r, c, acc);
        }
      }
      rc = store(o, &out, "out");
    }
  }
  ref_release(&x); ref_release(&w); ref_release(&b); ref_release(&out);
  return rc;
}

static int backward_params(RefOverlay *o, const LitniceTensor *x_t, const LitniceTensor *dy_t,
                           const LitniceTensor *dw_t, const LitniceTensor *db_t, int accumulate) {
  ++o->calls;
  HostTensor x, dy, dw, db;
  memset(&x, 0, sizeof x); memset(&dy, 0, sizeof dy);
  memset(&dw, 0, sizeof dw); memset(&db, 0, sizeof db);
  int rc = fetch(o, x_t, "x", &x) || fetch(o, dy_t, "dy", &dy) || fetch(o, dw_t, "dw", &dw) ||
           fetch(o, db_t, "dbias", &db);
  if (rc == 0) {
    const int64_t rows = ref_rows(&x.t), in = ref_cols(&x.t), n = ref_cols(&dy.t);
    if (ref_rows(&dy.t) != rows || dw.t.ndim != 2 || dw.t.dims[0] != in || dw.t.dims[1] != n ||
        ref_numel(&db.t) != n || dw.t.dtype_id != LITNICE_DTYPE_F32 ||
        db.t.dtype_id != LITNICE_DTYPE_F32) {
      rc = fail(o, "x [..., in], dy [..., out], dw [in, out] F32, dbias [1, out] F32");
    } else if (ref_overlap(&dw, &db)) {
      rc = fail(o, "dw and dbias overlap");
    } else {
      for (int64_t i = 0; i < in; ++i) {
        for (int64_t c = 0; c < n; ++c) {
          double acc = accumulate ? ref_get(&dw, i, c) : 0.0;
          double sum = 0.0;
          for (int64_t r = 0; r < rows; ++r) sum += ref_get(&x, r, i) * ref_get(&dy, r, c);
          ref_set(&dw, i, c, acc + sum);
        }
      }
      for (int64_t c = 0; c < n; ++c) {
        double sum = 0.0;
        for (int64_t r = 0; r < rows; ++r) sum += ref_get(&dy, r, c);
        ref_set(&db, 0, c, sum);
      }
      rc = store(o, &dw, "dw") || store(o, &db, "dbias");
    }
  }
  ref_release(&x); ref_release(&dy); ref_release(&dw); ref_release(&db);
  return rc;
}

static int ref_backward_params(void *p, const LitniceTensor *x, const LitniceTensor *dy,
                               const LitniceTensor *dw, const LitniceTensor *dbias) {
  return backward_params((RefOverlay *)p, x, dy, dw, dbias, 0);
}

static int ref_backward_params_accumulate(void *p, const LitniceTensor *x,
                                          const LitniceTensor *dy, const LitniceTensor *dw,
                                          const LitniceTensor *dbias) {
  return backward_params((RefOverlay *)p, x, dy, dw, dbias, 1);
}

static const LitniceBackendApiV1 ops = {
    .last_error = ref_last_error,
    .fused_ops = ref_fused_ops,
    .linear_forward = ref_forward,
    .linear_backward_params = ref_backward_params,
    .linear_backward_params_accumulate = ref_backward_params_accumulate,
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
