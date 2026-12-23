/* Copyright 2026 Leonid Purgalin
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * https://github.com/leonidpur/litnicelm */

/* A reference backend overlay in plain C11, built from the installed plugin
 * SDK alone: it adds LITNICE_BACKEND_FUSED_LINEAR_GELU (linear_forward_gelu,
 * linear_forward_gelu_aux, linear_backward_input_dgelu;
 * include/backend_plugin_api.h) to any base backend, with naive host math
 * (accumulation in double) on host copies of the operands
 * (ref_overlay_host.h). It is the contract's executable reference, not a
 * fast implementation; tests/fused_linear_e2e.sh runs a GELU FFN with
 * model_algo.ffn_linear fused_linear through it (next to
 * fused_linear_ref_overlay.c, which adds LITNICE_BACKEND_FUSED_LINEAR).
 *
 * F32 or BF16 x, w, dy, out, aux and dx (x and w the same dtype), F32 bias;
 * any strides. At destroy it writes "fused_linear_gelu calls N" to
 * $LITNICE_TEST_FUSED_LINEAR_GELU_COUNT, if set. */

#include "ref_overlay_host.h"

typedef struct RefOverlay {
  LitniceBackendBase base;
  unsigned long calls;
  char error[256];
} RefOverlay;

static int fail(RefOverlay *o, const char *message) {
  snprintf(o->error, sizeof o->error, "fused_linear_gelu reference overlay: %s", message);
  return 1;
}

static void *ref_create(uint32_t device, const LitniceBackendBase *base, char *err,
                        uint32_t err_len) {
  (void)device;
  RefOverlay *o = (RefOverlay *)calloc(1, sizeof(RefOverlay));
  if (o == NULL) {
    snprintf(err, err_len, "fused_linear_gelu reference overlay: out of memory");
    return NULL;
  }
  o->base = *base;
  return o;
}

static void ref_destroy(void *p) {
  RefOverlay *o = (RefOverlay *)p;
  ref_write_count("LITNICE_TEST_FUSED_LINEAR_GELU_COUNT", "fused_linear_gelu", o->calls);
  free(o);
}

static const char *ref_last_error(void *p) { return ((RefOverlay *)p)->error; }

static int ref_fused_ops(void *p, uint32_t *out) {
  (void)p;
  *out = LITNICE_BACKEND_FUSED_LINEAR_GELU;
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

/* out = gelu(x w + bias); aux (when aux_t != NULL) = x w + bias. The GELU is
 * taken of the pre-activation as F32, as in add_bias_gelu_rowwise. */
static int forward(RefOverlay *o, const LitniceTensor *x_t, const LitniceTensor *w_t,
                   const LitniceTensor *b_t, const LitniceTensor *out_t,
                   const LitniceTensor *aux_t) {
  ++o->calls;
  HostTensor x, w, b, out, aux;
  memset(&x, 0, sizeof x); memset(&w, 0, sizeof w); memset(&b, 0, sizeof b);
  memset(&out, 0, sizeof out); memset(&aux, 0, sizeof aux);
  int rc = fetch(o, x_t, "x", &x) || fetch(o, w_t, "w", &w) || fetch(o, b_t, "bias", &b) ||
           fetch(o, out_t, "out", &out) || (aux_t != NULL && fetch(o, aux_t, "aux", &aux));
  if (rc == 0) {
    const int64_t rows = ref_rows(&x.t), in = ref_cols(&x.t), n = ref_cols(&w.t);
    if (w.t.ndim != 2 || w.t.dims[0] != in || ref_cols(&out.t) != n ||
        ref_rows(&out.t) != rows || ref_numel(&b.t) != n || b.t.dtype_id != LITNICE_DTYPE_F32 ||
        (aux_t != NULL && (ref_rows(&aux.t) != rows || ref_cols(&aux.t) != n))) {
      rc = fail(o, "x [..., in], w [in, out], bias [1, out] F32, out and aux [..., out]");
    } else if (aux_t != NULL && ref_overlap(&out, &aux)) {
      rc = fail(o, "out and aux overlap");
    } else {
      for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < n; ++c) {
          double z = ref_get(&b, 0, c);
          for (int64_t i = 0; i < in; ++i) z += ref_get(&x, r, i) * ref_get(&w, i, c);
          if (aux_t != NULL) ref_set(&aux, r, c, z);
          ref_set(&out, r, c, ref_gelu((double)(float)z));
        }
      }
      rc = store(o, &out, "out") || (aux_t != NULL && store(o, &aux, "aux"));
    }
  }
  ref_release(&x); ref_release(&w); ref_release(&b); ref_release(&out); ref_release(&aux);
  return rc;
}

static int ref_forward_gelu(void *p, const LitniceTensor *x, const LitniceTensor *w,
                            const LitniceTensor *bias, const LitniceTensor *out) {
  return forward((RefOverlay *)p, x, w, bias, out, NULL);
}

static int ref_forward_gelu_aux(void *p, const LitniceTensor *x, const LitniceTensor *w,
                                const LitniceTensor *bias, const LitniceTensor *out,
                                const LitniceTensor *aux) {
  return forward((RefOverlay *)p, x, w, bias, out, aux);
}

/* dx = (dy w^T) * gelu'(aux), rounded once. */
static int ref_backward_input_dgelu(void *p, const LitniceTensor *dy_t, const LitniceTensor *w_t,
                                    const LitniceTensor *aux_t, const LitniceTensor *dx_t) {
  RefOverlay *o = (RefOverlay *)p;
  ++o->calls;
  HostTensor dy, w, aux, dx;
  memset(&dy, 0, sizeof dy); memset(&w, 0, sizeof w);
  memset(&aux, 0, sizeof aux); memset(&dx, 0, sizeof dx);
  int rc = fetch(o, dy_t, "dy", &dy) || fetch(o, w_t, "w", &w) || fetch(o, aux_t, "aux", &aux) ||
           fetch(o, dx_t, "dx", &dx);
  if (rc == 0) {
    const int64_t rows = ref_rows(&dy.t), n = ref_cols(&dy.t);
    const int64_t in = w.t.ndim == 2 ? w.t.dims[0] : -1;
    if (w.t.ndim != 2 || w.t.dims[1] != n || ref_rows(&dx.t) != rows || ref_cols(&dx.t) != in ||
        ref_rows(&aux.t) != rows || ref_cols(&aux.t) != in) {
      rc = fail(o, "dy [..., out], w [in, out], aux and dx [..., in]");
    } else {
      for (int64_t r = 0; r < rows; ++r) {
        for (int64_t i = 0; i < in; ++i) {
          double g = 0.0;
          for (int64_t c = 0; c < n; ++c) g += ref_get(&dy, r, c) * ref_get(&w, i, c);
          ref_set(&dx, r, i, g * ref_gelu_grad(ref_get(&aux, r, i)));
        }
      }
      rc = store(o, &dx, "dx");
    }
  }
  ref_release(&dy); ref_release(&w); ref_release(&aux); ref_release(&dx);
  return rc;
}

static const LitniceBackendApiV1 ops = {
    .last_error = ref_last_error,
    .fused_ops = ref_fused_ops,
    .linear_forward_gelu = ref_forward_gelu,
    .linear_forward_gelu_aux = ref_forward_gelu_aux,
    .linear_backward_input_dgelu = ref_backward_input_dgelu,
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
