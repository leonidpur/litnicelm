/* Copyright 2026 Leonid Purgalin
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * https://github.com/leonidpur/litnicelm */

/* A backend overlay (include/backend_plugin_api.h, "Overlays") in plain C11,
 * built from the installed plugin SDK alone, for tests/backend_overlay_e2e.sh.
 * It adds LITNICE_BACKEND_CAP_TEST_ENTRY to a backend: test_entry with
 * LITNICE_BACKEND_TEST_OP_SCALED_ADD (out = x + alpha * y, F32, host memory),
 * which the program calls only under model_algo.residual: test_fused. At
 * destroy it writes "test_entry calls N" to $LITNICE_TEST_OVERLAY_COUNT, if
 * set.
 *
 * OVERLAY_VARIANT builds the variants the tests need:
 *   0 the overlay
 *   1 the same, through the base's add; it also checks the base view: at
 *     create and on every call, base->api must be the base's own table
 *     (test_entry NULL, no LITNICE_BACKEND_CAP_TEST_ENTRY), never the
 *     composed one, and core entries called through it must work (an
 *     alloc / copy / free round trip at create)
 *   2 sets a base entry (softmax_rows)
 *   3 sets a bit the base has (LITNICE_BACKEND_CAP_TRAINING)
 *   4 an incomplete fused group (LITNICE_BACKEND_FUSED_LINEAR with
 *     linear_forward only; its training entries NULL over a training base)
 *   5 sets test_entry without its bit
 *   6 an incomplete group (LITNICE_BACKEND_CAP_EXEC_CONTEXT, one entry)
 *   7 abi_version 999                8 ops_struct_size too small
 *   9 refuses the CPU device         10 test_entry fails (planted)
 *   11 sets a base-only bit (LITNICE_BACKEND_CAP_NATIVE_HANDLE) */

#include "backend_plugin_api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef OVERLAY_VARIANT
#define OVERLAY_VARIANT 0
#endif

typedef struct Overlay {
  const LitniceBackendBase *base;
  unsigned long calls;
  char error[256];
} Overlay;

static int fail(Overlay *o, const char *message) {
  snprintf(o->error, sizeof o->error, "test overlay: %s", message);
  return 1;
}

/* Variant 1: NULL if base is the base's own table, else what is wrong. */
static const char *base_view_problem(const LitniceBackendBase *base) {
  uint32_t caps = 0;
  if (base->api->test_entry != NULL) {
    return "base view: base->api->test_entry is set (the composed table, not the base's)";
  }
  if (base->api->capabilities(base->instance, &caps) != 0 ||
      (caps & LITNICE_BACKEND_CAP_TEST_ENTRY) != 0u) {
    return "base view: the base reports LITNICE_BACKEND_CAP_TEST_ENTRY";
  }
  return NULL;
}

/* Variant 1: a core round trip through the base view: alloc, copy in, copy
 * out, free. */
static const char *base_round_trip(const LitniceBackendBase *base) {
  const float in[4] = {1.0f, -2.0f, 3.5f, 0.25f};
  float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  void *p = NULL;
  const LitniceBackendApiV1 *api = base->api;
  if (api->alloc(base->instance, sizeof in, 64u, &p) != 0 || p == NULL) {
    return "base view: alloc failed";
  }
  const int ok = api->copy_host2device(base->instance, p, in, sizeof in) == 0 &&
                 api->copy_device2host(base->instance, out, p, sizeof out) == 0 &&
                 memcmp(in, out, sizeof in) == 0;
  if (api->free(base->instance, p) != 0 || !ok) return "base view: core round trip failed";
  return NULL;
}

static void *overlay_create(uint32_t device, const LitniceBackendBase *base, char *err,
                            uint32_t err_len) {
  if (OVERLAY_VARIANT == 9 && device == LITNICE_DEVICE_CPU) {
    snprintf(err, err_len, "test overlay: gpu only");
    return NULL;
  }
  if (OVERLAY_VARIANT == 1) {
    const char *problem = base_view_problem(base);
    if (problem == NULL) problem = base_round_trip(base);
    if (problem != NULL) {
      snprintf(err, err_len, "test overlay: %s", problem);
      return NULL;
    }
  }
  Overlay *o = (Overlay *)calloc(1, sizeof(Overlay));
  if (o == NULL) {
    snprintf(err, err_len, "test overlay: out of memory");
    return NULL;
  }
  o->base = base;
  return o;
}

static void overlay_destroy(void *p) {
  Overlay *o = (Overlay *)p;
  const char *path = getenv("LITNICE_TEST_OVERLAY_COUNT");
  if (path != NULL && path[0] != '\0') {
    FILE *f = fopen(path, "w");
    if (f != NULL) {
      fprintf(f, "test_entry calls %lu\n", o->calls);
      fclose(f);
    }
  }
  free(o);
}

static const char *overlay_last_error(void *p) { return ((Overlay *)p)->error; }

static int overlay_capabilities(void *p, uint32_t *out) {
  (void)p;
  switch (OVERLAY_VARIANT) {
  case 3: *out = LITNICE_BACKEND_CAP_TRAINING; break;
  case 4: case 5: *out = 0u; break;
  case 6: *out = LITNICE_BACKEND_CAP_EXEC_CONTEXT; break;
  case 11: *out = LITNICE_BACKEND_CAP_NATIVE_HANDLE; break;
  default: *out = LITNICE_BACKEND_CAP_TEST_ENTRY; break;
  }
  return 0;
}

static int overlay_fused_ops(void *p, uint32_t *out) {
  (void)p;
  *out = OVERLAY_VARIANT == 4 ? LITNICE_BACKEND_FUSED_LINEAR : 0u;
  return 0;
}

/* Offset of element `linear` of t (row-major over its dims). */
static int64_t offset_of(const LitniceTensor *t, uint64_t linear) {
  int64_t off = 0;
  for (uint32_t axis = t->ndim; axis-- > 0;) {
    const uint64_t d = (uint64_t)t->dims[axis];
    off += (int64_t)(linear % d) * t->strides_bytes[axis];
    linear /= d;
  }
  return off;
}

static uint64_t numel(const LitniceTensor *t) {
  uint64_t n = 1;
  for (uint32_t axis = 0; axis < t->ndim; ++axis) n *= (uint64_t)t->dims[axis];
  return n;
}

static int overlay_test_entry(void *p, uint32_t op, const LitniceTensor *const *tensors,
                              uint32_t n_tensors, const float *scalars, uint32_t n_scalars) {
  Overlay *o = (Overlay *)p;
  ++o->calls;
  if (OVERLAY_VARIANT == 10) return fail(o, "planted failure");
  if (op != LITNICE_BACKEND_TEST_OP_SCALED_ADD || n_tensors != 3 || n_scalars != 1) {
    return fail(o, "only SCALED_ADD (3 tensors, 1 scalar)");
  }
  const LitniceTensor *x = tensors[0], *y = tensors[1], *out = tensors[2];
  for (uint32_t i = 0; i < 3; ++i) {
    if (tensors[i]->dtype_id != LITNICE_DTYPE_F32 || tensors[i]->device_id != LITNICE_DEVICE_CPU) {
      return fail(o, "SCALED_ADD: F32 host tensors only");
    }
  }
  const uint64_t n = numel(x);
  if (numel(y) != n || numel(out) != n) return fail(o, "SCALED_ADD: shapes differ");
  if (OVERLAY_VARIANT == 1) {
    const char *problem = base_view_problem(o->base);
    if (problem != NULL) return fail(o, problem);
  }
  if (OVERLAY_VARIANT == 1 && scalars[0] == 1.0f) {
    /* Through the base: its add on its instance. */
    if (o->base->api->add(o->base->instance, x, y, out) != 0) {
      return fail(o, o->base->api->last_error(o->base->instance));
    }
    return 0;
  }
  for (uint64_t i = 0; i < n; ++i) {
    float a, b;
    memcpy(&a, (const char *)x->ptr + offset_of(x, i), sizeof a);
    memcpy(&b, (const char *)y->ptr + offset_of(y, i), sizeof b);
    const float r = a + scalars[0] * b;
    memcpy((char *)out->ptr + offset_of(out, i), &r, sizeof r);
  }
  return 0;
}

/* For the refusal variants: never called. */
static int unused_softmax(void *p, const LitniceTensor *x, const LitniceTensor *out) {
  (void)x; (void)out;
  return fail((Overlay *)p, "unused");
}
static int unused_linear(void *p, const LitniceTensor *x, const LitniceTensor *w,
                         const LitniceTensor *b, uint32_t relu, const LitniceTensor *out) {
  (void)x; (void)w; (void)b; (void)relu; (void)out;
  return fail((Overlay *)p, "unused");
}
static int unused_iteration(void *p) { return fail((Overlay *)p, "unused"); }

static const LitniceBackendApiV1 ops = {
    .last_error = overlay_last_error,
    .capabilities = overlay_capabilities,
    .fused_ops = overlay_fused_ops,
    .test_entry = (OVERLAY_VARIANT == 4 || OVERLAY_VARIANT == 6 || OVERLAY_VARIANT == 11)
                      ? NULL
                      : overlay_test_entry,
    .softmax_rows = OVERLAY_VARIANT == 2 ? unused_softmax : NULL,
    .linear_forward = OVERLAY_VARIANT == 4 ? unused_linear : NULL,
    .start_exec_context_iteration = OVERLAY_VARIANT == 6 ? unused_iteration : NULL,
};

static const LitniceBackendOverlayV1 overlay = {
    .abi_version = OVERLAY_VARIANT == 7 ? 999u : LITNICE_BACKEND_ABI_VERSION,
    .struct_size = (uint32_t)sizeof(LitniceBackendOverlayV1),
    .create = overlay_create,
    .destroy = overlay_destroy,
    .ops = &ops,
    .ops_struct_size = OVERLAY_VARIANT == 8 ? 592u : (uint32_t)sizeof(LitniceBackendApiV1),
    .reserved = 0u,
};

const LitniceBackendOverlayV1 *litnice_backend_overlay_get_api(void) { return &overlay; }
