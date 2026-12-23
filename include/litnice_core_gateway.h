// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm
#pragma once

// The core's one gateway to its backend for plugins (docs/PLUGINS.md). Every
// plugin type that needs device work takes a `const LitniceCoreGatewayV1 *`
// in its create(); there are no per-plugin-type service tables.
//
// invoke() runs one op on the loaded backend (the CPU backend or a backend
// plugin), the same call on every backend: there are no fallbacks. Every
// call is checked first (op known, argument counts, dtypes, devices, shapes,
// sizes); a bad call, or an error from the backend's own op, returns nonzero
// with a NUL-terminated message in err (at most err_len bytes) naming the
// op, the dtypes and the backend. Nothing throws across the ABI.
//
// Memory from ALLOC belongs to the gateway instance (one per loaded plugin):
// FREE returns it early, and whatever is left is freed when the plugin is
// unloaded. COPY and CAST write only into such memory, so tensors the core
// hands a plugin are read-only.
//
// Versioning: an op is added as a new id (never removed or renumbered) with
// no version change; a plugin asks supports() before relying on it. A change
// to a struct layout or a function signature is a new ...V2 struct.

#include <stdint.h>

#include "litnice_types.h"
#include "litnicelm_utils/tensor_view_struct.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LITNICE_CORE_GATEWAY_ABI_VERSION 1u

// Op ids. 0 is invalid. Arguments: n_in / n_out tensors, n_params params.
enum {
  // out[0] <- a new contiguous backend tensor. The caller sets out[0].dtype_id,
  // ndim and dims, with ptr NULL; the gateway sets ptr, device_id and
  // strides_bytes. n_in 0, n_out 1.
  LITNICE_OP_ALLOC = 1,
  // Frees in[0], a tensor from ALLOC (its ptr must be the one ALLOC gave).
  // n_in 1, n_out 0.
  LITNICE_OP_FREE = 2,
  // out[0] <- in[0], same dtype and shape, both on the backend's device.
  // n_in 1, n_out 1.
  LITNICE_OP_COPY = 3,
  // out[0] <- in[0] converted F32 -> BF16 or BF16 -> F32, same shape, both on
  // the backend's device. n_in 1, n_out 1.
  LITNICE_OP_CAST = 4,
  // out[0] (device CPU, contiguous) <- in[0] (backend device, contiguous),
  // same dtype and shape; the byte count is dims x dtype size. n_in 1, n_out 1.
  LITNICE_OP_TO_HOST = 5,
};

// A typed scalar argument, for ops that need one (none in version 1: the
// tensors carry every argument, and params must be empty).
enum {
  LITNICE_PARAM_I64 = 1,
  LITNICE_PARAM_F64 = 2,
  LITNICE_PARAM_PTR = 3,
};
typedef struct LitniceGatewayParam {
  uint32_t key;  // an op-specific id
  uint32_t type; // a LITNICE_PARAM_* value
  union {
    int64_t i64;
    double f64;
    const void *ptr;
  } value;
} LitniceGatewayParam;

typedef struct LitniceCoreGatewayV1 {
  uint32_t abi_version; // LITNICE_CORE_GATEWAY_ABI_VERSION
  void *ctx;
  int (*invoke)(void *ctx, uint32_t op, const TensorViewStruct *in, uint32_t n_in,
                TensorViewStruct *out, uint32_t n_out,
                const LitniceGatewayParam *params, uint32_t n_params, char *err,
                uint32_t err_len);
  // 1 when invoke() accepts op from in_dtype to out_dtype (LITNICE_DTYPE_*; the
  // same dtype twice for ALLOC, FREE, COPY and TO_HOST); else 0, with the
  // reason in err. An unknown op gives 0.
  int (*supports)(void *ctx, uint32_t op, uint32_t in_dtype, uint32_t out_dtype,
                  char *err, uint32_t err_len);
} LitniceCoreGatewayV1;

#ifdef __cplusplus
}
#endif
