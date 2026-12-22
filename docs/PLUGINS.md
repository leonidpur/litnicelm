# Plugins and the core gateway

litnicelm loads three kinds of shared-library plugins:

| kind | ABI header | needs device work |
|---|---|---|
| backend | `src/model/backend/backend_plugin_api.hpp` | is the device |
| experiment tracking | `include/tracking_plugin_api.h` | no |
| forward hooks ([HOOKS.md](HOOKS.md)) | `include/hooks_plugin_api.h` | yes, through the gateway |

A plugin that needs device work gets **one generic gateway** to the core's
backend, `LitniceCoreGatewayV1` (`include/litnice_core_gateway.h`). There is
no per-plugin-type service table. Any future plugin type that needs device
work takes the same `const LitniceCoreGatewayV1 *` in its `create()`.
Tracking plugins need no device work and do not take it.

## The gateway

```c
typedef struct LitniceCoreGatewayV1 {
  uint32_t abi_version;   // LITNICE_CORE_GATEWAY_ABI_VERSION (1)
  void *ctx;
  int (*invoke)(void *ctx, uint32_t op,
                const TensorViewStruct *in, uint32_t n_in,
                TensorViewStruct *out, uint32_t n_out,
                const LitniceGatewayParam *params, uint32_t n_params,
                char *err, uint32_t err_len);
  int (*supports)(void *ctx, uint32_t op, uint32_t in_dtype,
                  uint32_t out_dtype, char *err, uint32_t err_len);
} LitniceCoreGatewayV1;
```

| op | in / out | what |
|---|---|---|
| `ALLOC` = 1 | 0 / 1 | a new contiguous backend tensor; the caller sets `out[0]`'s dtype, ndim and dims, with ptr NULL |
| `FREE` = 2 | 1 / 0 | frees a tensor from `ALLOC` |
| `COPY` = 3 | 1 / 1 | same dtype and shape, both on the backend's device |
| `CAST` = 4 | 1 / 1 | F32 → BF16 or BF16 → F32, same shape |
| `TO_HOST` = 5 | 1 / 1 | `out[0]` is a contiguous CPU tensor of the same dtype and shape |

- **Arguments.** The tensor descriptions carry every argument of the
  version-1 ops; `params` must be empty. The typed `params` list
  (`{key, type, value}`) is there for later ops that take a scalar.
- **One path for every backend.** The core side, `CoreGateway`
  (`src/plugin_support/`), maps each op onto the loaded backend's own call:
  `Arena` (`alloc`/`free`), `Ops::copy`, `Ops::cast` and
  `DeviceBackend::copy_device2host`. There are no fallbacks and no
  host-side shortcuts, so a plugin has no device-specific code.
- **Checks.** Every call is checked before it runs: the op is known, the
  tensor counts match, the descriptors are sane (rank, dims, dtype, size),
  the devices are right, the shapes and dtypes fit the op. A bad call gets a
  nonzero return and a message; nothing crashes and nothing throws across
  the ABI.
- **Writes go only to the plugin's own memory.** The destination of `COPY`
  and `CAST` must lie inside one live `ALLOC`. Tensors the core hands a
  plugin (such as the residual stream) are therefore read-only.
- **Backend errors.** If the backend's own op fails, `invoke()` returns its
  message, naming the op, the dtypes and the backend:
  `gateway: CAST f32->bf16 failed on backend <library>: <reason>`.
- **`supports(op, in_dtype, out_dtype)`** is 1 when `invoke()` accepts that
  op and dtype pair, so a plugin can refuse early. It reflects what the ops
  accept, not the precision presets: the CPU backend casts F32↔BF16 like the
  CUDA one. Whether a run may use bf16_mixed is `PrecisionPolicy`'s
  decision, made before any plugin loads.
- **Ownership.** There is one gateway per loaded plugin. It owns that
  plugin's allocations, and frees any that are left after the plugin's
  `destroy()`, before the library is unloaded.

## Versioning

- **Adding an op** means a new enum value, one row in the op table and one
  dispatcher case. There is no ABI version change. Old plugins are not
  affected, and new plugins ask `supports()` before relying on it. Ops are
  never removed or renumbered.
- **Changing a struct layout or a function signature** means a new `...V2`
  struct and version 2. The core may serve both.

## Tests

`core_gateway_litnice_backend_cpu` and `core_gateway_litnice_backend_cublas_plugin`
(`tests/core_gateway_test.cpp`) cover:

- each op on success, including a CPU-backend BF16↔F32 cast;
- each refusal with its message: unknown op, wrong tensor counts, params on
  a version-1 op, null pointers, bad rank, dims, dtype or reserved field, an
  oversized `ALLOC`, a shape or dtype mismatch, `CAST` F32 → I32, a write
  outside gateway memory, the wrong device, a strided `TO_HOST`, and a
  foreign or double `FREE`;
- a backend error coming back through `invoke()`, injected with a test
  backend observer;
- the gateway freeing allocations a plugin left.

`hooks_e2e_*` runs the same interp plugin binary on CPU fp32, CUDA fp32 and
CUDA bf16_mixed, and has the fake plugin probe the gateway from a real run.
