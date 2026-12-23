# Plugins and the core gateway

litnicelm loads three kinds of shared-library plugins:

| kind | ABI header | needs device work |
|---|---|---|
| backend ([below](#backend-plugins), experimental) | `include/backend_plugin_api.h` | is the device |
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

`hooks_e2e_*` runs the fake hooks plugin on CPU fp32, CUDA fp32 and CUDA
bf16_mixed, and has it probe the gateway from a real run.

## Backend plugins

A backend is the device: every tensor op of training and inference runs
through it. A backend plugin is a shared library that exports

```c
const LitniceBackendApiV1 *litnice_backend_get_api(void);
```

and is named by `backend.library` in the config. Its ABI is the C header
`include/backend_plugin_api.h` (in the SDK's `c_api` component). Dtype and
device values come from `include/litnice_types.h`, shared with the gateway.

**Status: experimental.** `LITNICE_BACKEND_ABI_VERSION` 1 is stable within
the version: a host and a backend built against the same version work
together. There is no promise across versions: a later version may change
the table, and the host refuses a backend of another version. Rebuild the
backend when the version changes.

**Rules** (the header has the full contract):

- Every op returns `int`, 0 on success. On failure it returns nonzero and
  `last_error(backend)` gives the message, which the host reports
  unchanged. A C++ exception must never leave a table function.
- Queries return through out-pointers. `create(device, err, err_len)` writes
  its reason into `err` when it returns NULL. The host tries the GPU, then
  the CPU.
- The table carries `abi_version` and `struct_size`. At load the host
  refuses another version, a `struct_size` below
  `LITNICE_BACKEND_API_V1_MIN_SIZE` (600, frozen), or a NULL entry that the
  table's bits require, and names the entry. Entries are only appended within
  version 1: the host reads only what `struct_size` covers and treats later
  entries as NULL, so a backend built against an older header keeps loading.
  Every appended entry belongs to an optional group with its own bit.
- Ops that copy data to the host return with the data there; ops on device
  memory may run asynchronously, in order. One host thread calls a backend.

**What a backend must implement.** The mandatory core is what inference
needs: the instance entries, memory and copies (`alloc`, `free`,
`copy_host2device`, `copy_device2host`, `copy`, `cast`, `fill`), `add`,
`add_bias_rowwise`, `add_bias_relu_rowwise_inplace`, `add_bias_gelu_rowwise`,
`mul_scalar`, `gemm_ranked_matrix_rhs`, `gemm_batched`, `gemm_batched_rhs_t`,
`layernorm_forward`, `embedding_lookup`, `softmax_rows`,
`scaled_causal_softmax_rows`, `apply_causal_mask_inplace`,
`rotary_embedding_inplace` and the four timing entries. Everything else is an
optional group, enabled by a bit. A bit is used only when a command or config
option asks for it (and that option is refused at setup, naming the bit, when
nothing loaded provides it); a set bit alone never selects anything.

| bit | use | entries | when clear |
|---|---|---|---|
| `LITNICE_BACKEND_CAP_TRAINING` | explicit: `train` | `add_inplace`, `sum_squares_f32`, `read_scalar_f32`, `relu`, `relu_backward`, `relu_backward_inplace`, `gelu_backward`, `row_sum`, `gemm_ranked_matrix_rhs_t`, `gemm_ranked_reduce_lhs_t`, `gemm_ranked_reduce_lhs_t_accumulate`, `gemm_batched_lhs_t`, `layernorm_backward`, `accumulate_embedding_grads`, `cross_entropy_mean`, `cross_entropy_mean_backward_inplace`, `backward_from_logits_targets`, `softmax_backward_rows`, `softmax_backward_causal_rows`, `adamw_step`, `gemm`, `transpose`, `add_bias_relu_rowwise`, and the training entries of the groups below | `train` is refused; `infer`, `infer_batch` and `inspect` run |
| `LITNICE_BACKEND_CAP_EXEC_CONTEXT` | explicit: `model_algo.attention: fused_inplace_multistream` | `start/finish_exec_context_iteration`, `start/finish_exec_context_group`, `gemm_batched_exec_context`, `gemm_batched_rhs_t_exec_context`, `scaled_causal_softmax_rows_exec_context` (training: `gemm_batched_lhs_t_exec_context`, `softmax_backward_causal_rows_exec_context`) | the `fused_inplace_multistream` attention is refused |
| `LITNICE_BACKEND_CAP_FILE_TO_DEVICE` | explicit | `read_file2device` | not called by the program's commands at present |
| fused: `LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT` | explicit: `model_algo.attention: cudnn_flash` (precision `bf16_mixed`; preset `max_fused`); an overlay may add it | `causal_attention_forward` (training: `causal_attention_backward`) | `model_algo.attention: cudnn_flash` and preset `max_fused` are refused |
| fused: `LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32` | explicit: `model_algo.attention: flash_f32` (precision `fp32`); an overlay may add it | `causal_attention_f32_forward` (training: `causal_attention_f32_backward`): the contracts of the BF16 pair with every tensor F32 | `model_algo.attention: flash_f32` is refused |
| fused: `LITNICE_BACKEND_FUSED_LINEAR` | explicit: `model_algo.projections: fused_linear`, `model_algo.ffn_linear: fused_linear` (presets `portable_fused`, `max_fused`); an overlay may add it | `linear_forward` (training: `linear_backward_params`, `linear_backward_params_accumulate`) | those options and presets are refused; with `gemm` (the default) linear layers run as `gemm_ranked_matrix_rhs` + the bias op |
| fused: `LITNICE_BACKEND_FUSED_LINEAR_GELU` | explicit: `model_algo.ffn_linear: fused_linear` with `model.activation: gelu_tanh` (and the presets with it); an overlay may add it | `linear_forward_gelu` (training: `linear_forward_gelu_aux`, `linear_backward_input_dgelu`) | that combination is refused; with `gemm` GELU layers run as `gemm_ranked_matrix_rhs` + `add_bias_gelu_rowwise` |
| `LITNICE_BACKEND_CAP_NATIVE_HANDLE` | base only | `native_handle`: the backend's native handles by kind (`LITNICE_NATIVE_HANDLE_CUDA_STREAM`, `_CUDA_DEVICE`), for overlays; the CUDA backend sets it | overlays get no native handles |
| `LITNICE_BACKEND_CAP_TEST_ENTRY` | explicit: test algos | `test_entry`: test ops by number (`LITNICE_BACKEND_TEST_OP_SCALED_ADD`), for testing explicit selection | the test algos are refused |

The precision bits (`LITNICE_BACKEND_PRECISION_F32`, `_BF16ACT`) say which
presets the backend runs: `fp32` needs F32, and `bf16_mixed` needs BF16ACT.

**Overlays.** An overlay is a shared library that adds optional groups to a
backend without replacing it. It exports

```c
const LitniceBackendOverlayV1 *litnice_backend_overlay_get_api(void);
```

and is listed, in order, in `backend.overlays` next to `backend.library`:

```yaml
backend:
  library: "/path/liblitnice_backend_cuda.so"
  overlays: ["/path/libmy_overlay.so"]
```

Its `create(device, base, err, err_len)` gets a `LitniceBackendBase`: the
base's own table as loaded (never one with overlay entries) and its instance, which the overlay may call (for example its
`alloc`, or `native_handle` for its CUDA stream, to queue work in order with
the base). Its `ops` table uses the backend table's layout; the host reads
from it `last_error` (required), `capabilities`, `fused_ops`, and the entries
of the groups whose bits the overlay sets. Composition is additive only. The
host refuses, at load and naming the entry or bit and the library:

- an entry the base provides, a bit the base sets, or a bit an earlier
  overlay sets: an overlay never replaces anything;
- the base-only `CAP_NATIVE_HANDLE`;
- an entry outside the overlay's groups, or a NULL entry its bits require;
- `precision_variants`, `create` or `destroy` in `ops`, another ABI
  version, `struct_size` below `LITNICE_BACKEND_OVERLAY_V1_MIN_SIZE`,
  `ops_struct_size` below `LITNICE_BACKEND_API_V1_MIN_SIZE`, or a library in
  the wrong role (a backend in `backend.overlays`, an overlay as
  `backend.library`).

An overlay's entry receives the overlay's own instance. Its failures are
reported as `backend <library> (overlay N): <last_error>`. The load log line
`Backend composition:` and `inspect` show what each overlay adds. Overlays
are destroyed in reverse order, before the base. A feature an overlay adds is
used only when the option that selects it is set.

**Building one.** Link only the SDK's C API:

```cmake
find_package(LitnicelmPluginSDK REQUIRED COMPONENTS c_api)
add_library(my_backend SHARED my_backend.c)
target_link_libraries(my_backend PRIVATE Litnicelm::plugin_c_api)
```

The in-tree backends (CPU, OpenBLAS, CUDA) export the same table through a
C++ adapter (`src/model/backend/backend_c_adapter.hpp`) and still build from
the program's sources. The C API alone is the out-of-tree contract.

**The example and its test.** `tests/plugin_sdk/stub_backend.c` is a
complete backend in plain C11: host memory, F32, naive loops, the mandatory
core and nothing else. The `plugin_sdk` test builds it from the installed SDK
with `-Wall -Wextra -Werror -pedantic` and runs `tests/backend_stub_e2e.sh`.
That test trains a small model on the CPU backend. For learned and rope
positions, ReLU and GELU, and with and without the KV cache, it then runs
`infer_batch` on the CPU backend and on the stub. It checks that every pass's
logits agree within 1e-4 (max abs diff) with the same argmax token, and that
the generated text is identical. With the stub, `train` and `bf16_mixed` must
be refused. Six broken builds of the stub are then refused at load, each with
its message: wrong ABI version, short `struct_size`, a NULL core entry, a
fused bit or the training bit with NULL entries, and a failing op whose
`last_error` reaches the program's message. `backend_abi_layout`
(`tests/backend_abi_layout_test.cpp`) pins the table's size and every entry's
offset at compile time. It also checks each built plugin's table and that a
failing op returns an error code with its message. Two more stub builds pin
`LITNICE_BACKEND_API_V1_MIN_SIZE`: a 600-byte table loads, and one that sets
a bit whose entry lies past its `struct_size` is refused.

`tests/plugin_sdk/overlay.c` is an overlay in plain C11 that adds
`CAP_TEST_ENTRY`; the `plugin_sdk` test builds it and its broken variants and
runs `tests/backend_overlay_e2e.sh` over the CPU backend. With
`model_algo.residual: test_fused` (a test-only option, accepted in builds
with `-DLITNICELM_TEST_ALGOS=ON`, the default), the layer residuals run
through the overlay's `test_entry`. The test checks that `infer_batch` logits
and text, and training losses and checkpoint bytes, are identical to the
default residual. It also checks that the option without an overlay is
refused naming the bit, that the overlay loaded without the option is never
called, and that every refusal above has its message. One overlay build
checks, at create and on every call, that its base view is the base's own
table and that core entries called through it work. In builds without
`LITNICELM_TEST_ALGOS`, the checks that need `test_fused` print `[SKIP]` and
the rest still run.

`tests/plugin_sdk/flash_f32_ref_overlay.c` adds
`FUSED_CAUSAL_ATTENTION_F32` over the CPU backend with naive host math;
`tests/flash_f32_e2e.sh` (also run by `plugin_sdk`) checks
`model_algo.attention: flash_f32` through it against `unfused`: logits within
1e-4 with the same argmax and text (with and without the KV cache), epoch
losses within 1e-3 over two epochs of training, the refusals without the bit
and under `bf16_mixed`, and that the overlay is never called when `flash_f32`
is not selected.

## Building plugins out of tree

`cmake --install` installs a plugin SDK: the ABI headers, the litnicelm host
built at the same commit, and a CMake package.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
cmake --install build --component plugin_sdk --prefix /opt/litnicelm-sdk
```

| path under the prefix | what |
|---|---|
| `include/litnicelm/c_api/` | the C ABI: `backend_plugin_api.h`, `hooks_plugin_api.h`, `litnice_core_gateway.h`, `litnice_types.h`, `tracking_plugin_api.h`, `litnicelm_utils/tensor_view_struct.h`, `litnicelm_utils/plugin_log_c.h` |
| `include/litnicelm/utils/` | the C++ `litnicelm_utils` headers |
| `lib/litnicelm/` | `litnicelm`, `liblitnicelm_utils.so`, the journal sink, the backend plugins built |
| `lib/cmake/LitnicelmPluginSDK/` | `find_package(LitnicelmPluginSDK)` |

Headers are listed one by one in `cmake/plugin_sdk.cmake`. A new
`litnicelm_utils` header fails the configure step until it is placed in the
C API list or the C++ list.

The package has two components:

- **`c_api`** (the default) gives **`Litnicelm::plugin_c_api`**, the C headers
  only. A plugin built against it depends on the ABI versions and nothing
  else, so it keeps working across public commits while those versions are
  unchanged. It logs through `litnicelm_log()` (`plugin_log_c.h`), which the
  host process exports: the plugin calls it without linking anything.
- **`utils`** gives **`Litnicelm::utils`**, `liblitnicelm_utils.so` and its C++
  headers, as the in-tree backend and test plugins use them. Its ABI is C++ and has no version,
  so **rebuild against each public commit**.

```cmake
find_package(LitnicelmPluginSDK REQUIRED COMPONENTS c_api)
add_library(my_hooks SHARED my_hooks.cpp)
target_link_libraries(my_hooks PRIVATE Litnicelm::plugin_c_api)
```

The package sets `LITNICELM_HOOKS_ABI_VERSION`,
`LITNICELM_CORE_GATEWAY_ABI_VERSION`, `LITNICELM_TRACKING_ABI_VERSION`,
`LITNICELM_BACKEND_ABI_VERSION` (read from the headers), `LITNICELM_SDK_COMMIT` and `LITNICELM_SDK_DIRTY`
(taken at install time), `LITNICELM_EXECUTABLE` and `LITNICELM_RUNTIME_DIR`.
The installed host finds its libraries through `$ORIGIN`. Pass
`$LITNICELM_RUNTIME_DIR/liblitnice_backend_cpu.so` as `backend.library` to run
it on the CPU.

**Compatibility.** The host refuses a plugin whose `abi_version` differs from
its own before calling it (`ABI mismatch in <plugin> (expected N, got M)`).
Rebuild when an ABI version changes, when `plugin_log_c.h` changes, or for
another libstdc++ or CUDA major version.

The `plugin_sdk` test (`tests/plugin_sdk_test.sh`) checks that the SDK is
complete. It installs the SDK to a temporary prefix and checks that the C API
directory holds exactly the C headers and that they compile as C99 and as C++.
It then builds copies of the fake hooks plugins (`plugin_c_api`) and the fake
log plugin (`utils`) with `find_package` alone, and runs `hooks_e2e.sh` with
the installed host and the SDK-built fakes. It also builds the C11 stub
backend (`tests/plugin_sdk/stub_backend.c`) and runs `backend_stub_e2e.sh`
([Backend plugins](#backend-plugins)).
