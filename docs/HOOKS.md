# Forward hooks: an optional plugin that reads the residual stream

Interpretability is not an engine feature. It lives in optional shared
libraries, loaded the way tracking plugins are, and the model code does not
know about it. Training never loads a hook plugin.

Analysis plugins built on these hooks (residual capture, the logit lens) are
developed separately: see [ANALYSIS_PLUGINS.md](ANALYSIS_PLUGINS.md).

## Summary

- **Core footprint.** Nothing under `src/model/algo/` (Transformer, layers,
  attention, FFN, output heads) changes, and neither do the observers or
  `next_token_logits`. The core adds four pieces:
  - the C ABI `include/hooks_plugin_api.h`;
  - the plugin's only way to the backend, the generic core gateway
    (`include/litnice_core_gateway.h`, `CoreGateway`; see
    [PLUGINS.md](PLUGINS.md));
  - an adapter, `HookPluginHost` (`src/hooks/`), which implements the
    existing `ITrainingObserver`;
  - a decorator, `HookedNextTokenLogits`, which implements the existing
    `INextTokenLogits`.
- **One attach point.** `InferRuntime` builds the host only when `--hooks`
  is given, and attaches it with `model->set_observer(host)`.
- **CLI.** `infer` and `infer_batch` accept `--hooks <plugin.so>
  --hooks_config <file.yaml>` (both or neither). There is no subcommand.
- **Read-only in v1.** Plugins see the residual stream as `const`. Overrides
  and patching come later, with the listener redesign.

## 1. Where the residual stream comes from

`HookPluginHost` is the model's observer during inference:

- **Point 0** comes from `init_tensors_xy_ready(X, …)`. That is X after the
  token embedding and `apply_to_input`:
  - learned positions: `wte[id] + wpe[pos]`;
  - rope: `wte[id]`, because rope acts inside attention.
- **Point l+1** comes from `on_layer_end(l)`. The host reads
  `tensor_store.temp_layer_hidden(l, B, S)`, the per-layer buffer
  `Transformer::forward` hands block `l` as its output (each layer has its
  own; it is not shared). B and S come from X at point 0.
- **Every point comes before the final LayerNorm.**

**Observer composition.** Inference has no other observer today, so the
host is attached directly with `set_observer`. If inference ever gains
another observer, compose the two (e.g. through a small fan-out like
`TrainingSessionController`'s) instead of replacing one with the other.

**Why the host is safe:**
- **Hooks off is unchanged.** Without `--hooks`, the model keeps its null
  observer: the same calls as on main.
- **Training cannot use it.** Training never builds an `InferRuntime`,
  `HookPluginHost` can only be constructed from one, and the CLI refuses
  `--hooks` on every other command.

## 2. Passes, ids and logits: from the runtime

`InferRuntime::next_token_logits()` returns a fresh next-token source per
prompt. With hooks, it wraps that source in `HookedNextTokenLogits`, which
brackets every forward pass:

```
on_pass_begin(prompt_index, pass, ids)   ids: the whole sequence so far (host)
  after_residual(point 0 .. n_layers, x)  x: [B, S, D] device, read-only
on_pass_end(logits)                       the F32 next-token row the runtime holds
```

- **Pass 0** is the full-prompt forward, at positions `0..n_ids-1`. A fresh
  source always runs it from position 0, with or without the KV cache.
- **Passes > 0** are the later steps of the same prompt: a KV-cached decode
  step (S = 1) or a full window (kv_cache false). The ABI gives the pass
  index, not `first_position`. Only `KvCacheLogits` knows the position, and
  exposing it would change `INextTokenLogits`.
- **Long prompts.** On pass 0, a prompt longer than the trained context
  (`min(max_seq_len, train_seq_len)`) is refused, naming the prompt. Without
  hooks, `infer_batch` keeps the last N tokens; with hooks, positions must
  mean the same in every prompt.
- **Finishing.** `run_infer_mode` and `run_infer_batch_mode` call
  `rt.finish_hooks()` once the run completes. After an error the plugin is
  destroyed without `finish`.

## 3. The C ABI (`include/hooks_plugin_api.h`)

The plugin exports `litnice_hooks_get_api()`, which returns a
`HooksPluginApiV2` with `abi_version` `LITNICE_HOOKS_ABI_VERSION` (2). The
functions are `create`, `on_pass_begin`, `after_residual`, `on_pass_end`,
`finish` and `destroy`.

- **Conventions.** Tensors cross the boundary as `TensorViewStruct`. Each
  function returns 0 on success, or nonzero with a message. Nothing throws
  across the ABI.
- **`HooksContextV2`** holds read-only facts; the plugin never sees `Config`:
  - model: `d_model`, `n_layers`, `vocab_size`, the trained context, the
    activation dtype, `precision`, `position_encoding`;
  - run: `command`, `max_new`, `kv_cache`, `prompts_file`, `work_root`;
  - provenance: `{path, sha256}` of the config, checkpoint, `litnicelm`
    binary, backend plugin and the hooks plugin itself (`plugin_path`,
    `plugin_sha256`, new in version 2), hashed with `checkpoint_files::sha256()`;
  - the vocabulary as token strings.
- **The core gateway.** `create()` gets a `const LitniceCoreGatewayV1 *`
  ([PLUGINS.md](PLUGINS.md)): ops `ALLOC`, `FREE`, `COPY`, `CAST` (F32↔BF16)
  and `TO_HOST` through one checked `invoke()`, run on the loaded backend's
  own ops. A plugin holds no backend or CUDA code, and the same calls run on
  every backend. The gateway lets a plugin write only memory it allocated, so
  the residual it is handed is read-only by enforcement, not by convention.
- **Options.** The core reads `--hooks_config` with the existing flat YAML
  reader (`parse_yaml_file_flat`) and passes every entry as a string pair, so
  the plugin needs no YAML parser. The core refuses a duplicate key. The
  plugin refuses keys it does not know.
- **Load errors** each name the library: a file not found, a `dlopen`
  failure, a missing symbol, an ABI mismatch ("expected 2, got N"; version 1 plugins are not served), or an
  incomplete table. A plugin's own errors surface as
  `hooks plugin <name>: <message>`.

## 4. Limits (known)

- **Read-only.** Plugins cannot change the residual stream. Overrides and
  activation patching need write access, which comes with the listener
  redesign.
- **One forward pass at a time.** The batch size is 1: each prompt runs on
  its own.

## 5. Files

| File | What |
|---|---|
| `include/hooks_plugin_api.h` | the C ABI |
| `src/hooks/hook_plugin_options.hpp` | `HookPluginOptions` (library, config file, command, run facts) |
| `include/litnice_core_gateway.h`, `src/plugin_support/core_gateway.{hpp,cpp}` | the generic core gateway ([PLUGINS.md](PLUGINS.md)) |
| `src/hooks/hook_plugin_host.{hpp,cpp}` | `HookPluginHost : ITrainingObserver`: loading, context, the gateway, the stream |
| `src/hooks/hooked_next_token_logits.{hpp,cpp}` | `HookedNextTokenLogits : INextTokenLogits`: the pass bracket, the long-prompt refusal |
| `src/model/infer_runtime.{hpp,cpp}` | host member and attach, `next_token_logits()`, `finish_hooks()` |
| `src/model/inference.cpp`, `include/inference.hpp` | hook options for `infer` and `infer_batch`; `rt.next_token_logits()` |
| `include/types.hpp`, `src/utils/cli_parser.cpp`, `command_executor.cpp` | `--hooks`, `--hooks_config` |
| `tests/hooks_e2e.sh`, `tests/fake_hooks_plugin.cpp`, `tests/hooks_dump_check.py`, `tests/core_gateway_test.cpp` | tests |

## 6. Tests

- **`core_gateway_*`** (unit, CPU backend and cuBLAS plugin) covers each
  gateway op and each refusal; see [PLUGINS.md](PLUGINS.md).
- **`hooks_e2e_cpu`** (CPU, fp32), **`hooks_e2e_cuda_fp32`** and
  **`hooks_e2e_cuda_bf16_mixed`** are labelled `e2e`. Each trains a 2-layer
  character model in FP32 (learned positions), exports it, and runs the host
  with the recording fake plugin, `liblitnice_hooks_fake.so`:
  - **Call sequence.**
    - `infer --max_new 3` gives pass 0 over the full prompt, then
      S = 1 (kv_cache on) or the full window (off);
    - `infer_batch` gives the prompt index and the passes;
    - the context's plugin path and sha256 and the prompt lengths.
  - **What the plugin is handed** (`tests/hooks_dump_check.py`, against the
    export). With its `dump` option the fake copies the last position of
    point 0 and point n_layers to the host through the gateway (`TO_HOST`):
    point 0 = `wte[id] + wpe[pos]`, and point n_layers through `ln_f` and
    `lm_head` gives the `on_pass_end` logits over the whole vocabulary (fp32:
    point 0 exact, logits within 1e-4; bf16_mixed: two BF16 roundings, 2e-2),
    for every `infer_batch` prompt pass and every KV-cached `infer` decode pass.
  - **No side effects.** The `infer` and `infer_batch` text is the same with
    and without the plugin.
  - **The gateway from a real run.** An unknown op and a `COPY` into the
    residual are refused, and the run goes on.
  - **Refusals,** each with its message checked:
    - plugin: missing, no symbol, ABI 999;
    - flags: one of the pair alone, a missing options file, `--hooks` on
      `inspect` and `train`;
    - options: a duplicate key (the core), a key the plugin refuses in
      `create()`;
    - run: a prompt over the context (`infer_batch` and `infer`);
    - errors mid-run: a plugin's error is reported;
    - a plugin refused after `dlopen` (a failing `create()`, an ABI
      mismatch) is unloaded before the error is reported.
- **(a) Hooks off, byte-identical.**
  `${LITNICELM_WORK_ROOT}/hooks/hooks_off.sh <build> <out>` runs `infer` and
  `infer_batch` with a pristine `a8a3bf9` build and with the branch build,
  then compares them with `diff -r`. Cases:
  - tiny learned/rope fixtures and tsfull;
  - CPU fp32, and CUDA fp32 and bf16_mixed;
  - `kv_cache` true and false.

## 7. Speed check

- **Training:** `python3 -m vs_bench.gate --baseline <same-day a8a3bf9
  results>` at a locked 1500 MHz. It fails on a drop of more than 0.5% in
  median all-in throughput.
- **Inference:**
  `${LITNICELM_WORK_ROOT}/hooks/plugin/speed/infer_speed.py` holds
  `LockedGpuClock(1500)` and runs `infer_batch` on tsfull (32 prompts × 128
  tokens).
  - Cells: kv_cache on/off × fp32/bf16_mixed, 5 repeats each, alternating
    the `a8a3bf9` build and the branch build.
  - Metric: `new_tokens_per_s`.
