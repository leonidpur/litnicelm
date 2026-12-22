# Forward hooks: an optional plugin that reads the residual stream

This is step 1 of the interpretability track, which runs: hooks, then logit
lens, then the "unknown" detector, then activation patching.
Interpretability is not an engine feature. It lives in optional shared
libraries, loaded the way tracking plugins are, and the model code does not
know about it. Training never loads a hook plugin.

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
- **First plugin.** `liblitnice_hooks_interp.so` (`src/hook_libs/interp/`)
  captures the residual stream into a hook-run directory (`hook_run.json`,
  `hook_run.f32`, `vocab.json`; §4).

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

**Guard.** `hooks_e2e` checks that point `n_layers`, put through `ln_f` and
`lm_head` in Python, gives the engine's logits over the whole vocabulary,
and that no two points are equal. If Transformer ever put a block's output
anywhere other than `temp_layer_hidden(l)`, this test would fail.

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

## 4. The interp plugin: residual capture

```
litnicelm infer_batch --config C --prompts_file P --out gen.txt --max_new 1 \
    --hooks build/liblitnice_hooks_interp.so --hooks_config capture.yaml
```

```yaml
# capture.yaml
out: /path/to/hook_run_dir      # required; must not exist, or be empty
layers: "all"                   # required: "0-8", "0,4,8", "all", "0,2-4"
positions: "0,3,-1"             # required: "all", or >= 0 absolute, < 0 from the end
logits_top_k: 10                # optional, default 10
max_bytes: 2GiB                 # optional, default 2GiB (bytes, or KiB / MiB / GiB)
```

- **`layers`.** Points `0..n_layers`, sorted and unique.
- **`positions`.** `all` captures every token of each prompt, so prompts
  of different lengths give different row counts. A list keeps its order
  and refuses duplicates.
- **Size first.** The host passes every prompt's token count in the context
  (`n_prompts`, `prompt_tokens`), so before the first prompt the plugin
  resolves each prompt's positions and computes the data size: rows × points
  × `d_model` × 4 bytes. It logs it in `interp.capture_start` ("expected data
  N bytes (R rows x P points x d_model D x 4)") and refuses a run over
  `max_bytes`, with both numbers. A position outside a prompt is refused at
  the same point, naming the prompt. Neither writes anything.
- **`--max_new 1` is required.** It gives one forward pass per prompt, and
  the plugin acts on pass 0 only.
- **Capture.** On pass 0, each point's captured positions are copied into
  a dedicated F32 device buffer through the gateway (`COPY`), one call per
  run of consecutive positions (`all` is one call per point); under
  bf16_mixed they are cast (`CAST`), an exact widening. One `TO_HOST` read
  follows per prompt. `create()` asks `supports()` for these ops first.
- **Top-k.** Computed from the runtime's F32 logits row (the prompt's last
  position). Probabilities are a softmax over the whole vocabulary, in
  double. Ties go to the lower id.
- **Precision.** Interpretability runs should use `precision: fp32`.
  Checkpoints hold FP32 weights, so FP32 captures are exact. bf16_mixed is
  supported and tested; its values are BF16 residuals widened to F32.

### Outputs: a hook-run directory (`litnicelm-hook-run-v2`)

Everything is written to `<out>.partial/` and renamed to `<out>` once the
run finishes. A run that fails leaves no `<out>`. A leftover `.partial` is
refused. Version 1 (`capture.f32` + `manifest.json`) is no longer written
and has no reader.

- **`hook_run.f32`:** little-endian float32 in C order, shape
  `[n_rows, n_points, d_model]`: one row per captured (prompt, position),
  prompts in order, written one prompt at a time.
- **`hook_run.json`:**
  - `format: "litnicelm-hook-run-v2"`;
  - `producer`: `kind: "hook_run_output"`, `plugin`, `plugin_path`,
    `plugin_sha256`, `command`, `options` (as given), `started` (UTC
    ISO-8601), `seconds`;
  - `data`: `file`, `dtype`, `byte_order`, `layout: "rows"`, `shape`,
    `bytes`; `vocab: "vocab.json"`; `points`; `positions` (as given);
  - `model`: `d_model`, `n_layers`, `vocab_size`, `position_encoding`,
    `precision`, `activation_dtype`;
  - `provenance`: `{path, sha256}` for `config`, `checkpoint`, `binary` and
    `backend_plugin` (null for the in-process CPU backend), and
    `prompts_file`;
  - `prompts[i]`: `index`, `n_tokens`, `ids`, `row_offset`, `n_rows`,
    `positions_abs` (one per row), `top_k_position` (the position the
    engine's top-k predicts from: the last), and
    `top_k: [{id, token, logit, prob}]`. Bytes `>= 0x7f` in tokens are
    written as `\u00XX`; `logit` and `prob` use `%.9g`.
- **`vocab.json`:** the token strings, index = id, escaped as above.

The offline logit lens ([LOGIT_LENS.md](LOGIT_LENS.md), `tools/interp/`) reads this directory.

### Limits (known)

- **Positions are global per run** (`all` or one list). To get per-prompt
  positions, use one prompt per prefix: positions then count from each
  prompt's end.
- **Read-only.** Overrides and activation patching need write access, which
  comes with the listener redesign. Step 4 (patching sweeps) will also need
  a binary override format, or a sweep mode that reads its vectors from a
  capture directory. Neither is built.
- **One pass per prompt.** The batch size is 1, and the interp plugin
  captures pass 0 only.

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
| `src/hook_libs/interp/` | the plugin: `interp_plugin.cpp`, `ResidualCapture`, `hook_spec`, `CaptureWriter`, events |
| `tests/hooks_e2e.sh`, `tests/capture_check.py`, `tests/fake_hooks_plugin.cpp`, `tests/hook_spec_test.cpp`, `tests/core_gateway_test.cpp` | tests |

## 6. Tests

- **`hook_spec`** (unit) covers the layer and position specs (`all`
  included), position resolution, the size plan over ragged prompts and
  `max_bytes` parsing.
- **`core_gateway_*`** (unit, CPU backend and cuBLAS plugin) covers each
  gateway op and each refusal; see [PLUGINS.md](PLUGINS.md).
- **`hooks_e2e_cpu`** (CPU, fp32), **`hooks_e2e_cuda_fp32`** and
  **`hooks_e2e_cuda_bf16_mixed`** are labelled `e2e`. Each trains a 2-layer
  character model in FP32 (learned positions, then rope), exports it, and
  runs:
  - **(b) and the guard.** Point `n_layers` at the last position, through
    `ln_f` and `lm_head` (Python, FP32 safetensors), matches every engine
    logit: within 1e-4·max|logit| in fp32, 2e-2 in bf16_mixed. No two
    captured points are equal.
  - **(e) Point 0** equals `wte[id]` (+ `wpe[pos]`): exact in fp32, within
    two BF16 roundings in bf16_mixed.
  - **Layout.** The v2 format: data size and row offsets, `vocab.json`
    against the top-k tokens, the producer block.
  - **`positions: all`** over ragged prompts (4 to 16 tokens) passes (b)
    and (e) at every row; the expected size is logged, and `max_bytes` at
    exactly that size passes.
  - **Determinism.** A capture run twice is byte-identical.
  - **No side effects.** The `infer_batch` text is the same with and without
    the plugin.
  - **Host call sequence,** with `liblitnice_hooks_fake.so`:
    - `infer --max_new 3` gives pass 0 over the full prompt, then
      S = 1 (kv_cache on) or the full window (off);
    - `infer_batch` gives the prompt index and the passes;
    - the context's plugin path and sha256 and the prompt lengths;
    - the output is unchanged;
    - through the gateway, an unknown op and a `COPY` into the residual are
      refused, and the run goes on.
  - **Refusals,** each with its message checked:
    - plugin: missing, no symbol, ABI 999;
    - flags: one of the pair alone, a missing options file, `--hooks` on
      `inspect` and `train`;
    - options: a duplicate or unknown key, a layer past `n_layers`;
    - run: `max_new` other than 1, a prompt over the context (`infer_batch`
      and `infer`), a non-empty `out`;
    - before the run: a position outside a prompt and data one byte over
      `max_bytes` (each leaves no `out` and no `.partial`), a `max_bytes`
      that is not a size;
    - errors mid-run: a fake plugin's error is reported;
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

  Capture time through the plugin is recorded for information only.
