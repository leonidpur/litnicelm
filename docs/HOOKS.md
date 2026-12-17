# Forward hooks: read and overwrite the residual stream

This is step 1 of the interpretability track, which runs: hooks, then logit
lens, then the "unknown" detector, then activation patching. It covers
`litnicelm capture` and the `IForwardHooks` interface beneath it. Training
never uses hooks.

## Summary

- **Hook points.** `Transformer::forward` calls
  `hooks_->after_residual(point, X)` at each point when hooks are set:
  - point 0 is after the token embedding and `apply_to_input`;
  - point `l+1` is after block `l`;
  - every point comes before the final LayerNorm.

  When `hooks_ == nullptr` (the default) the only cost is one pointer compare
  per point.
- **`ResidualHooks`** implements `IForwardHooks`. It does two things:
  - **Capture:** it copies chosen layers × positions into a dedicated FP32
    device buffer, casting under bf16_mixed. There is one device-to-host read
    after the forward pass.
  - **Override:** it writes FP32 vectors, cast to the activation dtype, into
    the stream after that point's capture.
- **Scope:** full-prompt forward only. With hooks set, `forward()` refuses
  `first_position != 0` (KV-cache decode steps). `set_forward_hooks()` is
  refused on a model built with a gradient store (training). The Trainer, the
  KV-cache path, the backends and the plugin ABI are unchanged.
- **Interface changes:**
  - `Transformer::set_forward_hooks(IForwardHooks *)` is new.
  - `Command` gains `Target::CAPTURE` and the `capture_*` fields.
  - There is a new CLI subcommand, `capture`.
  - There are no config keys.

## 1. Hook points

```cpp
// src/model/algo/i_forward_hooks.hpp
class IForwardHooks {
public:
  virtual ~IForwardHooks() = default;
  // x: [B, S, D] in the activation dtype, writable; valid only during the call.
  virtual void after_residual(int point, TensorView &x) = 0;
};
```

What point 0 holds depends on the position encoding:
- learned positions: `wte[id] + wpe[pos]`;
- rope: `wte[id]` (rope acts inside attention).

Hooks never keep a pointer into the stream. Layers share work memory, so a
hook copies what it needs while it is called.

`ITrainingObserver::on_layer_end` is not reused, for three reasons. It
carries no tensor. It is a training-side interface. The observer is never
null, so it cannot give the "nullptr = off" contract.

## 2. ResidualHooks

`src/model/interp/residual_hooks.{hpp,cpp}`, `final : IForwardHooks`.

- **Buffers.** Two `Arena`s per run, outside the model's layouts:
  - capture: F32 `[n_points × n_positions, D]`;
  - override: F32 `[max overrides of any prompt, D]`.
- **`begin_prompt(seq_len, overrides)`** runs before each forward pass:
  - It resolves the positions. A negative position `p` means `seq_len + p`.
    Any position outside `[0, seq_len)` is refused, naming the prompt.
  - It uploads that prompt's override vectors in one host-to-device copy.
  - It builds a per-point list of (stream row, buffer slot) pairs, so
    `after_residual` does no parsing and no allocation.
  - It refuses two overrides on the same (point, resolved position).
- **`after_residual(p, x)`** does two things, in this order:
  1. **Capture.** For each requested position, `ops.copy` the row into its
     capture slot. Under bf16_mixed it uses `ops.cast` BF16 to F32, which is
     an exact widening.
  2. **Override.** `ops.copy`, or `ops.cast` F32 to BF16, from the override
     slot into the row.

  The capture always shows the model's own value at that point. Nothing is
  read to the host here.
- **`read_capture()`** runs after the forward pass. It does one
  device-to-host copy to a host `[n_points, n_positions, D]` vector.
- **Batch size.** Only `B = 1` (the inference layout). Anything else fails a
  contract check.

## 3. `litnicelm capture`

```
litnicelm capture --config C --prompts_file IN --layers SPEC --positions SPEC
    --out DIR [--checkpoint P] [--override_file F] [--logits_top_k K]
```

- **`--layers`:** `0-8`, `0,4,8`, `all` (`0..n_layers`), or a mix such as
  `0,2-4`. The list is sorted and unique, each value in `[0, n_layers]`.
- **`--positions`:** a comma list. Absolute positions are `>= 0`; negative
  positions count from the end, so `-1` is the last token. The order is kept
  and duplicates are refused. Positions are global for the run (see
  Limits).
- **`--checkpoint`:** default `checkpoint.best`, as in `export`.
- **`--logits_top_k`:** default 10. It is named differently from the sampling
  `top_k`. If K is at least the vocabulary size, every logit is recorded.
- **Prompts:** one per line, escaped as in `infer_batch` (`\n \r \t \\`). An
  empty prompt becomes `[0]`, as in `infer`.
- **Prompt over the trained context** (`min(max_seq_len, train_seq_len)`):
  refused, naming the prompt index and length. The prompt is not windowed, so
  that positions mean the same for every prompt.
- **Precision:** interpretability runs should use `precision: fp32`.
  Checkpoints hold FP32 weights, so FP32 captures are exact. bf16_mixed is
  supported and tested.

The final-position logits come from `FullWindowLogits`, which is the same
FP32 `infer.logits` read that `infer` uses. The top-k probabilities are a
softmax over the whole vocabulary, computed on the host in double.

### Outputs in DIR

DIR is created. If it exists and is not empty, the command refuses.

- **`capture.f32`:** raw little-endian float32 in C order, with shape
  `[n_prompts, n_layers_captured, n_positions, d_model]`. It is written one
  prompt at a time, so host memory holds one prompt.
- **`manifest.json`:**
  - `format: "litnicelm-capture-v1"`, plus `data`, `dtype`, `byte_order`,
    `shape`, `layers`, `positions` (as given), `prompts_file`;
  - `model`: `d_model`, `n_layers`, `vocab_size`, `position_encoding`,
    `precision`;
  - `config`, `checkpoint`, `binary` (the running `litnicelm`, via
    `/proc/self/exe`) and `backend_plugin`: each `{path, sha256}`.
    `backend_plugin` is null for the in-process CPU backend. The hashes come
    from the existing `checkpoint_files::sha256()`.
  - `override`: `{path, sha256, entries}`, or null;
  - `prompts[i]`: `index`, `n_tokens`, `ids`, `positions_abs` (the resolved
    positions), and `top_k: [{id, token, logit, prob}]`. Tokens are JSON
    strings, with bytes `>= 0x7f` written as `\u00XX` (raw bytes).
    `logit` and `prob` use `%.9g`.

### Override file: `litnicelm-override-v1`

```
# litnicelm-override-v1            <- required first line
# prompt  layer  position  v_0 ... v_{d_model-1}
0   4   -1   0.0123 -1.5 ...          (exactly d_model floats)
*   0    3   ...                      (* = every prompt)
```

- Fields are separated by whitespace, and `#` starts a comment.
- `layer` uses the capture numbering, `0..n_layers`.
- `position` follows the `--positions` rules. It is resolved per prompt.
- Floats are parsed with `strtof`. Write them with `%.9g`, which round-trips
  FP32 exactly.
- The file is refused for any of these:
  - a malformed line;
  - a non-finite value;
  - a wrong float count;
  - a layer out of range;
  - a prompt index past the prompts file;
  - the same (prompt, layer, position) twice in the file;
  - two entries on the same resolved (layer, position) of a prompt.

### Limits (known, by design for step 1)

- **Positions are global per run.** Per-prompt positions are not supported.
  To get them, use one prompt per prefix: positions then count from each
  prompt's end.
- **Text override files.** These are fine for a few vectors. Step 4
  (activation patching sweeps) will need either a binary override format or
  a sweep mode that reads its override vectors straight from a capture
  directory (`capture.f32` + manifest). Neither is built now.
- The batch size is 1, and there is no generation with hooks.

## 4. Files

| File | New/changed | What |
|---|---|---|
| `src/model/infer_runtime.{hpp,cpp}` | new (moved) | `InferRuntime`, `load_weights_or_throw`, `prompt_ids`, `trained_context`, `decode_token_safe`, `unescape_line`, `escape_line`, moved unchanged from `inference.cpp`. The struct's inline constructor is now defined out of line. This is a separate patch. |
| `src/model/inference.cpp` | changed (move only) | includes `infer_runtime.hpp` |
| `src/model/algo/i_forward_hooks.hpp` | new | `IForwardHooks` |
| `src/model/algo/transformer.{hpp,cpp}` | changed | `set_forward_hooks`, `hooks_`, 2 call sites, 2 contract checks |
| `src/model/interp/hook_spec.{hpp,cpp}` | new | `hook_spec::parse_points / parse_positions / resolve_position`, `OverrideEntry`, `OverrideFile` |
| `src/model/interp/residual_hooks.{hpp,cpp}` | new | `ResidualHooks` |
| `src/model/interp/capture_writer.{hpp,cpp}` | new | `CaptureWriter`, `CaptureManifest`, `CapturedPrompt`, `TopToken`, `HashedFile` |
| `src/model/interp/capture_mode.{hpp,cpp}` | new | `CaptureOptions`, `run_capture_mode` |
| `src/model/interp/interp_events.hpp` | new | `interp.capture_start`, `interp.capture_end` |
| `include/types.hpp` | changed | `Command::Target::CAPTURE`, `capture_*` fields |
| `src/utils/cli_parser.cpp`, `command_executor.cpp` | changed | parse `capture`, usage, target name, dispatch |
| `CMakeLists.txt` | changed | `src/model/interp/*.cpp` in the core glob; tests |
| `tests/hook_spec_test.cpp` | new | unit tests: specs, override file, refusals |
| `tests/capture_e2e.sh`, `tests/capture_check.py` | new | e2e tests (b)–(e) and the refusals |

## 5. Tests

- **`hook_spec`** (ctest, unit). Covers:
  - layer and position specs;
  - position resolution;
  - parsing the override file;
  - every refusal.
- **`capture_e2e_cpu`** (CPU plugin, fp32), **`capture_e2e_cuda_fp32`** and
  **`capture_e2e_cuda_bf16_mixed`** (cuBLAS plugin) are ctest entries labelled
  `e2e`. Each one:
  - trains a 2-layer character model in FP32 (learned positions, then rope)
    and exports it;
  - captures `--layers all --positions 0,3,-1` over 5 prompts;
  - checks the capture with stdlib-only `tests/capture_check.py`.

  The CPU plugin has no BF16 kernels, so bf16_mixed runs on CUDA only.
- **(b) Capture correctness.** Python takes the last-layer capture at the
  last position, applies `ln_f` and `lm_head` (FP32 safetensors, eps from
  `config.json`), and compares the result with all of the engine's logits.
  - Tolerance: 1e-4·max|logit| in fp32, 2e-2 in bf16_mixed.
  - The top-1 token must match unless it is within tolerance.
- **(c) Override identity.** Every captured vector is written back as an
  override. `capture.f32` and every prompt's logits must be byte-identical.
- **(d) Override effect.** Prompt 0's last position is patched with prompt
  1's vector (both prompts have 10 tokens).
  - At layer 1, prompt 0's logits and last-layer capture change. The capture
    at the patched point stays the model's own, and no other prompt changes.
  - At layer `n_layers`, prompt 0's logits must equal prompt 1's exactly.
- **(e) Layer 0** must equal `wte[id]` (+ `wpe[pos]` for learned).
  - fp32: exact.
  - bf16_mixed: within two BF16 roundings, 8e-3·(|wte|+|wpe|).
- **Refusals:**
  - position out of range;
  - prompt over context;
  - non-empty `--out`;
  - bad override line;
  - missing `--layers`;
  - layer past `n_layers`.

  A capture run twice must also be byte-identical.
- **(a) Hooks off, byte-identical.**
  `${LITNICELM_WORK_ROOT}/hooks/hooks_off.sh <build> <out>` runs `infer`
  (generated text) and `infer_batch` (output file) with a pristine `a8a3bf9`
  build and with the branch build, then compares them with `diff -r`. Cases:
  - tiny learned/rope fixtures and tsfull;
  - CPU fp32;
  - CUDA fp32 and bf16_mixed;
  - `kv_cache` true and false.

## 6. Speed check

- **Training:** `python3 -m vs_bench.gate --baseline <same-day a8a3bf9
  results>`, at a locked 1500 MHz. It fails on a drop of more than 0.5% in
  median all-in throughput.
- **Inference:** a scratch script under
  `${LITNICELM_WORK_ROOT}/hooks/speed/` holds `LockedGpuClock(1500)` and runs
  `infer_batch` on tsfull.
  - Cells: kv_cache true/false × fp32/bf16_mixed.
  - Repeats: 3 per cell, alternating the `a8a3bf9` build and the branch
    build.
  - Metric: `new_tokens_per_s` from `[Inference][End]`.

  Capture throughput is recorded for information only.
