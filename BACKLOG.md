# Backlog

## bf16_mixed

### F32 logits for decoding

Under `precision: bf16_mixed` the logits are an activation, so they are stored
in BF16 (8-bit mantissa) and nearby logits round to the same value. With
`inference.report_margin: true`, two bf16_mixed runs of the Doyle spm512
config (4 layers, d256, 4 batches per step) showed exact top-1/top-2 ties
(margin 0.000000 at steps 36 and 23 of 900); fp32 runs of the same config
showed only near-ties (0.0006, 0.00008). On a tie, greedy decoding picks the
lower token id. Training is unaffected: cross-entropy computes in FP32.

Done for inference (Wave A step 1, 2026-11-26): `Fp32LogitsOutputHead` casts
the final hidden states to FP32 and multiplies by the FP32 `lm_head_w`. Still
open: training and validation logits (deliberately not changed).

## Found during the PyTorch comparison (docs/COMPARISON.md)

- **Per-batch loss read.** LitniceLM reads every batch's loss on the host,
  which synchronizes the GPU. In PyTorch the same read costs about 12% of
  fp32 throughput at d_model 256. Read losses at the end of a step, or
  accumulate them on the device.
  Tried 2026-12-03 (dropped commit f02a5d9): losses in device slots read
  once per step, clip scale and non-finite gate on the device (ABI 28).
  Gate run_205332 vs run_171617: fp32 +0.27–0.56%, bf16 +0.55–1.10%
  (accum4, batch 1 × 1024). Not worth the ABI and design cost at this
  batch size; revisit only for small-batch or CPU-bound configs.
- **AdamW epsilon.** The AdamW kernels use a fixed `kEps = 1e-8` and ignore
  `training.eps`.
- **Memory.** Per-layer work buffers that live within one forward or
  backward call are shared by all layers since 2026-12-02 (`SharedOpRegion`),
  and no unused transpose buffers remain. Next: `attn.weights_cache`, the
  softmax probabilities kept for backward (`n_heads * B * S * S` per layer;
  16 MiB per layer in FP32 at S = 1024), is now the largest temp item for
  every attention except `cudnn_flash`, which keeps only per-row statistics.
  Recomputing them in backward (flash-style) or keeping them in BF16 would
  remove most of it.
- **BF16 run-to-run spread on tiny models.** On `char_book_abcdef_cuda`
  (batch 2 x 4 tokens), three CUDA bf16_mixed runs of the same build differ
  by up to 0.8 in a single step's loss, and a fourth run falls up to 1.2
  outside their per-step range (FP32: about 1e-6). So per-step bands cannot
  serve as a regression check there; the 2026-12-02 check used 10 runs per
  build and compared distributions instead. Find which atomics or reductions
  drive the divergence, and whether a larger regression config or a
  deterministic mode would make CUDA bf16 checks per-step again.

## GELU FFN follow-ups (2026-12-01)

- **Recompute `a` from `h` in backward.** `FeedForward` with GELU keeps both
  the pre-activation `h` (`ffn.h`) and `a = gelu(h)` (`ffn.a`) per layer for
  backward: one more `B * S * d_ff` slice per layer than with ReLU.
  A variant could drop `ffn.a` and recompute `gelu(h)` into a shared buffer
  before `dW2 = a^T dout`, trading one elementwise pass for that memory.
- **DGELU_BGRAD for db1.** `db1` is a separate BGRADA GEMM (in
  `linear_backward_params_accumulate`). `CUBLASLT_EPILOGUE_DGELU_BGRAD` would
  produce dh and db1 in the input-gradient GEMM; it needs a contract for a
  bias gradient that the weight-gradient GEMM then does not compute.
- **BF16 GELU forward epilogues.** As with BIAS/RELU_BIAS (Phase 4 follow-up
  below), CUDA 12.2's cuBLASLt has no GELU_AUX_BIAS or GELU_BIAS algorithm
  for a BF16 output with an F32 bias, so bf16_mixed runs the GEMM plus
  `add_bias_gelu_rowwise`. BF16 DGELU (no bias) does run in cuBLASLt.
- **cuBLASLt skipped for prefix views.** `CublasLtLinear::try_*` require
  `is_contiguous()`, which compares every stride. A batch-1 prefix of a
  temp slice (inference with fewer tokens than `max_seq_len`, and every
  decode step) has a non-matching outer stride although its rows are
  contiguous, so those calls fall back to the GEMM plus kernel, for ReLU as
  for GELU. Found while testing the GELU inference path; not changed.
- **vs_bench / PyTorch tools reject GELU.** `tools/vs_bench/engines/torch_model.py`
  and `tools/litnicelm_vs_pytorch/litnicelm_torch.py` raise on any
  `activation_function` other than `relu`, so exported `gelu_new` models
  cannot be compared there yet.
- **Activation in run records.** The tracking observer records
  `position_encoding` but not `model.activation`.

## FFN consolidation follow-ups (2026-12-02)

`FeedForward` is the only FFN (`model.activation` chooses ReLU or GELU);
`model_algo.ffn` is deprecated.

- **Backend switch for fused ops.** With the FFN variants gone, comparing the
  fused path against GEMM + kernel needs a way to turn the backend's fused
  ops off: a config or environment switch that masks `fused_ops()` (as
  `tests/fused_ops_mask_backend.hpp` does in the tests), for benchmarking and
  debugging.
- **Rename `Epilogue` to `Activation`, merge with `ActivationKind`.** Ops'
  `Epilogue {None, Relu, GeluTanh}` and the config's `ActivationKind {Relu,
  GeluTanh}` describe the same choice; the factory converts one into the
  other.
- **Consolidate the CUDA plugin on cuBLASLt.** The plugin's linear ops run
  through cuBLASLt where it has an algorithm and through cuBLAS GEMM plus
  kernels otherwise; one cuBLASLt path (with the kernels only for what it
  cannot do) would remove the duplicate code.
- **Fused ReLU backward.** ReLU's backward is always a GEMM plus the in-place
  `relu_backward` kernel. cuBLASLt's RELU_AUX_BIAS forward (which writes the
  ReLU bit mask as aux) with the DRELU backward epilogue would fuse it, as
  GELU_AUX_BIAS / DGELU do for GELU.
- **COMPARISON.md fusion ladder.** Its `unfused` and `fused_inplace` rows were
  recorded with vs_bench's then `model_algo.ffn: inplace_fused_bias_relu`
  (GEMM, then bias + ReLU as one kernel). vs_bench no longer sets the FFN, so
  re-running those rows now uses `FeedForward` (cuBLASLt epilogues on CUDA).
  Re-run, or note the commit the rows belong to.
- **FP32 ReLU training 0.9% slower than the old `inplace_fused_bias_relu`.**
  Measured after the consolidation (RTX 4070 Laptop, SM clock locked at
  1500 MHz, CUDA 12.2, driver 580.95.05; 6 layers, d_model 384, d_ff 1536,
  seq 1024, batch 1, attention `fused_inplace`; steady-state ms per optimizer
  step after 50 warm-up steps, median of 3 interleaved runs):

  | precision, activation | old variant | old ms/step | `FeedForward` |
  |---|---|---|---|
  | fp32, ReLU | `inplace_fused_bias_relu` | 25.07 | 25.29 (+0.9%) |
  | fp32, ReLU | `fused_bias_relu` | 25.12 | |
  | fp32, ReLU | `fused_linear` | 25.26 | |
  | fp32, ReLU | `reference` | 25.32 | |
  | bf16_mixed, ReLU | `inplace_fused_bias_relu` | 14.84 | 14.43 (−2.8%) |
  | bf16_mixed, ReLU | `fused_linear` | 14.43 | |
  | fp32 / bf16_mixed, GELU | `fused_linear` (GELU) | 25.44 / 14.62 | 25.43 / 14.63 |

  Losses are identical, and so is inference (prefill and decode use prefix
  views, which take GEMM + kernel; see "cuBLASLt skipped for prefix views").
  Only fp32 ReLU training lost; `FeedForward` matches the old `fused_linear`,
  which had the same op sequence. Cause and fix: "cuBLASLt plan selection"
  below.

  Reproduce (evidence in `$LITNICELM_WORK_ROOT/perf_ffn/`; baseline is
  `f504271` built in `perf_ffn/base_build`, current is `build-ffn`):
  `sudo nvidia-smi -lgc 1500,1500; perf_ffn/run.sh cuda cublas_plugin
  "fp32 bf16_mixed" 3; sudo nvidia-smi -rgc` (results in
  `perf_ffn/cuda/results.tsv`).
- **cuBLASLt plan selection.** In fp32 the RELU_BIAS forward epilogue is
  slower than a cuBLAS GEMM followed by the bias + ReLU kernel: 588 vs
  471 ms per 200 steps in the run above. `CublasLtLinear` asks
  `cublasLtMatmulAlgoGetHeuristic` for one algorithm
  (`cublaslt_linear.cpp`, requested count 1) and never times it;
  `cudnn_attention.cpp` already times its candidate plans on first use and is
  the pattern to follow.

  Profile (`logging.profile_backend_ops`, 200 steps after 50 skipped; fp32,
  ReLU; the six layers' FFN ops only, attention projections subtracted by
  call count; config `perf_ffn/prof/*.yaml`):
  - Forward: cuBLASLt `linear_forward` (RELU_BIAS for W1, BIAS for W2) takes
    587.6 ms, against 470.5 ms for the old cuBLAS GEMMs (407.0) plus
    `add_bias_relu_rowwise_inplace` (52.7) and `add_bias_rowwise` (10.8):
    +117 ms, about +0.59 ms per step.
  - Backward: `linear_backward_params_accumulate` (BGRADA, dW and db in one
    GEMM) takes 395.6 ms, against 484.0 ms for the old
    `gemm_ranked_reduce_lhs_t_accumulate` (379.6) plus `row_sum` (104.4):
    −88 ms, about −0.44 ms per step.
  - The input-gradient GEMMs and `relu_backward_inplace` are unchanged.
  Net about +0.15 ms per step in the profiled run (+0.22 ms untimed). In
  bf16 the forward epilogues have no algorithm and fall back to GEMM +
  kernel (Phase 4 follow-up below), so bf16 keeps the forward and gains the
  BGRADA backward, which is why it got faster.

  Options:
  - Time the heuristic's top-k algorithms once per shape (and epilogue,
    dtype, aux alignment: the existing plan key) when the plan is first
    built, and cache the fastest.
  - Fall back to GEMM + kernel for the fp32 ReLU forward when that is
    faster, keeping the BGRADA backward.
  Only m=1536/384, n=1024, k=384/1536 were measured; check other shapes
  before choosing.

## Phase 4 follow-up: BF16 forward epilogue (2026-11-09)

- cuBLASLt (CUDA 12.2) has no algorithm for BF16 D with an F32 bias
  (`CUBLASLT_EPILOGUE_BIAS` / `RELU_BIAS`, status NOT_SUPPORTED), so
  `linear_forward` in `_bf16act` falls back to GEMM + bias kernel. Options:
  a BF16 compute copy of the biases (layout change, bias rounded once to
  BF16), or a newer cuBLASLt. Worth ~1.9 ms per 3 optimizer steps of the
  bench profile (add_bias_rowwise + add_bias_relu_rowwise_inplace).

## Row-warp LayerNorm follow-ups (2026-11-17)

- **`layernorm_param_grads_*`.** Unchanged at about 5.2 µs per call (bf16
  max_fused, 1024 rows x 256), now the largest LayerNorm kernel: it runs on
  `cols / 32` blocks (8 at d_model 256). Split the rows over more blocks with
  a fixed-order second pass to keep it bitwise reproducible.
- **Backward register pressure.** `layernorm_backward_rowwarp_*` hold 2 x 32
  floats per lane for widths up to 1024 and sit at the 128-register cap of
  their launch bounds, with a 32-byte stack frame on some architectures. A
  narrower row-warp kernel for widths up to 512 would halve that.
- **Vector loads.** The row-warp kernels use coalesced scalar loads, so the
  path needs only `cols <= 1024`. `float2` / `__nv_bfloat162` loads would
  add width-parity and alignment conditions; measure before adding them.

## Benchmark timing follow-ups (2026-11-22)

- ~~**Full-run report mislabels LitniceLM's speed as steady state.**~~ Done
  2026-11-23 (9651335): the full report and the gate both use LitniceLM's
  `[SteadyState]` figure (batches after 5 warm-up optimizer steps; setup,
  validation and checkpoints excluded), checked against the epoch
  differential (within 0.4% in `run_171617`).
- ~~**Re-measure PyTorch.**~~ Done 2026-12-03: the reference is
  `evidence/run_171617_results.json` (fresh clone, a265035); it replaced
  `run_180749` (2026-11-23), not `run_003316`. PyTorch rows moved at most
  0.5%.
- **LitniceLM first-call cost.** About 300 ms per process in bf16 `max_fused`,
  mostly cuDNN graph building; plan timing adds ~112 ms of it.
- ~~**`train_infer_e2e` is intermittent under `ctest -j4`.**~~ Closed
  2026-12-03, no change: no shared path (2026-11-26 audit: every file under
  its own tmp dir); the failures were the bf16 resume tolerance on
  nondeterministic CUDA runs, fixed 2026-11-29 (exact resave check). 6 of 6
  `ctest -j4` runs pass (2026-12-03), so not RUN_SERIAL.
- ~~**Benchmark not reproducible from a fresh clone.**~~ Done 2026-12-03:
  corpus script `tools/vs_bench/corpus/doyle.py` (Gutenberg sources, cleanup,
  SHA-256 check), base config in `conf/bench/`, pinned
  `tools/vs_bench/requirements.lock`, cuDNN in TRY_CUDA.md; proved by a
  fresh clone + fresh work root run (`run_171617`). The tokenized dataset is
  byte-identical; the parity checkpoint is retrained (not bitwise).
- **Inference re-selects cuDNN plans for every new length.** Done (Wave A
  step 1, 2026-11-26): inference builds only the heuristic's first plan,
  untimed, and decodes through a KV cache. Still built once per new prompt
  length: one SDPA graph (prefill), and past the context every step
  re-prefills (no rolling cache yet).
- ~~**CPU `copy` handles strided views only at rank 2.**~~ Done 2026-11-26:
  any rank and dtype, via `view_geometry`; backend_ops strided rank-3/4 cases.
- ~~**CUDA `copy` assumes evenly spaced rows.**~~ Done 2026-11-29: one
  `cudaMemcpy2D` when both sides have evenly spaced rows, otherwise one per
  matrix (last two dims); backend_ops axis-1 copy cases pass on cuBLAS.
- ~~**`train_infer_e2e` bf16_mixed resume tolerance.**~~ Done 2026-11-29:
  resume correctness is checked exactly (`--resave_checkpoint` reproduces the
  first leg's checkpoint byte for byte); |resume - fresh| is now a sanity
  bound, TOL_RESUME 0.02.
- ~~**`reference_torch.py` can't read the val loss from a hand-written model card.**~~
  Done 2026-12-03: it also reads `| best validation loss | …`.
- ~~**TensorBoard sink default dir is relative.**~~ Done 2026-11-29: the
  runs and TensorBoard sinks default to `<work root>/runs` and
  `<work root>/tensorboard`.
- ~~**Stale `.gitignore` exceptions.**~~ Done 2026-12-03: removed.

## Train modes follow-ups (2026-12-16)

- **`--stop_after_epoch` forces no save.** `CheckpointPolicy` saves the latest
  checkpoint only on a `training.save_interval_epochs` milestone, a new best
  or a convergence stop. Stopping after an epoch that is none of these loses
  that epoch's work, and the next `train resume` repeats it; promotion to
  best is unaffected. The e2e resume tests (`train_infer_e2e.sh`,
  `init_from_e2e.sh`, `train_modes_e2e.sh`) depend on a save at the stop
  epoch: they run with `save_interval_epochs: 1`, so a forced save on stop
  would not change them, but raising their interval without it would break
  their step checks.
- **Cached `WORKFLOW_CONFIG` points at a missing file.** In `build/`, the
  CMake cache sets `WORKFLOW_CONFIG` to `conf/char_book.yaml`, which does not
  exist, so the `tokenizer_training`, `encode`, `train`, `dry_run` and `infer`
  targets exit with "failed to open". The default in `CMakeLists.txt`
  (`conf/char_book_abcdef_cuda.yaml`) is fine; reset the cache entry
  (`cmake -DWORKFLOW_CONFIG=…` or delete it) to fix the build dir.
- **`conf/char_book_abcdef_cuda.yaml` loads the Debug CUDA plugin.** Its
  `backend.library` is `./build-debug/liblitnice_backend_cublas_plugin.so`, so
  the `train`/`dry_run` targets and `bench_compare` on it use a Debug plugin
  (and need a `build-debug/`). On this toy model the Release plugin gives the
  same bf16_mixed speed (1,582 vs 1,591 tokens/s, fp32 5,133 vs 4,658), but a
  checked-in config should point at `./build/`.
- ~~**`conf/char_book_abcdef_cuda.yaml` writes its journal into the
  tokenizer's `artifacts_dir`.**~~ **Fixed by 19696c5**: the tokenizer
  fingerprint hashed every file in `synthetic/`, so any run of this config
  (its `paths.journal_file` is `synthetic/journal.txt`) invalidated every
  checkpoint of the `synthetic/` tokenizer. It now hashes only the
  tokenizer's own files; 83995f8 also moved the syntetic1 tokenizer to
  `synthetic/tokenizer/`.

## Found during the forward hooks work (docs/HOOKS.md)

- **Stale includes in `src/model/inference.cpp`.** After `InferRuntime` moved
  to `infer_runtime.{hpp,cpp}`, `inference.cpp` still includes
  `checkpoint.hpp`, `dataset.hpp`, `memory/inference_memory_manager.hpp` and
  `tokenizer_factory.hpp`, which only the moved code used. The move kept them
  so it stays a pure move; drop them in a cleanup.

## Found during the plugin SDK work (docs/PLUGINS.md, 2026-12-22)

- **Unoptimized default build.** With no `CMAKE_BUILD_TYPE` (as in `build/`),
  `hooks_e2e_cpu` and `plugin_sdk` exceed their timeouts (240 s and 300 s): the
  tiny model trains at about 66 s per epoch, against seconds in Release.
  Default the build type to Release, or document `-DCMAKE_BUILD_TYPE=Release`
  for ctest.
