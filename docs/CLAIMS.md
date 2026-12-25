# Claims register

Every public statement about LitniceLM should be traceable to a precise entry
here. Each entry records its conditions, verification basis, evidence, and a
reproduction command. Claims are reproduced from this repository alone,
except entries labelled "with a release overlay" (C33): those also need the
named asset from this repository's Releases page, identified by its sha256.
Speed and memory entries (C6-C10) come from one
locked-clock publication run; each lists its evidence.

**Command syntax (2026-12-16).** The reproduce commands and config keys below
are written in the current syntax: `litnicelm train <mode>` with an explicit
train mode, `train dry_run`, and the `checkpoint:` section
(`checkpoint.source`, `checkpoint.latest`, `checkpoint.best`). The results
were recorded with the earlier syntax: `litnicelm train --config <cfg>` with
`training.incremental` or `--incremental=…` (resume when a latest checkpoint
existed, else start fresh), the `dry_run` command, `training.init_from`, and
`paths.model_file_latest` / `paths.model_file_best`. A recorded fresh run
corresponds to `train fresh_new`, a recorded resume to `train resume`, and a
recorded `training.init_from` start to `train init_from_new`.

## C1: Independent C++/CUDA engine with pluggable backends

- **Claim:** LitniceLM implements training and inference in its own C++17
  engine and selects tensor implementations through dynamically loaded backend
  plugins. CUDA/cuBLAS, CPU, and OpenBLAS backends are supported when their
  build dependencies are available.
- **Conditions:** Source and build configuration at the commit being described;
  optional plugins depend on locally installed libraries.
- **Verification basis:** Successful clean build plus inspection of the plugin
  targets and runtime backend interface. This is an implementation claim, not
  a performance claim.
- **Evidence:** `CMakeLists.txt`,
  `include/backend_plugin_api.h`, `src/model/`, and
  `src/backend_libs/`.
- **Reproduce:**

  ```bash
  cmake -S . -B build
  cmake --build build -j
  ./build/litnicelm --help
  ```

## C2: FP32 validation-loss parity with PyTorch

- **Claim:** For the configured RoPE FP32 Doyle export and identical validation
  windows, PyTorch and LitniceLM validation losses differ by less than `1e-7`.
- **Conditions:** The exact workload, corpus binary, export directory, and
  evaluation policy in `tools/vs_bench/run.py`; the current recorded losses are
  `2.434160013` and `2.434160000`, an absolute difference of `1.35e-8`.
- **Standard:** PyTorch cross-entropy evaluation of the exported safetensors
  weights over the same token windows, with FP32 execution and TF32 disabled.
- **Evidence:** The configured result is recorded in `docs/COMPARISON.md`; each
  reproduction writes its structured result, exact spec, environment, and Git
  commit to the dated raw benchmark directory.
- **Reproduce:**

  ```bash
  cd tools
  ../.venv/bin/python -m vs_bench
  ```

## C3: BF16 mixed precision with FP32 master weights

- **Claim:** `precision: bf16_mixed` stores activations and activation gradients
  in BF16 while retaining FP32 parameters/master weights and optimizer state;
  BF16 GEMMs accumulate into FP32.
- **Conditions:** CUDA backend with BF16-activation kernel capability.
- **Standard:** The declared precision policy and tensor roles are checked
  against dtype-specific layouts and the CUDA backend's BF16/FP32 behavior.
- **Evidence:** `tests/precision_policy_test.cpp`,
  `tests/compute_weights_test.cpp`, and `tests/backend_ops_test.cpp`.
- **Reproduce:**

  ```bash
  cmake -S . -B build
  cmake --build build -j
  ctest --test-dir build --output-on-failure -R 'precision_policy|compute_weights|backend_ops_litnice_backend_cublas_plugin'
  ```

## C4: Safetensors export readable by the official implementation

- **Claim:** `litnicelm export` produces `model.safetensors` that can be opened
  and enumerated by the official Python `safetensors` reader.
- **Conditions:** A valid LitniceLM checkpoint and its matching YAML config.
- **Standard:** Successful parsing and tensor loading through
  `safetensors.safe_open`, independently of LitniceLM's writer.
- **Evidence:** `tools/hf_upload/verify_export.py`; the native export format is
  also covered by the `hf_export` CTest.
- **Reproduce:**

  ```bash
  ./build/litnicelm export --config <config.yaml> --out <export-dir> --checkpoint <checkpoint>
  tools/hf_upload/verify_export.py <export-dir>
  ```

## C5: Reference, BF16 conversion, and train/resume/infer tests

- **Claim:** The test suite compares backend operations with a host reference,
  exhaustively checks BF16 conversion on the CUDA backend, and exercises
  known-answer FP32/BF16 training, resume, cross-precision resume, and
  inference paths.
- **Conditions:** Tests requiring CUDA run only when the CUDA plugin is built;
  exhaustive conversion is labelled `slow`.
- **Standard:** Per-operation numerical comparison, exhaustive input-domain
  conversion checks, and fixed-seed end-to-end expected ranges and resume
  invariants.
- **Evidence:** `tests/backend_ops_test.cpp`,
  `tests/cast_exhaustive_test.cpp`, and `tests/train_infer_e2e.sh`.
- **Reproduce:**

  ```bash
  cmake -S . -B build
  cmake --build build -j
  ctest --test-dir build --output-on-failure -R 'backend_ops|cast_exhaustive|train_infer_e2e'
  ```

## Speed and memory: shared conditions (C6-C10)

- **Hardware:** NVIDIA GeForce RTX 4070 Laptop GPU (AD106, 36 SMs, 8 GB),
  SM clock locked at 1500 MHz (`nvidia-smi -lgc 1500,1500`, verified under
  load for every measured process); memory clock not locked (8001 MHz
  nominal, sampled under load and recorded per row). Intel Core i7-13620H.
- **Host power:** on AC, platform profile `balanced`, CPU governor
  `powersave`, EPP `balance_performance`; checked before the run and recorded
  for every measured process (no row flagged).
- **Software:** Linux 6.14.0-37, NVIDIA driver 580.95.05. LitniceLM: Release
  build, CUDA 12.2 (nvcc), of the tree recorded in the evidence (git 62abee3
  with the 2026-12-24 changes; `git_dirty: true`, as the run preceded their
  commit). PyTorch 2.15.0+cu132 (CUDA 13.2, cuDNN 9.26), Triton 3.9.0,
  Python 3.13.3.
- **Workload:** 4 layers, 4 heads, d_model 256, d_ff 1024, RoPE, vocabulary
  512; batch 1 × 1024 tokens, 4 batches per optimizer step (4,096 tokens per
  step); AdamW, global-norm clip 0.06, cosine LR; Conan Doyle corpus;
  214 optimizer steps (2 epochs) per measured process; 3 processes per
  variant. TF32 off in both engines. BF16 means BF16 activations with FP32
  parameters, optimizer state and GEMM accumulation, in both engines.
- **Timing:** steady-state tokens/s, median of 3 processes. LitniceLM: the
  `[SteadyState]` wall time of every batch after the first 5 optimizer steps.
  PyTorch: wall time after 5 warm-up steps; compile time excluded.
  LitniceLM's figure agrees within 0.5% with an independent epoch
  differential (1 vs 3 epochs, process wall time) in every LitniceLM row.
- **Loss read:** LitniceLM reads every batch's loss on the host (one GPU
  synchronization per batch). The best PyTorch rows, compiled and eager, read
  the loss only at the end of the run; reading it every batch costs eager
  PyTorch 5.5% (FP32) and 2.7% (BF16) in this run.
- **Training equivalence:** every row's final training loss is within 0.02
  of LitniceLM's (same repeat and precision). Observed: at most 0.0043;
  LitniceLM 3.6202–3.6217, PyTorch 3.6171–3.6181 in both precisions.
- **Evidence:** [`run_005655_results.json`](../evidence/run_005655_results.json)
  (2026-12-24): spec, environment with versions, `git_commit` 62abee3 and
  `git_dirty: true` (the measured tree is 62abee3 plus the 2026-12-24
  changes), and every measured row; the LitniceLM modes the build does not
  run are listed as "not measured" in the run log. Every process at
  1500 MHz, no host-state flag. The per-process logs and PyTorch request
  files are kept outside the repository with the raw benchmark data.
  Earlier runs: [`run_171617_results.json`](../evidence/run_171617_results.json)
  (2026-12-03, a265035; its PyTorch rows within 0.7% of this run, except the
  BF16 compiled `default` (+3.2% here) and `max-autotune-no-cudagraphs`
  (−1.3%), neither of them a best mode) and
  [`run_180749_results.json`](../evidence/run_180749_results.json)
  (2026-11-23); their LitniceLM figures are superseded.
- **Reproduce:** from a fresh clone, [COMPARISON.md](COMPARISON.md#reproduce)
  (build, pinned Python environment, corpus script, tokenizer,
  parity export, then `python -m vs_bench`). The run needs AC power, the
  `balanced` platform profile and passwordless sudo for
  `/usr/bin/nvidia-smi`, and checks all three before measuring.

## C6: FP32 training throughput on par with best compiled PyTorch; 1.03× with multistream heads

- **Restated (2026-12-24)** on `run_005655`; the figures before (121,669,
  1.04×) are superseded.
- **Claim:** In FP32, LitniceLM `fused_inplace` trains at 117,077 tokens/s:
  on par with the best compiled PyTorch mode (`max-autotune`, 117,119;
  1.00×) and 1.10× best eager PyTorch (loss read at end, 106,077). The
  experimental `fused_inplace_multistream` trains at 120,099: 1.03× and
  1.13×.
- **Conditions:** The shared conditions above. Ranges over 3 processes:
  `fused_inplace` 116,853–117,077, `fused_inplace_multistream`
  119,880–120,099; PyTorch `max-autotune` 117,119–117,181. "On par" for
  `fused_inplace`: every PyTorch process is 0.04–0.09% above its median, so
  no lead is claimed; `fused_inplace_multistream`'s range does not overlap
  PyTorch's.
- **Standard:** PyTorch 2.15 on the same model, data and optimizer, eager
  (loss read every batch and at end) and `torch.compile` in every mode
  (`default`, `reduce-overhead`, `max-autotune`,
  `max-autotune-no-cudagraphs`); the best of each is taken.
- **Evidence and reproduce:** shared conditions above.

## C7: ~~BF16 training throughput on par with best compiled PyTorch, 2.50× eager~~

- **Withdrawn** (2026-12-24).

## C8: Peak GPU memory per process

- **Superseded by C24** for LitniceLM's figures (restated 2026-12-24). The
  figures below are `run_180749` (commit d01241e).
- **Claim:** Peak GPU memory per process, CUDA context included: BF16,
  LitniceLM `max_fused` 292 MiB vs PyTorch best compiled 340 MiB (0.86×);
  FP32, LitniceLM `portable_fused` 454 MiB vs PyTorch best compiled 356 MiB
  (1.28×).
- **Conditions:** The shared conditions above; median of 3 processes. The
  figure includes each process's CUDA context, and the engines load
  different CUDA runtimes (LitniceLM 12.2, PyTorch 13.2), so part of the
  difference is context size. LitniceLM's own allocations are also larger:
  its managed arenas total 304 MiB (FP32) and 129 MiB (BF16), against a
  PyTorch allocator peak of 59 MiB (`torch.cuda.max_memory_allocated`, best
  compiled mode); the two are measured differently. The temp arena keeps
  every layer's work buffers and unused transpose buffers (open backlog
  item).
- **Standard:** `nvidia-smi --query-compute-apps=pid,used_memory`, sampled
  every 100 ms for the measured process.
- **Evidence and reproduce:** shared conditions above.

## C9: Model FLOPs utilization

- **Restated (2026-12-24)** on `run_005655`; the figures before (39.3% BF16,
  28.4% FP32) are superseded.
- **Claim:** At 1500 MHz, LitniceLM reaches 27.3% MFU in FP32
  (`fused_inplace`; 28.0% with `fused_inplace_multistream`) and 25.1% in
  BF16 (`fused_inplace`; 26.0% with `fused_inplace_multistream`); PyTorch's
  best compiled mode reaches 27.3% and 38.5%.
- **Formula:** MFU = tokens/s × F / peak, with F the training FLOPs per token
  of the PaLM paper (Chowdhery et al. 2022, appendix B):
  F = 6N + 12·L·d·S, where N = 3,276,800 matmul weights
  (4 × (256·768 + 256·256 + 2·256·1024) + 256·512 for the output head;
  embedding lookup and vector parameters excluded), L = 4, d = 256,
  S = 1024, so F = 32,243,712.
- **Peak:** 36 SMs × 1.5 GHz × FLOPs per SM per clock. BF16 tensor cores with
  FP32 accumulate: 512, so 27.65 TFLOPS. FP32 on CUDA cores (no TF32): 256,
  so 13.82 TFLOPS. Per-SM rates from the NVIDIA Ada Lovelace architecture
  whitepaper (RTX 4090: 165.2 TFLOPS BF16 with FP32 accumulate and
  82.6 TFLOPS FP32, over 128 SMs at 2520 MHz).
- **Note, causal attention:** the PaLM formula counts attention FLOPs without
  the causal mask. Counting only the unmasked half, F = 6N + 6·L·d·S =
  25,952,256, and MFU is 22.0% (FP32) and 20.2% (BF16) for LitniceLM
  `fused_inplace`, 22.0% and 31.0% for PyTorch.
- **Evidence and reproduce:** throughput from C6 and the shared conditions'
  evidence (BF16 rows of `run_005655`).

## C10: Fusion ladder

- **Restated (2026-12-24)** on `run_005655`. The figures before
  (`run_171617`) are superseded; its `unfused` and `fused_inplace` rows did
  not measure the projections-and-FFN path described here.
- **Claim:** Each step raises LitniceLM throughput (steady-state tokens/s).
  Projections and FFN are cuBLAS GEMMs with separate bias and activation
  kernels in every row:

  | variant | adds | bf16 | fp32 |
  |---|---|---:|---:|
  | `unfused` | per-head GEMMs; separate scale, mask and softmax | 185,778 | 107,062 |
  | `fused_inplace` | one fused scaled causal softmax | 215,091 (+15.8%) | 117,077 (+9.4%) |
  | `fused_inplace_multistream` | heads on multiple streams (experimental) | 223,282 (+3.8%) | 120,099 (+2.6%) |

- **Conditions:** The shared conditions above.
- **Evidence and reproduce:** shared conditions above.

## TinyStories demo model: shared conditions (C11-C15)

These entries back the v1 model card of
[LeonidP31/litnicelm-tinystories-29m](https://huggingface.co/LeonidP31/litnicelm-tinystories-29m)
and describe v1 (the ts10 model: 10% of the data, 2 epochs) at Hub revision
[`a128423eb728ec9c1f3379e7d876cc365deec7d2`](https://huggingface.co/LeonidP31/litnicelm-tinystories-29m/tree/a128423eb728ec9c1f3379e7d876cc365deec7d2).
The repository's main branch now holds v2 (C19-C21).

- **Model:** checkpoint
  `ts10_spm4096_seq512_l8_d512_b16_rope_val_cosine_e2_16mix_max_fused_best.ckpt`
  (format v7, trained 2026-11-13, run id
  `20261113-155119-8b60_…`), config
  `conf/local/tinystories/ts10_spm4096_seq512_l8_d512_b16_rope_val_cosine_e2_16mix_max_fused.yaml`
  (untracked). The training run recorded no Git commit.
- **Export:** `litnicelm export` at commit fec3a3d;
  `model.safetensors` sha256 `5530079d52ac118b066038ac3619b5af575b2f4fa60af43e058c639ec5c10b0a`,
  identical to the file on the Hub (Hub commits d57dcfd, weights; 966f438,
  card only).
- **Environment:** NVIDIA GeForce RTX 4070 Laptop GPU; PyTorch
  2.15.0+cu132, safetensors 0.8.0, NumPy 2.5.4, sentencepiece 0.2.3. PyTorch
  "FP32" means FP32 with TF32 disabled, as in `litnicelm_torch.py`; "BF16
  autocast" means `torch.autocast(bfloat16)`. sentencepiece is not in
  `.venv`; it was installed separately and put on `PYTHONPATH`.
- **Evidence:** outside the repository, in
  `/mnt/ext_ssd/litnicelm/tinystories/exports/verification_20261125/`
  (before upload) and `…/exports/hub_roundtrip_20261125/` (fresh download
  from the Hub, 2026-11-25). The scripts `greedy_parity.py` and
  `official_valid_loss.py` and the scratch configs `ts10_fp32_infer.yaml`
  and `ts10_official_valid.yaml` live there too, not in the repository.
- **Reproduce:** not possible from a fresh clone: the corpus files, tokenized
  datasets, tokenizer artifacts, checkpoint, config and scripts above are on
  the external SSD. The commands below assume them; `$V` is the
  verification folder, `$CFG` the config, `$X` the export or downloaded
  repo directory.

## C11: From-scratch C++/CUDA training engine

- **Claim:** LitniceLM is a from-scratch C++/CUDA training engine: model,
  training loop, optimizer, mixed precision, checkpointing, inference and
  export are its own C++17 and CUDA code, not built on an ML framework
  (PyTorch, TensorFlow, JAX, ggml or similar).
- **Conditions:** "From scratch" excludes frameworks, not libraries: it calls
  NVIDIA's cuBLAS for GEMMs, and SentencePiece for tokenization. PyTorch is used only by the comparison and
  reference tools under `tools/`, never by the engine.
- **Standard:** As C1: the build's declared dependencies and the source tree.
- **Evidence:** `CMakeLists.txt` (`pkg_check_modules(SPM REQUIRED
  sentencepiece)` and the CUDA libraries of the backend plugins); `src/`.
- **Reproduce:** as C1, then `ldd build/litnicelm build/*.so` lists no
  framework library.

## C12: The demo model and how it was trained

- **Claim:** 29,414,400 FP32 parameters; decoder-only, 8 layers, 8 heads,
  d_model 512, d_ff 2048, pre-LayerNorm, final LayerNorm, RoPE (base 10000),
  ReLU MLP, untied LM head without bias, context 512, SentencePiece BPE
  vocabulary 4,096. Trained by LitniceLM on the first 222,774,832 bytes
  (10%) of `TinyStoriesV2-GPT4-train.txt` (57,763,614 tokens), 2 epochs,
  13,952 optimizer steps of 16 × 512 tokens, AdamW (0.9, 0.95, weight decay
  0.1), clip 1.0, LR 6e-4 with 300 warm-up steps and cosine decay to 10%,
  `preset: max_fused`, `precision: bf16_mixed`. Best validation loss
  1.2931676 on the held-out 1% (532,480 tokens), at epoch 2, the last. The
  tokenizer was trained on the first 19,999,583 bytes of the same file.
  Because of ReLU, the untied head and RoPE, a stock `GPT2LMHeadModel` does
  not compute this model.
- **Conditions:** The held-out split is DatasetSplit's: the last
  8,192-token chunk of every 100 of the 10% file. It is not TinyStories'
  official validation file.
- **Standard:** The checkpoint header (parameter bytes / 4, step, epoch,
  best loss and its flags), the config, and `cmp` of the 10% and tokenizer
  files against the official train file (EOF on the shorter file, no
  mismatch). For GPT-2: the Hugging Face `transformers` GPT-2 architecture
  (GELU, learned `wpe` positions, tied head).
- **Evidence:** `$V/data_and_split.txt`, `$V/verify_export.txt`.
- **Reproduce:**

  ```bash
  cmp /mnt/ext_ssd/litnicelm/tinystories/tinystories_v2_train10pct.txt /mnt/ext_ssd/litnicelm/tinystories/TinyStoriesV2-GPT4-train.txt
  tools/hf_upload/verify_export.py $X
  ```

## C13: Validation-loss parity of the exported weights with PyTorch

- **Claim:** On LitniceLM's held-out validation windows (65 batches, 532,480
  tokens), LitniceLM's PyTorch reference on the exported weights gives
  1.2930687 in FP32 and 1.2931516 under BF16 autocast, against 1.2931676
  recorded by LitniceLM in `bf16_mixed`: absolute differences 9.89e-5 and
  1.60e-5. The same values result from the weights downloaded from the Hub.
- **Conditions:** C12's checkpoint and split; mean over batches of each
  batch's mean cross-entropy, as `Trainer::evaluate`.
- **Standard:** PyTorch `F.cross_entropy` on the safetensors weights,
  loaded by `tools/litnicelm_vs_pytorch/litnicelm_torch.py` at fec3a3d.
- **Evidence:** `$V/parity_val.txt`,
  `…/hub_roundtrip_20261125/parity_val_hub.txt`.
- **Reproduce:**

  ```bash
  .venv/bin/python tools/litnicelm_vs_pytorch/reference_torch.py $X --config $CFG --litnicelm-loss 1.2931676
  .venv/bin/python tools/litnicelm_vs_pytorch/reference_torch.py $X --config $CFG --litnicelm-loss 1.2931676 --bf16
  ```

## C14: Loss on the official TinyStories validation set

- **Claim:** On the official `TinyStoriesV2-GPT4-valid.txt` (5,832,704
  predicted tokens), the exported weights give a mean cross-entropy of
  1.2867372 per SentencePiece-4096 token in FP32 and 1.2868118 under BF16
  autocast.
- **Conditions:** The file was tokenized by `litnicelm encode` with this
  model's tokenizer (5,833,174 tokens) and was not part of the training
  input. Windowing as our validation: back-to-back windows of 512 predicted
  tokens at stride 512 over the whole file, whole batches of 16, mean of
  batch means. Per-token losses are not comparable across tokenizers.
- **Standard:** PyTorch `F.cross_entropy`, as C13.
- **Evidence:** `$V/official_valid_loss.txt`, `$V/official_valid_sha256.txt`,
  `…/hub_roundtrip_20261125/roundtrip.log`.
- **Reproduce:**

  ```bash
  ./build/litnicelm encode --config $V/ts10_official_valid.yaml
  .venv/bin/python $V/official_valid_loss.py $X $CFG /mnt/ext_ssd/litnicelm/tinystories/tinystories-v2-official-valid-spm4096_tokenized_dataset.bin
  ```

## C15: Greedy generation matches PyTorch in FP32; BF16 near-ties can flip

- **Claim:** For the prompts "Once upon a time", "One day, a little dog
  named Max" and "Lily and Ben went to the park", 200 greedy tokens each,
  `litnicelm infer --temp 0` in FP32 and the PyTorch reference in FP32
  produce identical text (3 of 3, also on the weights downloaded from the
  Hub). In `bf16_mixed`, LitniceLM's logits are BF16 and near-ties can flip:
  it matched in 1 of 3 and differed from generated tokens 82 and 91. At
  token 82 of the first prompt PyTorch FP32 gives " big" 8.96732 and
  " mom" 8.95176, which BF16 rounds to 8.9375 and 9.0; at token 91 of the
  third, " in" 11.35093 and " and" 11.34281 both round to 11.3125, and the
  tie goes to the lower id, " and". The card's samples are these FP32
  outputs (samples 1 and 2 cut at the first `<|endoftext|>`), and its
  loading snippet prints sample 1 exactly.
- **Conditions:** LitniceLM FP32 from `$V/ts10_fp32_infer.yaml`, which
  differs from the training config only in `precision: fp32` and
  `preset: portable_fused` (the checkpoint holds FP32 weights). The PyTorch
  loop mirrors `generate_text`: prompt encoded without BOS, full forward of
  the last 512 tokens each step, argmax.
- **Standard:** Token-by-token comparison with PyTorch FP32 greedy decoding
  on the exported weights.
- **Evidence:** `$V/greedy_litnicelm_fp32.json`,
  `$V/greedy_litnicelm_bf16_mixed.json`,
  `$V/divergence_torch_fp32_top3.jsonl`,
  `$V/litnicelm_bf16_logits_at_divergence.txt`,
  `$V/card_snippet_check.txt`,
  `…/hub_roundtrip_20261125/greedy_hub_fp32.json`,
  `…/hub_roundtrip_20261125/card_snippet_hub_output.txt`.
- **Re-verified (2026-12-24):** with the CUDA backend's GEMM projections
  and FFN and `attention: fused_inplace` in place of `preset: portable_fused`
  (same checkpoint and prompts), FP32 greedy text again matches PyTorch FP32 (3 of 3), and
  LitniceLM's text is identical to the text recorded above. Evidence:
  `/mnt/ext_ssd/litnicelm/verify_public_20261224/` (`README.md`, `run.sh`).
- **Reproduce:**

  ```bash
  .venv/bin/python $V/greedy_parity.py $X $V/ts10_fp32_infer.yaml out_fp32.json 200 "Once upon a time" "One day, a little dog named Max" "Lily and Ben went to the park"
  .venv/bin/python $V/greedy_parity.py $X $CFG out_bf16.json 200 "Once upon a time" "One day, a little dog named Max" "Lily and Ben went to the park"
  ```

## C16: Config paths relative to a required work root

- **Claim:** In the config path keys (`checkpoint.source`,
  `checkpoint.latest`, `checkpoint.best` (recorded as `paths.model_file_latest`
  and `paths.model_file_best`), `paths.journal_file`, `tokenizer.training_corpus`,
  `tokenizer.artifacts_dir`, `tokenizer.bpe_vocab_file`,
  `tokenizer.bpe_merges_file`, `tokenization.input_corpus`,
  `tokenization.output_binary`, `tracking.tensorboard.dir`,
  `tracking.runs.dir`, `tracking.journal.path`), `${LITNICELM_WORK_ROOT}` is
  replaced when the config is loaded by the value of the environment variable
  of the same name. The variable is required: when it is unset or empty, every
  command except `--help` and `list_variants` stops with exit code 1 and
  "LITNICELM_WORK_ROOT is required", as it does without `--config`, and loading
  any config fails with the same message. Absolute paths are unchanged; any
  other `${...}` in a path key is rejected with its line number. Other keys
  keep `${...}` verbatim. The runs and TensorBoard tracking sinks default to
  `<work root>/runs` and `<work root>/tensorboard` when `dir` is not set.
- **Conditions:** Source at the commit being described; configs loaded through
  `Config::load_from_file`.
- **Verification basis:** Unit tests of the expansion and a config-level test
  that loads a checked-in config written with the variable. This is an
  implementation claim, not a performance claim.
- **Evidence:** `src/litnicelm_utils/include/litnicelm_utils/path_expander.hpp`,
  `src/config/config_mapper.cpp`, `src/main.cpp`,
  `src/tracking_libs/runs/runs_tracking_plugin.cpp`,
  `src/tracking_libs/tensorboard/tensorboard_tracking_plugin.cpp`,
  `tests/config_work_root_test.cpp`, `tests/utils_test.cpp`,
  `tests/work_root_cli_test.sh`. The TensorBoard default is verified by
  reading the code; the test exercises the runs sink.
- **Reproduce:**

  ```bash
  cmake -S . -B build
  cmake --build build -j
  ctest --test-dir build -R 'config_work_root|utils|work_root_cli' --output-on-failure
  ```

## C17: Logging configuration and one log file per command

- **Claim:** Where log events go is read from a logging configuration file,
  found as `--log-config <file>`, else the `LITNICELM_LOG_CONFIG` environment
  variable, else `conf/logging.yaml` in the current directory. When none is
  found, every command except `--help` and `list_variants` stops with exit
  code 1 and "logging configuration is required". The file enables the console
  (info, history and probe on stdout; warning and error on stderr) and a log
  file per event type. The log file is
  `<file.dir>/<YYYY-MM-DD>/<process run id>_<operation>.log`, one line per
  event as `<local ISO time> <event name> <console text>` without colors,
  flushed per line; it is opened before the run config is read, so a config
  error is in the file too. Experiment-tracking run ids start with the same
  process run id. Unknown keys, unknown event types and missing required keys
  are errors.
- **Conditions:** Source at the commit being described; the log file covers
  events sent through the program's logger, which includes initialization
  reports and plugin messages; usage text and generated text are written to
  stdout only.
- **Verification basis:** Unit tests of the destination, the lookup order,
  validation and the set-up, and an end-to-end test of the program. This is an
  implementation claim, not a performance claim.
- **Evidence:** `src/logging_setup/`, `src/litnicelm_utils/log.cpp`
  (`FileDestination`), `src/litnicelm_utils/process_run_id.cpp`,
  `src/tracking/experiment_tracking_sink.cpp`, `conf/logging.yaml`,
  `tests/logging_setup_test.cpp`, `tests/work_root_cli_test.sh`.
- **Reproduce:**

  ```bash
  cmake -S . -B build
  cmake --build build -j
  ctest --test-dir build -R 'logging_setup|work_root_cli' --output-on-failure
  ```

## C18: Bits per byte on the official TinyStories V2 validation set

- **Claim:** On the official `TinyStoriesV2-GPT4-valid.txt` (22,502,601
  bytes, 27,630 stories), these three models give the following bits per
  byte (BPB): the tsfull export 0.4175, roneneldan/TinyStories-33M (Hub
  commit `2ad0a164221b7c4d21cac7c46aec74f6f98dbfc8`) 0.4368, and the ts10
  export (C11-C15) 0.4812. Supporting: on the 18,148 stories that do not
  occur verbatim in the original TinyStories training data, tsfull gives
  0.3533, TinyStories-33M 0.4229 and ts10 0.4085; on the 9,482 that do,
  0.5048, 0.4558 and 0.5801.
- **Conditions:**
  - The statement is about these three models on this file, not about the
    training engine in general. tsfull and ts10 are single training runs;
    no seed variance was measured.
  - Training data: tsfull (one epoch over the whole file) and ts10 (two
    epochs over a 10% split) were trained on `TinyStoriesV2-GPT4-train.txt`,
    GPT-4 stories of the same kind as the valid file; no valid story occurs
    verbatim in it. TinyStories-33M was trained on the original TinyStories
    (GPT-3.5 and GPT-4 stories), in which 9,482 of the 27,630 valid stories
    (34.3%) occur verbatim. The first favors our models, the second
    TinyStories-33M.
  - The overlapping stories are harder for every model (tsfull 0.5048 on
    them vs 0.3533 on the rest), so the two subsets differ in kind, not only
    in contamination; the subset numbers support the full-file numbers and
    do not replace them. Each scored token is assigned to the story that
    holds its first byte; context crosses story boundaries.
  - Each model with its own tokenizer: SentencePiece-BPE 4096 (3.858 bytes
    per token) for tsfull and ts10, GPT-Neo 50257 (4.067) for
    TinyStories-33M. The whole file is one token stream (read across
    stories); `<|endoftext|>` is three SentencePiece tokens or GPT-Neo's
    special token 50256, scored like any other token. Back-to-back windows
    of 512 predicted tokens at stride 512, whole batches of 16, FP32 with
    TF32 off. A window spans 1,975 bytes on average (SentencePiece) and
    2,082 (GPT-Neo).
  - Scored bytes are exactly those of the scored target tokens: 22,500,859
    (99.992% of the file) for SentencePiece, 22,490,050 (99.944%) for
    GPT-Neo; the difference is the end of the file, dropped by whole-batch
    rounding.
  - Parameters: tsfull and ts10 29.41M each (untied input and output
    embeddings, 25.22M without them); TinyStories-33M 68.51M (28.34M without
    its tied token and learned position embeddings).
  - tsfull: checkpoint
    `tsfull_spm4096_seq512_l8_d512_b16x4_rope_val_cosine_e1_16mix_max_fused_best.ckpt`
    (trained 2026-11-29, run id `20261129-171456-3e8d_…`, config untracked
    in `conf/local/tinystories/`), built from commit 4cfc0dd plus
    uncommitted changes, later committed as d1d6682 and badf550 (the
    binary's embedded label is `4cfc0dd`, dirty);
    export `model.safetensors` sha256
    `e83339deedf5df019d043b64ca9a1a903c8d6667f857cfbca0d587aa43d12733`.
- **Standard:** Bits per byte, the tokenizer-independent measure of
  language-model loss: the sum of per-token cross-entropy in nats (PyTorch
  `F.cross_entropy`) divided by (UTF-8 bytes of the scored tokens × ln 2).
  Checks: the summed losses reproduce C14's 1.2867372 for ts10 and 1.1162721
  for tsfull; a randomly initialized tsfull-shaped model gives 3.1228
  (expected about 12 / 3.858 = 3.11); both token streams decode back to the
  file exactly (SentencePiece adds one leading space on the never-scored
  first token).
- **Evidence:** outside the repository, in
  `/mnt/ext_ssd/litnicelm/tinystories/exports/bpb_20261129/`:
  `tsfull_bpb.json`, `ts10_bpb.json`, `tinystories33m_bpb.json`,
  `random_bpb.json`, `subset_bpb.json`, `story_spans.json`,
  `contamination.json`, and the scripts. Original TinyStories:
  `roneneldan/TinyStories@f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`,
  `TinyStories-train.txt` sha256
  `c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f`.
  Environment: NVIDIA GeForce RTX 4070 Laptop GPU; tsfull and ts10 under
  PyTorch 2.15.0+cu132 (`.venv`); TinyStories-33M under PyTorch 2.8.0+cu128
  and transformers 4.55.4 (eager attention), tokenizer
  `EleutherAI/gpt-neo-125M@21def0189f5705e2521767faed922f1f15e7d7db`.
- **Reproduce:** not possible from a fresh clone (data, checkpoints, exports
  and scripts are on the external SSD); the commands are in
  `/mnt/ext_ssd/litnicelm/tinystories/exports/bpb_20261129/README.md`.

## TinyStories demo model v2: shared conditions (C19-C21)

These entries back the v2 model card on the main branch of
[LeonidP31/litnicelm-tinystories-29m](https://huggingface.co/LeonidP31/litnicelm-tinystories-29m)
(the tsfull model). v1 (C11-C15) stays at Hub revision `a128423`.

- **Model:** checkpoint
  `tsfull_spm4096_seq512_l8_d512_b16x4_rope_val_cosine_e1_16mix_max_fused_best.ckpt`
  (format v7, trained 2026-11-29, run id `20261129-171456-3e8d_…`), config
  `conf/local/tinystories/tsfull_spm4096_seq512_l8_d512_b16x4_rope_val_cosine_e1_16mix_max_fused.yaml`
  (untracked; published with the model, its paths relative to the work
  root). Built from commit 4cfc0dd plus uncommitted changes, later committed
  as d1d6682 and badf550. The training run recorded no Git commit (only the
  runs tracking sink records build info, and it was not enabled); the
  binary's embedded label is `4cfc0dd`, dirty.
- **Export:** `litnicelm export` of the best checkpoint (best and latest are
  byte-identical); `model.safetensors` sha256
  `e83339deedf5df019d043b64ca9a1a903c8d6667f857cfbca0d587aa43d12733`.
- **Environment:** NVIDIA GeForce RTX 4070 Laptop GPU; PyTorch
  2.15.0+cu132, safetensors 0.8.0 (`.venv`). "FP32" and "BF16 autocast" as
  in C11-C15.
- **Evidence:** outside the repository, in
  `/mnt/ext_ssd/litnicelm/tinystories/exports/`: `verification_20261129_tsfull/`
  (`$T`), `tsfull_model_card_20261130/` (`$K`), and the run log
  `/mnt/ext_ssd/litnicelm/logs/2026-11-29/20261129-171456-3e8d_train.log`.
- **Reproduce:** not possible from a fresh clone (data, checkpoint and
  scripts are on the external SSD). Below, `$F` is the config, `$X` the
  export or downloaded repo directory.

## C19: The v2 demo model and how it was trained

- **Claim:** v2 has C12's architecture and tokenizer: 29,414,400 FP32
  parameters; 8 layers, 8 heads, d_model 512, d_ff 2048, pre-LayerNorm,
  RoPE base 10000, ReLU MLP, untied LM head without bias, context 512; the
  same `spm.model` (sha256
  `0788bf7952e872981d1ee79dde6458f5102b3259ecb7ea6012b25c612f056d83`),
  trained on the first 19,999,583 bytes of `TinyStoriesV2-GPT4-train.txt`.
  It was trained by LitniceLM on the whole `TinyStoriesV2-GPT4-train.txt`
  (2,227,753,162 bytes, 577,607,586 tokens; 1% held out) for 1 epoch:
  17,440 optimizer steps of 4 batches of 16 × 512 tokens (69,759 batches,
  571,465,728 tokens; the last step has 3 batches), AdamW (0.9, 0.95, eps
  1e-8, weight decay 0), clip 1.0, LR 6e-4 with 500 warm-up steps and cosine
  decay to 6e-5, `preset: max_fused`, `precision: bf16_mixed`. Best
  validation loss 1.1196541 on the held-out 1% (5,406,720 tokens), at epoch
  1. Its card samples show the limitations the card lists: a story
  consistency slip (sampled sample 1: Ben says the animal bit him, which the
  story never told), a greedy loop (greedy sample 3) and greedy text running
  past `<|endoftext|>` (greedy samples 1 and 2).
- **Conditions:** Held-out split as C12 (the last 8,192-token chunk of every
  100). Single run; no seed variance measured. Provenance as the shared
  conditions above.
- **Standard:** The checkpoint header (parameter bytes / 4, step, epoch, best
  loss and its flags), the config, the training log, and `sha256sum` of the
  tokenizer against C12's.
- **Evidence:** `$K/checkpoint_header.txt`, `$K/verify_export.txt`,
  `$T/README.md`, the run log, the journal
  `/mnt/ext_ssd/litnicelm/tinystories/tsfull_spm4096_seq512_l8_d512_b16x4_rope_val_cosine_e1_16mix_max_fused_journal.txt`.
- **Reproduce:**

  ```bash
  ./build/litnicelm train fresh_new --config $F
  ./build/litnicelm export --config $F --out $X
  .venv/bin/python tools/hf_upload/verify_export.py $X
  ```

## C20: v2 loss on the official TinyStories validation set, and validation-loss parity

- **Claim:** On the official `TinyStoriesV2-GPT4-valid.txt` (5,832,704
  predicted tokens), the v2 export gives a mean cross-entropy of 1.1162721
  per SentencePiece-4096 token in FP32 and 1.1163574 under BF16 autocast. On
  its held-out 1% (660 batches, 5,406,720 tokens), PyTorch gives 1.1195409
  in FP32 and 1.1196420 under BF16 autocast, against 1.1196541 recorded by
  LitniceLM in `bf16_mixed`: absolute differences 1.13e-4 and 1.21e-5.
- **Conditions:** As C14 (the same tokenized file, sha256
  `2186435d9982085350546abc346630c955a9293441bc4aef09632c08eac493a5`;
  windows of 512 at stride 512, whole batches of 16, mean of batch means)
  and C13 (the split and batches of `Trainer::evaluate`). Not part of the
  training input.
- **Standard:** PyTorch `F.cross_entropy` on the safetensors weights, loaded
  by `tools/litnicelm_vs_pytorch/litnicelm_torch.py` at bfa2b38.
- **Evidence:**
  `/mnt/ext_ssd/litnicelm/logs/2026-11-29_official-valid/tsfull_official_valid_after_fix.txt`,
  `…/official_valid_sha256.txt`, `$K/checkpoint_header.txt`.
- **Reproduce:**

  ```bash
  .venv/bin/python /mnt/ext_ssd/litnicelm/tinystories/exports/verification_20261125/official_valid_loss.py $X $F /mnt/ext_ssd/litnicelm/tinystories/tinystories-v2-official-valid-spm4096_tokenized_dataset.bin
  ```

## C21: v2 greedy generation matches PyTorch in FP32; card samples

- **Claim:** For the prompts "Once upon a time", "One day, a little dog
  named Max" and "Lily and Ben went to the park", 200 greedy tokens each,
  `litnicelm infer --temp 0` in FP32 and the PyTorch reference in FP32 on
  the v2 export produce identical text (3 of 3); the smallest top-1 minus
  top-2 probability margin over the 600 steps is 0.00066. The card's greedy
  samples are these outputs (samples 1 and 2 cut at the first
  `<|endoftext|>`). Its sampled samples are `litnicelm infer` in FP32 with
  temperature 0.8, top-p 0.95, top-k 0, seed 12345, 200 tokens (samples 2
  and 3 cut at the first `<|endoftext|>`); two runs per prompt gave
  identical text.
- **Conditions:** LitniceLM FP32 from `$T/tsfull_fp32_infer.yaml` (the
  training config with `precision: fp32` and `preset: portable_fused`).
  Prompt ids from `litnicelm encode`; the PyTorch loop mirrors
  `generate_text`. `bf16_mixed` greedy decoding was not compared for v2.
  Sampled text depends on LitniceLM's sampler (`std::mt19937`,
  `std::discrete_distribution`), so other implementations do not reproduce
  it; its reproducibility was checked on one machine.
- **Standard:** Token-by-token comparison with PyTorch FP32 greedy decoding
  on the exported weights; `cmp` of repeated sampled runs.
- **Evidence:** `$T/greedy_parity_fp32.json`, `$T/greedy_parity_fp32.log`,
  `$K/samples/text_{1,2,3}_{a,b}.txt`.
- **Re-verified (2026-12-24):** with the CUDA backend's GEMM projections
  and FFN and `attention: fused_inplace` in place of `preset: portable_fused`
  (same export and prompts), FP32 greedy text again matches PyTorch FP32 (3 of 3; smallest margin 0.00066), and
  LitniceLM's text is identical to the text recorded above. Evidence:
  `/mnt/ext_ssd/litnicelm/verify_public_20261224/` (`README.md`, `run.sh`).
- **Reproduce:** the greedy commands in `$T/README.md`, and

  ```bash
  ./build/litnicelm infer --config $K/samples/tsfull_fp32_infer.yaml --prompt "Once upon a time" --max_new 200 --temp 0.8 --top_p 0.95 --seed 12345
  ```

## C22: GELU (tanh form) FFN activation; ReLU unchanged

- **Note (2026-12-02):** the FFN class names and `model_algo.ffn` variants in
  this entry are those of its commit; since C23 there is one FFN,
  `FeedForward`, and `model_algo.ffn` is deprecated.
- **Claim:** With `model.activation: gelu_tanh`, the FFN computes
  `gelu(x W1 + b1) W2 + b2` with GPT-2's GELU (tanh form, Hugging Face
  `gelu_new`). It works with the reference and `fused_linear` FFNs and every
  preset, on the CPU, OpenBLAS and CUDA backends, and in fp32 and bf16_mixed
  (CUDA). For a GPT-2-shaped FFN (d_model 768, d_ff 3072, 2 x 64 tokens), one
  training forward and backward matches the same FFN in PyTorch float64
  (`torch.nn.functional.gelu(approximate="tanh")`, autograd). The error, as
  max |difference| / max |PyTorch| over out, dx, dW1, db1, dW2 and db2, is at
  most 2.2e-6 (CPU fp32), 6.0e-7 (OpenBLAS fp32), 4.1e-6 (CUDA fp32) and
  6.5e-3 (CUDA bf16_mixed). During training the fused GELU FFN keeps one more
  temp slice of `B * S * d_ff` activations per layer than the ReLU fused FFN;
  inference keeps no extra memory. With the default `relu`, results are
  unchanged against the build of commit af06e9c:
  - On CPU, the public CPU config's epoch losses and final checkpoint are byte
    for byte the same.
  - On CUDA, the forward pass is identical: top-5 logits and greedy text of
    that checkpoint under the public CUDA config in fp32 and bf16_mixed, and
    under the `portable_fused` and `max_fused` presets.
  - CUDA training itself is not run-to-run deterministic, at the baseline
    either.
- **Conditions:** Source at the commit being described. Recorded 2026-12-01
  on x86_64 with GCC 14.2.0 (Release), an RTX 4070 Laptop GPU and cuBLAS
  12.2.5.6, with PyTorch 2.15.0+cpu.
  - The ReLU golden values hold only on that platform; the test skips
    elsewhere.
- **Verification basis:** ctest `gelu_ffn_torch` (the PyTorch comparison),
  `gelu_ffn_*` (fused against reference FFN, forced fallback, config
  validation, temp-arena layout, allocation and report), `backend_ops_*`
  (GELU op values, finite-difference gradient) and `relu_regression` (the
  activation in the checkpoint, and ReLU against the baseline's golden
  values). The memory delta was measured as the temp arena of 2 layers, 64
  tokens, `d_ff` 64, bf16_mixed: 274,496 B (relu), 290,880 B (gelu_tanh),
  307,264 B (reference FFN, gelu_tanh).
- **Evidence:** `tests/gelu_ffn_torch_check.py`, `tests/gelu_ffn_test.cpp`,
  `tests/backend_ops_test.cpp`, `tests/relu_regression.sh`,
  `tests/golden/relu_regression.txt`. The runs are on the external SSD under
  `gelu_baseline/`:
  - `run1/` and `run2/`: baseline training runs.
  - `fwd_base1/`: baseline forward records.
  - `gelu_run1/`: GELU training on every backend and preset.
  - `mem/`: the temp-arena measurement.
  - `paths/`: op counts and plan logs per precision.
- **Reproduce (historical, at commit 62abee3):** the figures belong to the
  source of that commit, not to later trees. Re-run there on 2026-12-24 with
  the same figures (GELU 2.20e-6, 6.04e-7, 4.14e-6, 6.49e-3; evidence
  `/mnt/ext_ssd/litnicelm/verify_public_20261224/c22_c23_at_62abee3/`).

  ```bash
  git checkout 62abee3
  cmake -S . -B build -DLITNICELM_TORCH_PYTHON=<python with numpy and torch>
  cmake --build build -j
  ctest --test-dir build -R 'gelu_ffn|backend_ops|relu_regression' --output-on-failure
  ```

## C23: One FFN (FeedForward) for ReLU and GELU; results unchanged

- **Claim:** Every model uses the same FFN, `FeedForward`,
  `out = act(x W1 + b1) W2 + b2` with `act` from `model.activation` (relu or
  gelu_tanh), built only from the backend's linear ops.
  `model_algo.ffn` still parses but is ignored.
  - For a GPT-2-shaped FFN (d_model 768, d_ff 3072, 2 x 64 tokens), one
    training forward and backward matches the same FFN in PyTorch float64
    (autograd). The error, as max |difference| / max |PyTorch| over out, dx,
    dW1, db1, dW2 and db2, is at most, for ReLU: 1.7e-6 (CPU fp32), 4.9e-7
    (OpenBLAS fp32), 6.9e-7 (CUDA fp32), 5.4e-3 (CUDA bf16_mixed); for GELU:
    2.2e-6, 6.0e-7, 4.1e-6 and 6.5e-3. For ReLU, the differences in dx, dW1
    and db1 that elements at the kink (|h| below 1e-5 of max |h| in fp32,
    1e-3 in bf16_mixed) can cause are excluded first.
  - Against the build before this change (commit f504271), CPU and OpenBLAS
    training is byte for byte the same, losses and final checkpoints, for
    every former FFN variant (reference, fused_bias_relu,
    inplace_fused_bias_relu, fused_linear) and preset with ReLU, and for
    every combination that ran at the baseline with GELU (fused_bias_relu
    and inplace_fused_bias_relu rejected GELU there; they now train to the
    same checkpoint as the others). On CUDA the
    forward records of the public configs are identical; CUDA training
    losses stay within the baseline's own run-to-run spread (about 0.005).
  - Training temp memory per layer: two FFN slices of `B * S * d_ff`
    (`ffn.h`, `ffn.da`), plus `ffn.a` with GELU. Before, every FFN also had
    the unused transposes `ffn.aT` (`d_ff * B * S`) and `ffn.xT`
    (`d_model * B * S`), and the reference and fused_bias_relu FFNs also
    `ffn.a` and `ffn.dh` (and `ffn.a` at inference). Inference keeps only
    `ffn.h`.
- **Conditions:** Source at the commit being described. Recorded 2026-12-02
  on x86_64 with GCC 14.2.0 (Release), an RTX 4070 Laptop GPU and cuBLAS
  12.2.5.6, with PyTorch 2.15.0+cpu.
- **Verification basis:** ctest `gelu_ffn_torch` (PyTorch, ReLU and GELU),
  `gelu_ffn_*` (fused against forced fallback per activation and precision,
  config including the deprecated keys, temp-arena layout, allocation and
  report) and `relu_regression`. The regression harness
  (`gelu_baseline/ffn_regress.sh`, 23 cases per activation) was run on the
  baseline and on the new build. Temp arena of 2 layers, 64 tokens, `d_ff`
  64, bf16_mixed, before and after: relu 274,496 B (fused_linear,
  inplace_fused_bias_relu) and 307,264 B (reference, fused_bias_relu) before,
  249,920 B after; gelu_tanh 290,880 B (fused_linear) and 307,264 B
  (reference) before, 266,304 B after.
- **Evidence:** `tests/gelu_ffn_torch_check.py`, `tests/gelu_ffn_test.cpp`,
  `tests/relu_regression.sh`. The runs are on the external SSD under
  `ffn_single/`:
  - `base_relu/`, `base_gelu/`: harness at the baseline;
    `s2_relu/`, `s2_gelu/`: harness with FeedForward.
  - `s7_relu/`, `s7_gelu/`: harness without `ffn.aT` / `ffn.xT`.
  - `mem_before/`, `mem_final/`: the temp-arena measurement.
  - `s5_torch.txt`: the PyTorch comparison.
- **Reproduce (historical, at commit 62abee3):** the figures belong to the
  source of that commit, not to later trees. Re-run there on 2026-12-24 with
  the same figures (ReLU 1.69e-6, 4.92e-7, 6.85e-7, 5.41e-3; GELU as C22; evidence
  `/mnt/ext_ssd/litnicelm/verify_public_20261224/c22_c23_at_62abee3/`).

  ```bash
  git checkout 62abee3
  cmake -S . -B build -DLITNICELM_TORCH_PYTHON=<python with numpy and torch>
  cmake --build build -j
  ctest --test-dir build -R 'gelu_ffn|relu_regression' --output-on-failure
  ```

## C24: Shared per-layer work buffers; peak memory vs PyTorch

- **Claim:** Training temp buffers that live only within one layer's forward
  or backward call (`attn_out`, `ffn_out`, `dln2`, `dy_ln2`, `dy_total`,
  `dln1`, `dx_ln1`, `ffn.da` and the attention slices with
  `SliceLifetime::Op`) are laid out once and shared by all layers;
  `bw.d_prev` alternates between two buffers; the unused `bw.XnT` is gone.
  Results are unchanged.
  - **Peak GPU memory per process** (CUDA context included; restated
    2026-12-24 on `run_005655`, the figures before are superseded): BF16
    `fused_inplace` 286 MiB vs PyTorch best compiled 340 MiB (0.84×), FP32
    `fused_inplace` 346 MiB vs 356 MiB (0.97×). Managed arenas: 132.5 MiB
    (BF16) and 200.3 MiB (FP32).
  - At the change (2026-12-02), managed arenas before → after: BF16 `max_fused`
    118.6 → 94.6 MiB (−24.0), FP32 `portable_fused` 284.3 → 200.3 MiB
    (−84.0), exactly the sizes of the removed per-layer copies. With the FFN
    consolidation (C23) the arenas fell from C8's 128.6 and 304.3 MiB.
  - Against the build before this change (commit 67af95d): CPU and OpenBLAS
    training is byte for byte the same, per-step losses (17 digits) and final
    checkpoint, for attention `unfused` and `fused_inplace` and presets
    `unfused` and `portable_fused`, at 2 and 3 layers (16 cases). On CUDA the
    forward records (top-5 logits for three prompts, 40 greedy characters)
    are identical for `fused_inplace`, `fused_inplace_multistream` and
    `portable_fused` in fp32 and bf16_mixed and for `max_fused`. CUDA fp32
    training losses stay within the baseline's run-to-run spread (about
    1e-6 per step). CUDA bf16_mixed training on this tiny config varies by
    up to 0.8 per step between runs of the same build, so it was compared
    as distributions over 10 runs per build and config: per-run mean losses
    overlap, Mann-Whitney p 0.05–1.0 over 8 comparisons. Training with
    `model_algo.debug_guards` passes (4 attention configs).
- **Conditions:** Peak memory: the shared conditions (C6–C10), median of 3
  processes in `run_005655`, both engines in the same run. The change
  itself was measured in the gate runs (median of 5 processes). Source as
  committed; the measured branch build (`run_203530`) differs from it only by
  the deletion of an unused function and a formatting revert. The CPU
  byte-identity and ctest were rerun on the committed source. Recorded
  2026-12-02 on x86_64 with GCC 14.2.0 (Release), an RTX 4070 Laptop GPU,
  cuBLAS 12.2.5.6.
- **Standard:** As C8 for memory; byte comparison for CPU; for CUDA bf16
  training, a two-sided Mann-Whitney U test on per-run mean losses.
- **Evidence:** [`run_005655_results.json`](../evidence/run_005655_results.json)
  (peak memory, both engines), [`run_203530_gate_results.json`](../evidence/run_203530_gate_results.json)
  (this change), [`run_215458_gate_results.json`](../evidence/run_215458_gate_results.json)
  (commit 67af95d, same day), [`run_180749_results.json`](../evidence/run_180749_results.json)
  and [`run_171617_results.json`](../evidence/run_171617_results.json) (PyTorch). Comparison harness and logs on the external SSD under
  `shared_temp/` (`compare.sh`, `cpu_final.log`, `fwd.log`, `cudatrain.log`,
  `cudanull.log`, `many.log`, `many2.log`, `guards.log`).
- **Reproduce:**

  ```bash
  ctest --test-dir build --output-on-failure
  bash shared_temp/compare.sh cpu   # also fwd, cudatrain, many, guards
  cd tools && LITNICELM_WORK_ROOT=<work root> ../.venv/bin/python -m vs_bench.gate \
    --baseline <run_165719_gate_results.json> --pytorch-reference ../evidence/run_171617_results.json
  ```

## Reasoning world: shared conditions (C25-C30)

These entries back [REASONING_WORLD.md](REASONING_WORLD.md).

- **Data:** generator and datasets from commit d57fe0a
  (`tools/reasoning_world/generate.py`, `make_datasets.py`), clean. Data
  manifest `$D/manifest.json`, sha256
  `6530366888390456ba2f900937382547f5474a089e6ee2706aec0d96180536c3`. It
  records the sha256 of every data file, among them:
  - `reasoning_train.bin`: `46045f34…e5654e`
  - `mixed_train.bin`: `4bb9de1f…3a7c5ac9`
  - `test_in.jsonl`: `3cbe121d…3d3514`
  - `test_deep.jsonl`: `1aba08dd…8cacdc`
  - `test_names.jsonl`: `531d0929…a215fa`
  - `test_noise.jsonl`: `bfbf6ce3…a4d8`
  - `test_crosstalk.jsonl`: `cdf3be5f…e5d74cde`
- **Scorer:** `tools/reasoning_world/eval.py` at 55a2b45 (the file is
  unchanged since 4a3f172). Every result below records `scorer_commit`
  55a2b45 in its `results.json`. The scratch epochs were rescored with it
  from their saved outputs (`--rescore`); epoch 10 is identical to its
  f6209c3 scoring. Exceptions: the step-4b `so` and `gold_chain` probes
  were scored by 8fb7fc1 plus the uncommitted change later committed as
  f6209c3, and the scratch `template` probe by f6209c3 plus the change
  committed as 4a3f172.
- **Models:** tsfull's architecture and tokenizer (C19), `bf16_mixed`,
  `max_fused`, AdamW (0.9, 0.95, weight decay 0), steps of 4 × 16 × 512
  tokens, cosine to 10% of the peak learning rate, 1% validation split.
  - **scratch:** `conf/local/reasoning/scratch_tsfull_arch.yaml`; LR 6e-4,
    300 warm-up steps, 20 epochs of 595 steps on `reasoning_train.bin`;
    epoch 10 is the designated baseline.
  - **scratch_mixed:** `scratch_mixed.yaml`; the same settings on
    `mixed_train.bin` (702 steps per epoch); epoch 3 selected.
  - **ft_lr1e-4:** `ft_lr1e-4.yaml`; `checkpoint.source` (recorded as
    `training.init_from`) = tsfull's best
    checkpoint (sha256 `04a549e2…e1fff83`, logged at the run start); LR
    1e-4, 100 warm-up steps, 10 epochs of 702 steps on `mixed_train.bin`;
    epoch 3 selected.
  - **ft_lr3e-4:** the same as ft_lr1e-4 with LR 3e-4; epoch 1 selected.
  - **Selection:** scratch_mixed, ft_lr1e-4 and ft_lr3e-4 used the lowest
    validation loss among the saved epochs, fixed before any test result was
    read (`$R/step6_logs/selected.json`).
  - **Builds:** scratch was trained with a build of 330345f, the fine-tunes
    and scratch_mixed with a build of 55a2b45. The runs record no Git commit.
  - **Configs:** the configs are untracked.
- **Runs:** single seed, one run per model. NVIDIA GeForce RTX 4070 Laptop
  GPU. Greedy decoding (`infer_batch`, temperature 0, up to 120 new tokens).
- **Evidence roots:** `$R=/mnt/ext_ssd/litnicelm/reasoning`, `$D=$R/data`,
  `$E=$R/eval`. Each eval directory holds `results.json`,
  `predictions.jsonl`, `prompts.txt` and `outputs.txt`.
  - Step reports: `/mnt/ext_ssd/litnicelm/responses/reasoning-world-step{2,4b,4c,6}_*.md`.
  - The step-6 tables are made by
    `/mnt/ext_ssd/litnicelm/responses/reasoning-world-step6-report_step6_20261209-195120.py`.
- **Reproduce:** not possible from a fresh clone (data, checkpoints and run
  scripts are on the external SSD). The commands are in REASONING_WORLD.md,
  "Reproduce".

## C25: Reasoning-world datasets with verified shortest proofs and no overlap

- **Claim:** The training set has 200,000 examples, at 1–3 hops and 3–6
  distractors. The five test sets are:
  - test_in: 3,000 examples;
  - test_deep: 3,000 examples, at 4–6 hops;
  - test_names: 1,500 examples, with six unseen people and an unseen room;
  - test_noise: 1,500 examples, with 7–9 distractors;
  - test_crosstalk: 1,000 examples, each preceded by a related example.

  Every example passes the generator's independent self-check: all worlds
  consistent with the story agree on the answer, and no shorter set of
  sentences proves it. The exact story overlap is 0 for every pair of sets.
  mixed_train adds 16,771 TinyStories stories, 15.3% of its tokens.
- **Conditions:** Shared conditions above. "Hops" is the length of the
  shortest proof under the generator's `Reasoner` rules (sound, not complete;
  see `tools/reasoning_world/README.md`).
- **Standard:** The generator's `Checker` on every written example. Overlap
  counts and token statistics are from `make_datasets.py`.
- **Evidence:** `$D/manifest.json` (`exact_story_overlap`, `tokens`,
  `sets`), `$D/baselines.json`.
- **Reproduce:**

  ```bash
  export LITNICELM_WORK_ROOT=/mnt/ext_ssd/litnicelm
  REPO=$PWD; git worktree add /tmp/rw d57fe0a && cd /tmp/rw
  tools/reasoning_world/make_datasets.py --out /tmp/rw_data --litnicelm $REPO/build/litnicelm \
    --base-config $REPO/conf/local/tinystories/tsfull_spm4096_seq512_l8_d512_b16x4_rope_val_cosine_e1_16mix_max_fused.yaml
  sha256sum /tmp/rw_data/*.jsonl /tmp/rw_data/*.bin   # compare with $D/manifest.json "files"
  ```

## C26: In-distribution multi-hop questions are solved from scratch

- **Claim:** The scratch model at epoch 10 scores, answer accuracy / valid
  chain (event level):

  | test set | accuracy | valid chain |
  |---|---|---|
  | test_in | 99.3% | 98.8% |
  | test_crosstalk | 99.5% | 99.2% |
  | test_noise | 90.2% | 81.6% |

  On test_in, ft_lr1e-4 scores 99.4% / 98.9% and scratch_mixed 97.6% /
  95.9%.
- **Conditions:** Shared conditions above; greedy decoding.
- **Standard:**
  - The answer must equal the gold answer.
  - A chain is valid if its sentences, parsed to events, are story events
    that prove the answer (`eval.py`, `chain_valid_events`).
- **Evidence:** `$E/scratch_e10_rescored_55a2b45/results.json`,
  `$E/ft_lr1e-4_e3/results.json`, `$E/scratch_mixed_e3/results.json`.
- **Reproduce:**

  ```bash
  python3 tools/reasoning_world/eval.py --config conf/local/reasoning/scratch_tsfull_arch.yaml \
    --tests $D/test_in.jsonl $D/test_deep.jsonl $D/test_names.jsonl $D/test_noise.jsonl $D/test_crosstalk.jsonl \
    --rescore $E/scratch_e10 --out $E/scratch_e10_rescored_55a2b45
  ```

## C27: Story pretraining makes unseen names work: 17.5% / 27.5% → 84.9%

- **Claim:** On test_names (1,500 items), answer accuracy is:
  - scratch: 17.5%, with 0.0% valid chains;
  - scratch_mixed: 27.5%, with 2.5% valid chains;
  - ft_lr1e-4: 84.9%, with 66.8% valid chains.

  By question kind:

  | question kind | scratch | scratch_mixed | ft_lr1e-4 |
  |---|---|---|---|
  | Where is the <object>? | 50.5% | 68.8% | 85.9% |
  | Where is <person>? | 0.0% | 8.9% | 80.0% |
  | Who has the <object>? | 0.0% | 2.6% | 88.7% |

  The share of outputs that contain a training name (Lily, Tom, Mia, Ben,
  Sam, Anna; none occurs in the test stories) is 100% for scratch, 96.9% for
  scratch_mixed and 16.8% for ft_lr1e-4.
- **Conditions:** Shared conditions above. One seed per model. Training uses
  only six names.
- **Standard:** As C26. A training name is counted when the generated text
  contains it as a capitalized word.
- **Evidence:** the `results.json` and `predictions.jsonl` of
  `$E/scratch_e10_rescored_55a2b45`, `$E/scratch_mixed_e3` and
  `$E/ft_lr1e-4_e3`; `reasoning-world-step6_20261209-195120.md` section 3.
- **Reproduce:**

  ```bash
  python3 tools/reasoning_world/eval.py --config conf/local/reasoning/ft_lr1e-4.yaml \
    --checkpoint $R/checkpoints/ft_lr1e-4_e3.ckpt \
    --tests $D/test_in.jsonl $D/test_deep.jsonl $D/test_names.jsonl $D/test_noise.jsonl $D/test_crosstalk.jsonl \
    --out $E/ft_lr1e-4_e3
  python3 /mnt/ext_ssd/litnicelm/responses/reasoning-world-step6-report_step6_20261209-195120.py /tmp/step6_tables.md
  ```

## C28: Story pretraining speeds up learning

- **Claim:** test_in answer accuracy by epoch:

  | model | epoch 1 | epoch 3 | epoch 10 |
  |---|---|---|---|
  | scratch | 45.0% | 75.5% | 99.3% |
  | scratch_mixed | 75.2% | 97.6% | 99.4% |
  | ft_lr1e-4 | 91.0% | 99.4% | 99.7% |

  ft_lr1e-4 reaches scratch's epoch-10 accuracy at epoch 3.
- **Conditions:** Shared conditions above. An epoch is 595 steps for
  scratch and 702 for the mixed-data runs. The learning-rate schedules
  differ: 20-epoch cosine for the scratch runs, 10-epoch for the fine-tune.
- **Standard:** As C26, on checkpoint copies taken after each listed epoch.
- **Evidence:** `$E/scratch_e{1,3,10}_rescored_55a2b45`,
  `$E/scratch_mixed_e{1,3,10}`, `$E/ft_lr1e-4_e{1,3,10}` (`results.json`).
- **Reproduce:** the `eval.py` command of C27 for each checkpoint copy
  `$R/checkpoints/<run>_e<epoch>.ckpt`.

## C29: No gain on depth; beyond training depth the written chain is compressed

- **Claim:** On test_deep (4–6 hops, 3,000 items), answer accuracy / valid
  chain is:
  - scratch: 89.5% / 0.0%;
  - scratch_mixed: 85.3% / 1.5%;
  - ft_lr1e-4: 84.1% / 6.7%.

  The scratch model writes at most 3 chain sentences for 100% of items (3
  sentences for 89.7%). Its correct answers split into 36.8% of items with
  invented events in the chain and 52.8% with real events that do not prove
  the answer. Probes on scratch epoch 10, on test_deep:
  - without a chain ("A: So"): 47.0%;
  - the first word after "A: So the <object> is in the" (or "A: So <person>
    is in the"): 56.6%, against chance 27.2%;
  - given the gold chain: 92.8% (100%, 90.6% and 87.8% at 4, 5 and 6 hops).
- **Conditions:** Shared conditions above. Training chains have at most 3
  hops. Scorer commits as noted in the shared conditions.
- **Standard:** As C26. Chance for the template probe is the mean over items
  of 1 / (number of distinct candidate rooms or people in the story).
  Sentence counts are the parsed `chain` field of `predictions.jsonl`.
- **Evidence:** `$E/scratch_e10_rescored_55a2b45`, `$E/scratch_mixed_e3`,
  `$E/ft_lr1e-4_e3`, `$E/scratch_e10_so`, `$E/scratch_e10_template`,
  `$E/scratch_e10_gold_chain`;
  `reasoning-world-step4b_20261209-161627_tables.md`,
  `reasoning-world-step4c_20261209-162123_table.md`.
- **Reproduce:**

  ```bash
  for m in so gold_chain template; do
    python3 tools/reasoning_world/eval.py --config conf/local/reasoning/scratch_tsfull_arch.yaml \
      --checkpoint $R/checkpoints/scratch_tsfull_arch_e10.ckpt --prefill $m \
      --tests $D/test_in.jsonl $D/test_deep.jsonl $D/test_noise.jsonl --out $E/scratch_e10_$m
  done
  ```

## C30: Fluency cost of the fine-tune: +6.5% bits per byte

- **Claim:** On the official `TinyStoriesV2-GPT4-valid.txt` (5,832,704
  tokens, 22,500,859 bytes scored):

  | model | mean loss per token | bits per byte |
  |---|---|---|
  | tsfull | 1.1162721 | 0.4175 (reproducing C20) |
  | ft_lr1e-4, epoch 3 | 1.1891185 | 0.4447 (+6.5%) |
  | ft_lr3e-4, epoch 1 | 1.2377207 | 0.4629 (+10.9%) |
- **Conditions:** As C18/C20:
  - `bpb_spm.py` on the `litnicelm export` safetensors;
  - FP32, TF32 off;
  - windows of 512 at stride 512, batches of 16;
  - text sha256 `6874bae9…c0585d`, tokenized file `2186435d…eac493a5`.

  Exports, by `model.safetensors` sha256:
  - ft_lr1e-4: `cfd324c1a30c5edf50655b8d4596898280b12fe0e9ed1a3f4be31895696b0354`;
  - ft_lr3e-4: `1b5826325e51d0121f089f6d6654c7d03d27daceb0beffba38fd7a681cdd4650`.
- **Standard:** PyTorch cross-entropy summed over the scored tokens, divided
  by the UTF-8 bytes they cover × ln 2.
- **Evidence:** `$R/fluency_step6/{tsfull,ft_lr1e-4_e3,ft_lr3e-4_e1}_bpb.json`,
  `$R/fluency_step6/inputs_sha256.txt`, greedy samples
  `$R/fluency_step6/*_sample_{1,2,3}.out`.
- **Reproduce:**

  ```bash
  bash $R/step6_logs/fluency_step6.sh
  ```

## C31: The base model scores 0% zero-shot on the reasoning test sets

- **Claim:** tsfull (C19), given the same prompts as C26-C29 with greedy
  decoding, gives no parseable answer on any of the five test sets (10,000
  items; 100% unparseable): it continues as a story ("I found it!", "I have
  the ball."). With the template probe (the next word after "A: So the
  <object> is in the" / "A: So <person> is in the" / "A: So"), it scores
  23.8% on test_in, 20.0% on test_deep and 21.5% on test_noise, below chance
  (31.5%, 27.2%, 28.6%); 0.0% on "Who has".
- **Conditions:** Shared conditions C25-C30; config
  `conf/local/tinystories/tsfull_..._max_fused.yaml` (`bf16_mixed`); scorer
  eval.py as at 4a3f172 (results record scorer_commit dbe2b53).
- **Standard:** As C26; template chance as C29.
- **Evidence:** `$E/tsfull/results.json`, `$E/tsfull_template/results.json`,
  `/mnt/ext_ssd/litnicelm/responses/tsfull-vs-ft-e10_20261209-223043.md`.
- **Reproduce:**

  ```bash
  python3 tools/reasoning_world/eval.py --config conf/local/tinystories/tsfull_spm4096_seq512_l8_d512_b16x4_rope_val_cosine_e1_16mix_max_fused.yaml \
    --tests $D/test_in.jsonl $D/test_deep.jsonl $D/test_names.jsonl $D/test_noise.jsonl $D/test_crosstalk.jsonl --out $E/tsfull
  python3 tools/reasoning_world/eval.py --config <same> --prefill template \
    --tests $D/test_in.jsonl $D/test_deep.jsonl $D/test_noise.jsonl --out $E/tsfull_template
  ```

## C32: The reasoning fine-tune's export; FP32 greedy matches PyTorch; card samples

- **Claim:** `litnicelm export` of `ft_lr1e-4_e3.ckpt` gives
  `model.safetensors` sha256
  `cfd324c1a30c5edf50655b8d4596898280b12fe0e9ed1a3f4be31895696b0354`
  (29,414,400 F32 parameters; the same bytes as the C30 export). For the
  card's reasoning prompt (test_in-00007) and "Once upon a time", 200 greedy
  tokens each, `litnicelm infer --temp 0` in FP32 and the PyTorch reference
  in FP32 produce identical text (2 of 2); the smallest top-1 minus top-2
  probability margin is 0.00012. The card's answer and story sample are
  these outputs (cut at the first `<|endoftext|>`).
- **Conditions:** LitniceLM FP32 from `$V/ft_lr1e-4_e3_fp32_infer.yaml`
  (`ft_lr1e-4.yaml` with `precision: fp32`, `preset: portable_fused`, the
  epoch-3 checkpoint). Prompt ids from `litnicelm encode`; PyTorch ids
  decoded with the `spm.vocab` piece table; TF32 off. Build of ece582f.
- **Standard:** Token-by-token text comparison, as C21.
- **Evidence:** `$V = $R/hf_verification_20261210/`, `$X = $R/hf_ft_lr1e-4_e3_20261210/` (the export)
  (`greedy_parity_fp32.json`, `.log`, `prompt_{1,2}.{txt,bin}`),
  `/mnt/ext_ssd/litnicelm/reasoning/hf_verify_export_20261210.txt`,
  `/mnt/ext_ssd/litnicelm/reasoning/hf_card_20261210/upload_files_sha256.txt`.
- **Re-verified (2026-12-24):** with the CUDA backend's GEMM projections
  and FFN and `attention: fused_inplace` in place of `preset: portable_fused`
  (same export and prompts), FP32 greedy text again matches PyTorch FP32 (2 of 2; smallest margin 0.00012), and
  LitniceLM's text is identical to the text recorded above. Evidence:
  `/mnt/ext_ssd/litnicelm/verify_public_20261224/` (`README.md`, `run.sh`).
- **Reproduce:**

  ```bash
  ./build/litnicelm export --config conf/local/reasoning/ft_lr1e-4.yaml --checkpoint $R/checkpoints/ft_lr1e-4_e3.ckpt --out $X
  .venv/bin/python tools/hf_upload/verify_export.py $X
  for i in 1 2; do ./build/litnicelm encode --config $V/encode_prompt_$i.yaml; done
  .venv/bin/python -I $V/greedy_parity.py $X $V/ft_lr1e-4_e3_fp32_infer.yaml \
    $LITNICELM_WORK_ROOT/tinystories/tinystories-v2-spm4096/spm.vocab $V/greedy_parity_fp32.json 200 \
    "$V/prompt_1.bin:$(cat $V/prompt_1.txt)" "$V/prompt_2.bin:Once upon a time"
  ```

## C33: Training throughput with the accel 0.1.0 release overlay

- **With a release overlay:** the backend overlay library (`.so`) of the
  release
  [`accel-v0.1.0`](https://github.com/leonidpur/litnicelm/releases/tag/accel-v0.1.0)
  (sha256 `9c4f2be1d08cbc8fc79fb8e437ad12c63370e26698cf7a97435cc6e21462c543`),
  loaded through `backend.overlays`. It is licensed separately (its
  release's LICENSE).
- **Claim:** With that overlay, LitniceLM trains at 121,531 tokens/s in FP32
  (`preset:portable_fused`): 1.04× the best compiled PyTorch mode
  (`max-autotune`, 117,229) and 1.14× best eager PyTorch (loss read at end,
  106,146). In BF16 (`preset:max_fused`) it trains at 336,107 tokens/s: on
  par with the best compiled PyTorch mode (`max-autotune`, 336,038; 1.00×)
  and 2.51× best eager PyTorch (133,979).
- **Conditions:** The C6-C10 shared conditions, except:
  - Run `run_223025` (2026-12-25). LitniceLM is a Release build of git
    96c5f0f plus that day's uncommitted `tools/vs_bench` changes, which add
    the overlay settings (`git_dirty: true`).
  - Only these two LitniceLM rows were measured. PyTorch ran every mode, as in
    the shared conditions.
  - Ranges over 3 processes:
    - FP32: LitniceLM 121,324–121,583; PyTorch `max-autotune`
      117,085–117,362. The ranges do not overlap.
    - BF16: LitniceLM 335,975–336,635; PyTorch `max-autotune`
      327,864–338,523. The ranges overlap, so no lead is claimed.
  - PyTorch BF16 `max-autotune` is 1.9% above its `run_005655` figure
    (329,910). PyTorch's other best rows (FP32 `max-autotune`, both eager rows
    read at end) are within 0.2% of their `run_005655` figures.
  - Peak GPU memory per process (as C8): BF16 258 MiB vs PyTorch best
    compiled 340 MiB (0.76×); FP32 350 vs 356 MiB (0.98×).
  - MFU (C9 formula): 28.3% FP32 and 39.2% BF16; PyTorch best compiled 27.3%
    and 39.2%.
  - Every process ran at 1500 MHz with no host-state flag.
  - Final training losses are within 0.02 of LitniceLM's (LitniceLM
    3.6205–3.6214, PyTorch 3.6171–3.6178).
  - LitniceLM's steady-state figure agrees within 0.5% with the epoch
    differential in both rows.
- **Standard:** as C6.
- **Evidence:** [`run_223025_results.json`](../evidence/run_223025_results.json):
  spec, environment with versions and `backend_overlays` (file, sha256,
  plugin name and version), and every measured row. The per-process logs
  and PyTorch request files are kept outside the repository with the raw
  benchmark data.
- **Reproduce (with a release overlay):** the C6 setup
  ([COMPARISON.md](COMPARISON.md#reproduce)), then download and check the
  asset, and run vs_bench with it. The libraries listed in the release
  manifest (`manifest.json`, `needed`) must be found by the loader. Directories
  given in `LITNICELM_BENCH_LIBRARY_PATH` are added for the LitniceLM
  processes only; the PyTorch workers keep their own environment.

  ```bash
  mkdir -p "$LITNICELM_WORK_ROOT/downloads/accel-v0.1.0"
  cd "$LITNICELM_WORK_ROOT/downloads/accel-v0.1.0"
  gh release download accel-v0.1.0 --repo leonidpur/litnicelm
  sha256sum -c ./*.so.sha256
  cd <repository>/tools
  LITNICELM_BENCH_OVERLAY="$(ls "$LITNICELM_WORK_ROOT"/downloads/accel-v0.1.0/*.so)" \
  LITNICELM_BENCH_LIBRARY_PATH=<directories of the libraries listed in the release manifest> \
    ../.venv/bin/python -m vs_bench
  ```

## C34: BF16 training throughput, this repository alone

- **Claim:** In BF16, LitniceLM `fused_inplace` trains at 215,091 tokens/s:
  0.65× the best compiled PyTorch mode (`max-autotune`, 329,910) and 1.60×
  best eager PyTorch (loss read at end, 134,166). The experimental
  `fused_inplace_multistream` trains at 223,282: 0.68× and 1.66×.
- **Conditions:** The C6-C10 shared conditions (run `run_005655`). Ranges
  over 3 processes: `fused_inplace` 215,091–215,146,
  `fused_inplace_multistream` 223,282–223,340; PyTorch `max-autotune`
  329,126–330,015, eager (loss read at end) 132,131–135,875. No range
  overlaps another.
- **Standard:** as C6.
- **Evidence and reproduce:** shared conditions above.
