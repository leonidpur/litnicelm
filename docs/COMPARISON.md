# LitniceLM vs PyTorch

Two questions: does LitniceLM compute the same model as an external
reference, and how fast and memory-hungry is it next to PyTorch?

## Setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Laptop (AD106, 36 SMs, 8 GB), driver 580.95.05, SM clock locked at 1500 MHz |
| Host | Intel Core i7-13620H, Linux 6.14.0-37, on AC, platform profile `balanced` |
| LitniceLM | commit a265035, Release build, CUDA 12.2 (nvcc), cuDNN 9.28.1, cudnn-frontend 1.17.0 |
| PyTorch | 2.15.0+cu132 (CUDA 13.2, cuDNN 9.26), Triton 3.9.0, Python 3.13.3 |
| Model | 4 layers, 4 heads, d_model 256, d_ff 1024, RoPE (and learned positions for parity), vocabulary 512 (SentencePiece) |
| Data | Conan Doyle corpus, 485,847 tokens; validation: 1 of every 10 chunks of 8,192 tokens |
| Training | batch 1 × 1024 tokens, 4 batches per optimizer step, AdamW (β 0.9/0.95, ε 1e-8, weight decay 0.1 on embeddings and matrices), global-norm clip 0.06, LR 6e-4 cosine to 10% after 107 warmup steps |

Config: `conf/bench/doyle_clean_spm512_seq1024_l4_d256_b1_rope_val_cosine_e12_accum4.yaml`
(the learned-position variant replaces `rope` with `learned`).

## Correctness: same weights, same data, same loss

The `vs_bench` parity vertical loads a `litnicelm export` (`model.safetensors`
and `config.json`) into a PyTorch model written from `config.json` alone. It
evaluates exactly the validation windows LitniceLM uses (37 batches, 37,888
tokens), averaging per-batch mean cross-entropy as LitniceLM does.

| checkpoint | evaluated as | PyTorch | LitniceLM | difference |
|---|---|---|---|---|
| RoPE, trained fp32 | fp32 | 2.4341600 | 2.4341600 | 1.4e-8 |
| learned, trained fp32 | fp32 | 3.5777680 | 3.5777678 | 1.6e-7 |
| RoPE, trained bf16_mixed | bf16 autocast | 2.4286395 | 2.4287624 | 1.2e-4 |
| learned, trained bf16_mixed | bf16 autocast | 3.5783493 | 3.5783910 | 4.2e-5 |

The currently configured `vs_bench` run checks the RoPE FP32 case: in
`run_171617`, on a checkpoint retrained from a fresh clone (val loss 2.428959;
the table's 2.4341600 is the earlier checkpoint), the difference is 3.5e-7
with a tolerance of 1e-5. The learned-position and BF16 rows predate the standalone runner and remain historical until they
are represented as explicit parity settings. The BF16 rows compare two
different BF16 implementations and are informational.

```bash
cd tools
../.venv/bin/python -m vs_bench
```

The corpus, export directory, tolerance, and all other conditions are the
hard-coded `SPEC` in `tools/vs_bench/run.py`; there is intentionally no CLI.

## Speed

One locked-clock run (`run_171617`, 2026-12-03, commit a265035, from a fresh
clone as in [Reproduce](#reproduce)) measured every LitniceLM variant and
every PyTorch mode in the same session: 3 processes each, 214 optimizer steps
of 4,096 tokens per process. Results, spec and environment:
[`run_171617_results.json`](../evidence/run_171617_results.json). Claims C6–C10 in
[CLAIMS.md](CLAIMS.md). The previous reference, `run_180749` (2026-11-23,
commit d01241e), gave the same ratios within noise: every PyTorch row moved by
at most 0.5%.

| precision | engine | variant | loss read | tokens/s | range (3 processes) | vs best compiled PyTorch | vs best eager PyTorch | MFU |
|---|---|---|---|---:|---|---:|---:|---:|
| fp32 | LitniceLM | `preset:portable_fused` | every batch | **121,669** | 120,930–121,686 | **1.04×** | 1.15× | 28.4% |
| fp32 | PyTorch | compiled `max-autotune` | at end | 117,136 | 117,110–117,173 | 1.00× | 1.10× | 27.3% |
| fp32 | PyTorch | eager | at end | 106,031 | 105,759–106,058 | 0.91× | 1.00× | 24.7% |
| fp32 | PyTorch | eager | every batch | 100,093 | 99,692–100,136 | 0.85× | 0.94× | 23.4% |
| bf16 | LitniceLM | `preset:max_fused` | every batch | **336,900** | 336,635–337,166 | **1.02× (on par)** | **2.50×** | 39.3% |
| bf16 | PyTorch | compiled `max-autotune` | at end | 329,047 | 328,146–337,190 | 1.00× | 2.45× | 38.4% |
| bf16 | PyTorch | compiled `reduce-overhead` | at end | 328,457 | 328,154–328,604 | 1.00× | 2.44× | 38.3% |
| bf16 | PyTorch | eager | at end | 134,525 | 127,635–134,916 | 0.41× | 1.00× | 15.7% |
| bf16 | PyTorch | eager | every batch | 129,693 | 125,774–131,179 | 0.39× | 0.96× | 15.1% |

- **FP32:** LitniceLM is 4% ahead of PyTorch's best compiled mode; the ranges
  do not overlap.
- **BF16:** on par with compiled PyTorch. The median is 2% higher, but
  PyTorch's `max-autotune` processes reach LitniceLM's range, so no lead is
  claimed. Against eager PyTorch, LitniceLM is 2.50× faster.
- **Loss read.** LitniceLM reads every batch's loss on the host, which
  synchronizes the GPU once per batch. The best PyTorch rows, compiled and
  eager, read the loss only at the end of the run. Reading it every batch
  costs eager PyTorch 6% in FP32 and 4% in BF16 here. The comparison is
  therefore against PyTorch's faster setting.
- **Host state matters for eager PyTorch.** With identical software, PyTorch's
  BF16 eager throughput was ~108k tokens/s on one boot and ~133k on another,
  while FP32 and the CUDA-graph modes did not move. Every process here
  records AC power, platform profile and CPU policy.

### Fusion ladder

Each LitniceLM variant adds one fusion to the previous one.

| variant | attention core | projections and FFN | bf16 tokens/s | fp32 tokens/s |
|---|---|---|---:|---:|
| `unfused` | per-head GEMMs; separate scale, mask and softmax | cuBLAS GEMM; separate bias and activation | 190,660 | 108,651 |
| `fused_inplace` | per-head GEMMs; one fused scaled causal softmax | as above | 221,778 (+16.3%) | 119,030 (+9.6%) |
| `preset:portable_fused` | as above | cuBLASLt fused linear (bias and ReLU in the GEMM epilogue) | 227,858 (+2.7%) | 121,669 (+2.2%) |
| `preset:max_fused` | cuDNN flash attention (no score matrix) | as above | 336,900 (+47.9%) | — (BF16 only) |

`cudnn_flash` alone (with unfused projections and FFN) reaches 323,776 in
BF16: flash attention is the largest single step at this sequence length.

### Memory

Peak GPU memory per process (`nvidia-smi`, sampled every 100 ms), LitniceLM
with the shared per-layer work buffers (2026-12-02, gate run `run_203530`)
against PyTorch from `run_171617` (unchanged from `run_180749`; LitniceLM in
`run_171617` measured the same 258 and 350 MiB). Claim C24 in [CLAIMS.md](CLAIMS.md);
results: [`run_203530_gate_results.json`](../evidence/run_203530_gate_results.json),
[`run_215458_gate_results.json`](../evidence/run_215458_gate_results.json) (the build
before the change).

| precision | LitniceLM | PyTorch best compiled | ratio |
|---|---:|---:|---:|
| bf16 | 258 MiB (`max_fused`) | 340 MiB | 0.76× |
| fp32 | 350 MiB (`portable_fused`) | 356 MiB | 0.98× |

- These figures include each process's CUDA context. The engines load
  different CUDA runtimes (LitniceLM 12.2, PyTorch 13.2), so part of each
  difference is context size.
- LitniceLM's own allocations are still larger. Its managed arenas total
  200 MiB in FP32 and 95 MiB in BF16, against a PyTorch allocator peak of
  59 MiB in its best compiled mode. The two figures are measured differently
  (reserved arenas vs `torch.cuda.max_memory_allocated`).
- Where the reduction since C8 (292 / 454 MiB) came from, as managed-arena
  MiB:

  | precision / variant | C8 build | FFN consolidation | shared work buffers |
  |---|---:|---:|---:|
  | bf16 `max_fused` | 128.6 | -10.0 (118.6) | -24.0 (94.6) |
  | fp32 `portable_fused` | 304.3 | -20.0 (284.3) | -84.0 (200.3) |

  The C8-build column is from gate run `run_165719` (2026-11-29), which has
  the same arena sizes as C8's `run_180749`.

### How it was measured

- **Steady state, both engines.** PyTorch: wall time after 5 warm-up steps;
  compile time excluded. LitniceLM: the wall time of every batch after its
  first 5 optimizer steps. Its first step includes cuDNN graph build and plan
  selection (0.24 s per process for `max_fused`), reported separately, like
  PyTorch's compile time. LitniceLM's figure agrees within 0.4% with an
  independent epoch differential (1 vs 3 epochs, process wall time).
- **Same model, same math.** Both engines train the same model on the same
  data with the same optimizer. TF32 is off in both. BF16 means BF16
  activations with FP32 parameters, optimizer state and GEMM accumulation in
  both. Final training losses agree within 0.005 (LitniceLM 3.6205–3.6216,
  PyTorch 3.6170–3.6183).
- **Fixed conditions.** SM clock locked at 1500 MHz and verified under load
  for every process; host on AC with the `balanced` platform profile, checked
  before the run and recorded for every process.
- **MFU** = tokens/s × F / peak. F = 6N + 12·L·d·S training FLOPs per token
  (the PaLM paper's formula; N = 3,276,800 matmul weights, F = 32.2 M). Peak
  at 1500 MHz: 27.65 TFLOPS for BF16 tensor cores with FP32 accumulate,
  13.82 TFLOPS for FP32 without TF32. The PaLM formula counts attention
  without the causal mask; counting only the unmasked half lowers every MFU
  by about a fifth (LitniceLM 31.6% BF16, 22.8% FP32). Details in C9.

PyTorch implementation: `F.scaled_dot_product_attention(is_causal=True)`
(FlashAttention-2 in BF16, memory-efficient `fmha_cutlass` in FP32),
`torch.optim.AdamW(fused=True)`, `clip_grad_norm_`, `torch.autocast(bfloat16)`
with FP32 master weights for BF16, `torch.compile` in every mode.

### Reproduce

From a fresh clone, on a Linux machine with an NVIDIA GPU, the CUDA Toolkit
and Python 3.13. Every input is rebuilt under `LITNICELM_WORK_ROOT`; nothing
is read from outside the clone and that directory.

```bash
git clone https://github.com/leonidpur/litnicelm && cd litnicelm
export LITNICELM_WORK_ROOT="$HOME/litnicelm-work"      # any empty directory

# 1. LitniceLM with the CUDA plugin and cuDNN: TRY_CUDA.md sections 1 and 4
#    (dependencies, cuDNN 9.28.1 and cudnn-frontend 1.17.0), then
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2. The pinned Python environment (PyTorch 2.15.0, CUDA 13.2)
python3 -m venv .venv
.venv/bin/pip install -r tools/vs_bench/requirements.lock

# 3. The corpus: downloads five Project Gutenberg texts, cleans them and
#    checks each file against the measured corpus's SHA-256
(cd tools && ../.venv/bin/python -m vs_bench.corpus.doyle)

# 4. Tokenizer and tokenized dataset (485,847 tokens)
C=conf/bench/doyle_clean_spm512_seq1024_l4_d256_b1_rope_val_cosine_e12_accum4.yaml
./build/litnicelm tokenizer_training --config "$C"
./build/litnicelm encode --config "$C"

# 5. The parity checkpoint: 12 epochs in FP32, best epoch exported
./build/litnicelm train fresh_new --config "$C"
./build/litnicelm export --config "$C" --out \
  "$LITNICELM_WORK_ROOT/doyle/exports/doyle_clean_spm512_seq1024_l4_d256_b1_rope_val_cosine_e12_accum4_fp32"

# 6. The comparison
cd tools && ../.venv/bin/python -m vs_bench
```

Step 3 records the corpus: The Hound of the Baskervilles (Gutenberg #2852),
The Sign of the Four (#2097), The Valley of Fear (#3289), and two stories cut
from collections, "Charles Augustus Milverton" (#108) and "The Engineer's
Thumb" (#1661). The cleanup rules are in `tools/vs_bench/corpus/doyle.py`.
The tokenized dataset it leads to is byte-identical to the one measured.
Step 5's checkpoint is a new training run, so its weights differ from the
published one (CUDA training is not bitwise reproducible); the parity
vertical only needs both engines to agree on the same export.

Step 6 needs AC power, the `balanced` platform profile and passwordless sudo
for `/usr/bin/nvidia-smi` (clock lock); it checks all three before
measuring. It writes a results JSON (spec, environment, versions, every
row), a markdown report and every child log to
`$LITNICELM_WORK_ROOT/bench/<date>/`.

## Tool status

`tools/vs_bench/` is the maintained comparison workflow. The earlier scripts
under `tools/litnicelm_vs_pytorch/` are retained temporarily as historical
verification material; they are not the documented reproduction path.
