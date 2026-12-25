# LitniceLM vs PyTorch

Two questions: does LitniceLM compute the same model as an external
reference, and how fast and memory-hungry is it next to PyTorch?

## Setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Laptop (AD106, 36 SMs, 8 GB), driver 580.95.05, SM clock locked at 1500 MHz |
| Host | Intel Core i7-13620H, Linux 6.14.0-37, on AC, platform profile `balanced` |
| LitniceLM | Release build of the tree recorded in the results (git 62abee3 with the 2026-12-24 changes), CUDA 12.2 (nvcc) |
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

One locked-clock run (`run_005655`, 2026-12-24) measured every LitniceLM
variant the build runs and every PyTorch mode in the same session: 3
processes each, 214 optimizer steps of 4,096 tokens per process. Results,
spec and environment:
[`run_005655_results.json`](../evidence/run_005655_results.json). Claims C6,
C9, C10 and C24 in [CLAIMS.md](CLAIMS.md). LitniceLM modes that need a fused
op no loaded backend provides are listed by the run as "not measured".

| precision | engine | variant | loss read | tokens/s | range (3 processes) | vs best compiled PyTorch | vs best eager PyTorch | MFU |
|---|---|---|---|---:|---|---:|---:|---:|
| fp32 | LitniceLM | `fused_inplace_multistream` (experimental) | every batch | **120,099** | 119,880–120,099 | **1.03×** | 1.13× | 28.0% |
| fp32 | LitniceLM | `fused_inplace` | every batch | 117,077 | 116,853–117,077 | 1.00× (on par) | 1.10× | 27.3% |
| fp32 | PyTorch | compiled `max-autotune` | at end | 117,119 | 117,119–117,181 | 1.00× | 1.10× | 27.3% |
| fp32 | PyTorch | eager | at end | 106,077 | 105,895–106,178 | 0.91× | 1.00× | 24.7% |
| fp32 | PyTorch | eager | every batch | 100,243 | 100,037–100,452 | 0.86× | 0.94× | 23.4% |
| bf16 | LitniceLM | `fused_inplace_multistream` (experimental) | every batch | 223,282 | 223,282–223,340 | 0.68× | **1.66×** | 26.0% |
| bf16 | LitniceLM | `fused_inplace` | every batch | 215,091 | 215,091–215,146 | 0.65× | 1.60× | 25.1% |
| bf16 | PyTorch | compiled `max-autotune` | at end | 329,910 | 329,126–330,015 | 1.00× | 2.46× | 38.5% |
| bf16 | PyTorch | compiled `reduce-overhead` | at end | 328,286 | 328,075–329,525 | 1.00× | 2.45× | 38.3% |
| bf16 | PyTorch | eager | at end | 134,166 | 132,131–135,875 | 0.41× | 1.00× | 15.6% |
| bf16 | PyTorch | eager | every batch | 130,489 | 130,129–135,171 | 0.40× | 0.97× | 15.2% |

- **FP32:** `fused_inplace` is on par with PyTorch's best compiled mode
  (117,077 vs 117,119; PyTorch's three processes are 0.04–0.09% above
  LitniceLM's median). The
  experimental `fused_inplace_multistream` is 3% ahead; the ranges do not
  overlap.
- **BF16:** LitniceLM is 1.66× eager PyTorch and at 0.68× of compiled
  PyTorch, whose attention is FlashAttention-2 (no score matrix); LitniceLM's
  attention here materializes the score matrix.
- **Loss read.** LitniceLM reads every batch's loss on the host, which
  synchronizes the GPU once per batch. The best PyTorch rows, compiled and
  eager, read the loss only at the end of the run. Reading it every batch
  costs eager PyTorch 5.5% in FP32 and 2.7% in BF16 here. The comparison is
  therefore against PyTorch's faster setting.
- **Host state matters for eager PyTorch.** With identical software, PyTorch's
  BF16 eager throughput was ~108k tokens/s on one boot and ~133k on another,
  while FP32 and the CUDA-graph modes did not move. Every process here
  records AC power, platform profile and CPU policy.

**With the optional accel backend overlay (release).** A separate
locked-clock run (`run_223025`, 2026-12-25) loaded the release asset
[`accel-v0.1.0`](https://github.com/leonidpur/litnicelm/releases/tag/accel-v0.1.0)
(a separately licensed binary). The ratios are against that run's own
PyTorch rows (BF16 best compiled `max-autotune` 336,038, eager at end
133,979). Results:
[`run_223025_results.json`](../evidence/run_223025_results.json); claim C33.

| precision | engine | variant | loss read | tokens/s | range (3 processes) | vs best compiled PyTorch | vs best eager PyTorch | MFU |
|---|---|---|---|---:|---|---:|---:|---:|
| bf16 | LitniceLM + accel overlay 0.1.0 | `max_fused` | every batch | 336,107 | 335,975–336,635 | 1.00× (on par) | 2.51× | 39.2% |

### Fusion ladder

Each LitniceLM variant adds one step to the previous one. Projections and
FFN are cuBLAS GEMMs with separate bias and activation kernels in every row.

| variant | attention core | bf16 tokens/s | fp32 tokens/s |
|---|---|---:|---:|
| `unfused` | per-head GEMMs; separate scale, mask and softmax | 185,778 | 107,062 |
| `fused_inplace` | per-head GEMMs; one fused scaled causal softmax | 215,091 (+15.8%) | 117,077 (+9.4%) |
| `fused_inplace_multistream` | as above, heads on multiple streams (experimental) | 223,282 (+3.8%) | 120,099 (+2.6%) |

Optional fused ops can be added by backend overlays (docs/PLUGINS.md); the
modes that select them are not part of this comparison.

### Memory

Peak GPU memory per process (`nvidia-smi`, sampled every 100 ms), median of
3 processes, same run. Claim C24 in [CLAIMS.md](CLAIMS.md).

| precision | LitniceLM `fused_inplace` | PyTorch best compiled | ratio |
|---|---:|---:|---:|
| bf16 | 286 MiB | 340 MiB | 0.84× |
| fp32 | 346 MiB | 356 MiB | 0.97× |

- These figures include each process's CUDA context. The engines load
  different CUDA runtimes (LitniceLM 12.2, PyTorch 13.2), so part of each
  difference is context size.
- LitniceLM's own allocations are still larger. Its managed arenas total
  200 MiB in FP32 and 133 MiB in BF16, against a PyTorch allocator peak of
  59 MiB in its best compiled mode. The two figures are measured differently
  (reserved arenas vs `torch.cuda.max_memory_allocated`).
- `fused_inplace_multistream` needs 28–30 MiB more per process (374 / 316 MiB).

### How it was measured

- **Steady state, both engines.** PyTorch: wall time after 5 warm-up steps;
  compile time excluded. LitniceLM: the wall time of every batch after its
  first 5 optimizer steps. LitniceLM's figure agrees within 0.5% with an
  independent epoch differential (1 vs 3 epochs, process wall time).
- **Same model, same math.** Both engines train the same model on the same
  data with the same optimizer. TF32 is off in both. BF16 means BF16
  activations with FP32 parameters, optimizer state and GEMM accumulation in
  both. Final training losses agree within 0.005 (LitniceLM 3.6202–3.6217,
  PyTorch 3.6171–3.6181).
- **Fixed conditions.** SM clock locked at 1500 MHz and verified under load
  for every process; host on AC with the `balanced` platform profile, checked
  before the run and recorded for every process (no row flagged).
- **MFU** = tokens/s × F / peak. F = 6N + 12·L·d·S training FLOPs per token
  (the PaLM paper's formula; N = 3,276,800 matmul weights, F = 32.2 M). Peak
  at 1500 MHz: 27.65 TFLOPS for BF16 tensor cores with FP32 accumulate,
  13.82 TFLOPS for FP32 without TF32. The PaLM formula counts attention
  without the causal mask; counting only the unmasked half lowers every MFU
  by about a fifth. Details in C9.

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

# 1. LitniceLM with the CUDA plugin: TRY_CUDA.md section 1 (dependencies), then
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
