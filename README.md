# litnicelm

`litnicelm` is a small C++17 language-model training and inference project. It
builds a command-line executable plus pluggable tensor backends, then drives
tokenizer training, corpus tokenization, model training, inspection, and text
generation from YAML configuration files.

The code is intentionally low-level: model memory layout, backend dispatch,
tokenization, checkpoints, journals, and training diagnostics are all visible in
the repository.

**License:** free for noncommercial use under the
[PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use requires a
license; contact [purgalin.dev@gmail.com](mailto:purgalin.dev@gmail.com). See
[License and commercial use](#license-and-commercial-use).

## Speed vs PyTorch

Training throughput against PyTorch 2.15 on the same model, data and
optimizer: an RTX 4070 Laptop GPU with the SM clock locked at 1500 MHz, a
4-layer, d_model 256 model, batches of 1024 tokens, and the median of 3
processes. PyTorch is measured eager and with `torch.compile` in every mode;
the best mode of each is taken.

| precision | LitniceLM | tokens/s | vs best compiled PyTorch | vs best eager PyTorch |
|---|---|---:|---:|---:|
| FP32 | `fused_inplace` | 117,077 | 1.00× (on par) | 1.10× |
| FP32 | `fused_inplace_multistream` (experimental) | 120,099 | 1.03× | 1.13× |
| BF16 | `fused_inplace` | 215,091 | 0.65× | 1.60× |
| BF16 | `max_fused`, with the optional accel backend overlay ([Releases](https://github.com/leonidpur/litnicelm/releases/tag/accel-v0.1.0)) | 336,107 | 1.00× (on par) | 2.51× |

The overlay row is a separate run with its own PyTorch measurements. The
overlay is a separately licensed binary; all other rows use this repository
alone. Conditions, ranges and evidence:
[docs/COMPARISON.md](docs/COMPARISON.md#speed) and
[docs/CLAIMS.md](docs/CLAIMS.md) (FP32 rows C6, BF16 `fused_inplace` C34,
overlay row C33; fusion ladder C10).

## Features

- CMake-based C++17 build.
- Character and SentencePiece tokenizer support.
- CPU backend built by default.
- Optional OpenBLAS backend plugin.
- Optional CUDA/cuBLAS backend plugin.
- YAML-driven model, tokenizer, backend, training, and inference settings.
- Training, dry-run, tokenizer, tokenization, inference, and next-token
  inspection modes.

## Requirements

Required:

- CMake 3.16 or newer
- A C++17 compiler
- `pkg-config`
- SentencePiece development package

Optional:

- OpenBLAS development package for `liblitnice_backend_openblas_plugin.so`
- CUDA Toolkit for `liblitnice_backend_cublas_plugin.so`

On Ubuntu/Debian:

```bash
sudo apt install cmake g++ pkg-config libsentencepiece-dev
sudo apt install libopenblas-dev   # optional
```

Install the CUDA Toolkit separately if you want the CUDA/cuBLAS backend.

## Build

From the repository root:

```bash
cmake -S . -B build
cmake --build build -j
```

The main executable is:

```bash
./build/litnicelm
```

The CPU backend is built as:

```bash
./build/liblitnice_backend_cpu.so
```

OpenBLAS and CUDA plugins are built only when their dependencies are available.
CMake prints a status message when it skips one of them.

## Quickstart

If you want an easy, lazy smoke test without learning the config format first,
start here:

- CPU/no GPU: [Fast Try: CPU](docs/TRY_CPU.md)
- NVIDIA GPU/CUDA: [Fast Try: CUDA/cuBLAS](docs/TRY_CUDA.md)

Every `litnicelm` command needs `LITNICELM_WORK_ROOT`, a writable directory
for datasets, checkpoints, logs and run records
([docs/FOLDERS.md](docs/FOLDERS.md)):

```bash
export LITNICELM_WORK_ROOT="$HOME/litnicelm-work"
```

The one-command CPU path is:

```bash
./scripts/try_cpu.sh
```

The one-command CUDA/cuBLAS path is:

```bash
./scripts/try_cuda.sh
```

The scripts create disposable local files under ignored directories such as
`data/local/`, `conf/local/`, `artifacts/local/`, `checkpoints/local/`, and
`journal/local/`.

The checked-in configs are experiment configs and expect the datasets,
tokenizer artifacts, and checkpoint directories named inside each YAML file.

The ABC corpus used by this config contains spaces between letters, so inference
prompts should follow the same pattern, for example `"a b c "` rather than
`"abc"`.

Manual CPU run using the public CPU config:

```bash
cmake -S . -B build
cmake --build build -j
./build/litnicelm tokenizer_training --config conf/char_book_abcdef_cpu.yaml
./build/litnicelm encode --config conf/char_book_abcdef_cpu.yaml
./build/litnicelm train fresh_new --config conf/char_book_abcdef_cpu.yaml
./build/litnicelm infer --config conf/char_book_abcdef_cpu.yaml --prompt "a b c "
```

Manual CUDA/cuBLAS run using the public CUDA config:

```bash
cmake -S . -B build
cmake --build build -j
./build/litnicelm train fresh_new --config conf/char_book_abcdef_cuda.yaml
./build/litnicelm infer --config conf/char_book_abcdef_cuda.yaml --prompt "a b c "
```

For the larger Doyle experiment:

```bash
./build/litnicelm train fresh_new --config conf/char_book_conan_doyle_sherlock_char1024_narrow_polish_multistream_inplace_fresh_gpu_no_checksum_overwrite.yaml
```

## CLI

Show help:

```bash
./build/litnicelm --help
```

Train. The mode is required and comes right after `train`; no mode falls
back to another, so a mode that cannot do what it says exits with an error:

```bash
./build/litnicelm train <mode> --config <config.yaml> [train_seq_len] [batch_size]
```

| Mode | Starts from | Exits if |
|---|---|---|
| `fresh_new` | random weights | `checkpoint.latest` or `checkpoint.best` exists |
| `fresh_overwrite` | random weights, replacing this run's latest and best | they belong to another run (their `.run` sidecar) |
| `resume` | `checkpoint.latest` (weights, AdamW, step, epoch, convergence) | it is missing or unreadable; `checkpoint.source` differs from its lineage |
| `init_from_new` | `checkpoint.source`'s weights, fresh AdamW, step 0 | the source is refused (missing, no `.tokfp`, this run's own file, model or tokenizer mismatch); latest or best exists |
| `init_from_overwrite` | as `init_from_new`, replacing this run's latest and best | the source is refused; they belong to another run |
| `dry_run` | random weights, `training.num_epochs_dry_run` epochs | `checkpoint.source` is set; writes no checkpoint |

`resave_resume` and `resave_init_from` (with `--resave <path>`) load as
`resume` and `init_from_*` do, write that state to `<path>` and train
nothing; the end-to-end tests use them to check what a mode loaded.

A run's name is its config file's stem. Every checkpoint save writes a
`<checkpoint>.run` sidecar with the run name and, after `init_from_*`, the
lineage (source path, sha256 and run name, then the source's own lineage),
carried forward by every later save.

Useful train flags:

```bash
--epochs N             # overrides the epoch count of the mode that runs
--stop_after_epoch N   # stop after epoch N; the LR schedule still spans --epochs
--epoch_report_every N
--probe embeddings,output_head,loss,backward,attention,ffn,layernorm
--do-probe
--logit
```

Export a trained model as a Hugging Face model directory (model.safetensors
with GPT-2-style tensor names, config.json, tokenizer files, a README.md
model card); runs on the CPU:

```bash
./build/litnicelm export --config <config.yaml> --out <dir> [--checkpoint <path>]
tools/hf_upload/verify_export.py <dir>            # official safetensors reader
tools/hf_upload/hf_upload.py <dir> --repo user/name [--tb-dir <tensorboard run dir>]
```

Install the requirements listed beside the Python tool being used.

Train tokenizer artifacts:

```bash
./build/litnicelm tokenizer_training --config <config.yaml>
```

Tokenize a corpus:

```bash
./build/litnicelm encode --config <config.yaml>
```

Inference:

```bash
./build/litnicelm infer --config <config.yaml> --prompt "text" --max_new 128
```

Inference flags:

```bash
--prompt TEXT
--max_new N
--temp X
--top_k K
--top_p P
--seed N
```

Inspect the next-token distribution:

```bash
./build/litnicelm inspect --config <config.yaml> --prompt "text"
```

Interactive inference loop:

```bash
./build/litnicelm inferloop --config <config.yaml>
```

## Configuration

Configs live under `conf/`. The main sections are:

- `backend.library`: shared backend library to load.
- `tokenizer`: tokenizer type, training corpus, artifact directory, and
  validation options.
- `tokenization`: input corpus and output tokenized dataset path.
- `model`: sequence length, layer count, head count, hidden size, FFN size,
  and the FFN activation (`model.activation`, below).
- `training`: optimizer, epoch, batch, stride, checkpoint, and early-stop
  settings.
- `paths`: checkpoint and journal output paths.
- `inference`: default prompt, sampling settings, and seed.
- `logging` and `reporting`: console and diagnostic verbosity.

You can override selected config values from the CLI, and environment overrides
are applied when `ENV_PREFIX` is set.

### FFN activation

```yaml
model:
  activation: "gelu_tanh"   # relu (default) | gelu_tanh
```

`model.activation` is the only FFN choice: every model uses the same FFN,
`out = act(x W1 + b1) W2 + b2`, built from the backend's linear ops: by
default each layer runs as a GEMM plus one elementwise kernel;
`model_algo.ffn_linear: fused_linear` runs them as the backend's fused linear
ops, where a loaded library provides them. `model_algo.ffn` is deprecated: it still parses, so
existing configs load, but it is ignored with a one-time warning, and the
presets no longer set it. `training.diagnostics.bk_ffn_da` is deprecated the
same way (it no longer produces output; `bk_ffn_dh` checks the gradient
before W1).

`gelu_tanh` is GELU in tanh form, `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`,
which is what GPT-2 uses (Hugging Face `gelu_new`). GELU and its derivative are
computed in FP32 under both precisions.

The checkpoint records the activation. A `gelu_tanh` model is saved as checkpoint
format version 8. It has the same layout as version 7, and the version bump
means older binaries refuse the file instead of running it as ReLU. A checkpoint
only loads under a config with the same activation. `export` writes
`activation_function` (`relu` or `gelu_new`) into `config.json`.

**Memory.** Per layer the FFN computes in two temp slices of `B * S * d_ff`
activations during training: `ffn.h` and `ffn.da` (the gradient before W1;
there is no separate `ffn.dh`). ReLU's derivative needs only the sign of the
pre-activation, which the post-activation keeps, so ReLU stores just the
activation in `ffn.h`. GELU's derivative needs the pre-activation
`h = x W1 + b1` itself, so GELU also keeps the activation `a = gelu(h)` in
`ffn.a`: one more slice per layer (4 bytes per element under fp32, 2 under
bf16_mixed). For example, at batch 8 x 1024 tokens with `d_ff` 3072 in
bf16_mixed that is 48 MiB per layer, or 576 MiB for 12 layers. Inference keeps
only `ffn.h`, for either activation. Recorded 2026-12-02 (2 layers, 64 tokens,
`d_ff` 64, bf16_mixed): temp arena 249,920 B with relu and 266,304 B with
`gelu_tanh`, down from 274,496 B and 290,880 B with the former `fused_linear`
FFN and 307,264 B with the former reference FFN (claims register C23).

## Corpora And Data Policy

Small corpora that are safe to redistribute may be committed to the repository
when they are useful for smoke tests or examples. Larger corpora, generated
tokenizer artifacts, tokenized `.bin` datasets, checkpoints, and journals should
stay outside git unless there is a deliberate reason to publish them.

The checked-in configs write their paths as
`${LITNICELM_WORK_ROOT}/<project>/...`, one folder per corpus family (for
example `doyle/`, `synthetic/`), with checkpoints under
`<project>/checkpoints/`. That is a local storage choice: training data and
generated files can be kept on disposable or external storage to avoid wearing
or filling the primary disk. `${LITNICELM_WORK_ROOT}` is expanded when a config
is loaded, in the path keys under `paths`, `tokenizer`, `tokenization`,
`tracking.tensorboard.dir`, `tracking.runs.dir` and `tracking.journal.path`.
It is taken from the environment variable of the same name, which is
required: without it the program stops, as it does without `--config`.

```bash
export LITNICELM_WORK_ROOT=$HOME/litnicelm-work
```

Absolute paths in configs keep working unchanged. Where logs, run records and
the other outputs go is described in [docs/FOLDERS.md](docs/FOLDERS.md).

Machine-specific configs should live under `conf/local/` and remain untracked.
Committed configs should either use relative paths or clearly document the
external corpus they expect.

### Conan Doyle Corpus

The Doyle configs and the `vs_bench` comparison read the corpus from

```text
${LITNICELM_WORK_ROOT}/doyle/c.doyle.clean/
```

five texts from Project Gutenberg, cleaned to ASCII. The repository does not
include the text; `tools/vs_bench/corpus/doyle.py` downloads and rebuilds it
and checks it against the measured corpus (sources, cleanup rules and use:
[docs/COMPARISON.md](docs/COMPARISON.md), "Reproduce"):

```bash
cd tools && python3 -m vs_bench.corpus.doyle
```

## Backends

Most configs point at one of these libraries:

```yaml
backend:
  library: "./build/liblitnice_backend_cpu.so"
```

```yaml
backend:
  library: "./build/liblitnice_backend_openblas_plugin.so"
```

```yaml
backend:
  library: "./build/liblitnice_backend_cublas_plugin.so"
```

Use the CPU backend for the simplest local smoke test. Use OpenBLAS or CUDA when
the corresponding plugin was built and the config points at the right `.so`.

A backend can also be built out of tree against the plugin SDK's C header
`include/backend_plugin_api.h` (experimental). See
[docs/PLUGINS.md](docs/PLUGINS.md#backend-plugins).

## Workflow Targets

CMake also defines convenience targets that run the executable with
`WORKFLOW_CONFIG` (`train` runs `train ${WORKFLOW_TRAIN_MODE}`, default
`fresh_new`; `-DWORKFLOW_TRAIN_MODE=resume` to continue):

```bash
cmake --build build --target tokenizer_training
cmake --build build --target encode
cmake --build build --target train
cmake --build build --target dry_run
cmake --build build --target infer
```

Override the workflow config at configure time:

```bash
cmake -S . -B build -DWORKFLOW_CONFIG="$PWD/conf/char_book_abcdef_cuda.yaml"
```

For inference, also set:

```bash
cmake -S . -B build \
  -DWORKFLOW_CONFIG="$PWD/conf/char_book_abcdef_cuda.yaml" \
  -DWORKFLOW_INFER_PROMPT="a b c "
```

## Reasoning World Experiment

A synthetic multi-hop task: short stories about people, rooms and objects,
then a question whose answer quotes the shortest proof. The same 29M model
was trained from scratch and fine-tuned from the TinyStories demo model. The
headline numbers are answer accuracy with greedy decoding, one seed per
model:

- **In range, solved from scratch:** 99.3% on 1–3 hop questions, with 98.8%
  valid proofs.
- **Pretraining makes unseen names work:** with six people never seen in
  training, accuracy is 17.5% from scratch, 27.5% from scratch with stories
  mixed in, and **84.9%** when fine-tuned from the story model.
- **No gain on longer proofs:** on 4–6 hops, 89.5% from scratch and 84.1%
  fine-tuned. Almost no proof is valid; the models mostly write 3
  steps.
- **Cost:** +6.5% bits per byte on the official TinyStories validation set.

![Answer accuracy and valid chains by hop count](docs/img/reasoning_world/accuracy_by_hops.png)

Setup, results, limitations and reproduction are in
[docs/REASONING_WORLD.md](docs/REASONING_WORLD.md); evidence is in
[docs/CLAIMS.md](docs/CLAIMS.md), C25–C30.

## Analysis Plugins

Residual capture and the logit lens look inside a trained model: at which
layer the answer forms, and how sure each depth is. They plug in through
`--hooks` and the plugin SDK, and they are distributed separately. See
[docs/ANALYSIS_PLUGINS.md](docs/ANALYSIS_PLUGINS.md).

## Repository Layout

```text
backends/                         Backend interface headers and GPU op code
conf/                             Example YAML configs
include/                          Public headers
src/backend_libs/                 OpenBLAS and CUDA backend plugins
src/config/                       YAML mapping and validation
src/model/                        Tensor, memory, model, trainer, inference
src/observers/                    Training journals, checkpoints, reporting
src/tokenizer/                    Tokenizer plugins and corpus tokenization
src/utils/                        CLI parser and command executor
```

## Notes

- Paths inside configs are resolved relative to the current working directory.
  Run commands from the repository root unless you intentionally use absolute
  paths.
- The checked-in configs reference local datasets under `${LITNICELM_WORK_ROOT}`.
  Set the variable and provide the datasets there before running them on
  another machine.
- Logging destinations come from `conf/logging.yaml` (or `--log-config`,
  `LITNICELM_LOG_CONFIG`); each command writes
  `$LITNICELM_WORK_ROOT/logs/<date>/<process run id>_<operation>.log`.
- Checkpoints and journals are created as configured under `paths`.

## License and commercial use

LitniceLM is licensed under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/)
(full text in [LICENSE](LICENSE); third-party notices in [NOTICE](NOTICE)).
Binary plugins on the Releases page are licensed separately; each release includes its license.

In plain words, you may use, study, modify and share it for noncommercial
purposes: personal projects, research, education and hobby use. The license
text is what counts; this summary does not replace it.

Companies and any commercial use need a separate commercial license. To request
one, email [purgalin.dev@gmail.com](mailto:purgalin.dev@gmail.com) with a short
description of the intended use.

### Citing

If you use LitniceLM in your work, please cite it with the "Cite this
repository" button on GitHub, or use the metadata in
[CITATION.cff](CITATION.cff).

### Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
