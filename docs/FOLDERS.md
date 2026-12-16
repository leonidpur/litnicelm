# Folders

LitniceLM keeps two trees apart: the **repository**, which holds source,
configuration and published documents, and the **work root**, an external
directory that holds everything a run reads or writes. This page describes
both and the machinery that connects them.

## Repository

| Path | Tracked | Contents |
|---|---|---|
| `src/` | yes | Engine, components, backend plugins (`src/backend_libs/`), tracking plugins (`src/tracking_libs/`), logging set-up (`src/logging_setup/`), shared utilities (`src/litnicelm_utils/`, built as `liblitnicelm_utils.so`) |
| `include/` | yes | Public headers: config types, tokenizer, tracking plugin API |
| `backends/` | yes | Standalone GPU backend experiment with its own `CMakeLists.txt`; not part of the main build |
| `cmake/` | yes | Build helpers |
| `conf/*.yaml` | yes | Checked-in run configs, with paths under `${LITNICELM_WORK_ROOT}` |
| `conf/bench/` | yes | The `vs_bench` comparison's base config |
| `conf/logging.yaml` | yes | Logging configuration (see [Logging](#logging)) |
| `conf/local/` | no | Machine-specific run configs, one folder per project, e.g. `conf/local/doyle/` |
| `docs/` | yes | Published, reader-facing documents only |
| `evidence/` | yes | Raw evidence that published claims link to, e.g. benchmark result JSON |
| `tests/` | yes | Unit and end-to-end tests, run by `ctest` |
| `tools/` | yes | Python tools: comparison bench (`vs_bench/`), Hugging Face upload, plots; shared helpers in `tools/common/` |
| `scripts/` | yes | `try_cpu.sh`, `try_cuda.sh`: fast-try runs for a fresh clone |
| `data/local/`, `artifacts/local/`, `checkpoints/local/`, `journal/local/` | no | Files written by the try scripts only |
| `build/`, `build-debug/` | no | CMake build trees; tests write their temporary files here |
| `.venv/` | no | Python environment for `tools/` |

Rules:

- Datasets, tokenized `.bin` files, checkpoints (`*.ckpt` with their `.run`
  and `.tokfp` sidecars), exports, logs and run records do not go in the
  repository. They go in the work root.
- `docs/` holds only documents meant for readers. Drafts and reports that are
  not published go in the work root (`reports/`); raw evidence for published
  claims goes in `evidence/`.

## Work root

`LITNICELM_WORK_ROOT` names the work root. It is **required**: without it,
every `litnicelm` command except `--help` and `list_variants` stops with exit
code 1 and the message `LITNICELM_WORK_ROOT is required`, as it does without
`--config`. Python tools stop with the same message.

```bash
export LITNICELM_WORK_ROOT=/path/to/litnicelm-work
```

Layout, by convention:

| Path | Contents | Written by |
|---|---|---|
| `<project>/` | Corpora, tokenizer artifact folders, tokenized `.bin`, journals | Run configs (`tokenizer.*`, `tokenization.*`, `paths.journal_file`) |
| `<project>/checkpoints/` | `*_latest.ckpt`, `*_best.ckpt` with `.run` and `.tokfp` | Run configs (`checkpoint.latest`, `checkpoint.best`) |
| `<project>/exports/` | Hugging Face export folders | `litnicelm export --out` |
| `logs/<YYYY-MM-DD>/` | One log file per command: `<process run id>_<operation>.log` | `conf/logging.yaml` |
| `runs/<run id>/` | `config.yaml`, `meta.json`, `metrics.jsonl`, `events.jsonl`, `summary.json` | The `runs` tracking sink |
| `tensorboard/<run id>/` | TensorBoard event files | The `tensorboard` tracking sink |
| `bench/<YYYY-MM-DD>/` | Comparison bench raw logs and results | `tools/vs_bench` |
| `reports/<YYYY-MM-DD>[_<label>]/` | Analyses and drafts not yet published | By hand |
| `scratch/<YYYY-MM-DD>/` | Throwaway work, backups before bulk edits | By hand |
| `hf_staging/<repo>/` | Export folders waiting for `tools/hf_upload` | By hand |
| `notes/` | Private working documents | By hand |

A **project** is a corpus family, e.g. `doyle/`, `tinystories/`,
`synthetic/`. Its configs live in `conf/local/<project>/`.

## Machinery

### Paths in run configs

A run config names every path itself. In these keys, `${LITNICELM_WORK_ROOT}`
is replaced by the variable's value when the config is loaded:

- `checkpoint.source`, `checkpoint.latest`, `checkpoint.best`, `paths.journal_file`
- `tokenizer.training_corpus`, `tokenizer.artifacts_dir`,
  `tokenizer.bpe_vocab_file`, `tokenizer.bpe_merges_file`
- `tokenization.input_corpus`, `tokenization.output_binary`
- `tracking.tensorboard.dir`, `tracking.runs.dir`, `tracking.journal.path`

```yaml
checkpoint:
  source: "${LITNICELM_WORK_ROOT}/tinystories/checkpoints/ts_base_best.ckpt"   # read only; train init_from_*
  latest: "${LITNICELM_WORK_ROOT}/doyle/checkpoints/doyle_spm512_latest.ckpt"
  best: "${LITNICELM_WORK_ROOT}/doyle/checkpoints/doyle_spm512_best.ckpt"
```

Absolute paths work unchanged. Any other `${...}` in these keys is an error
naming its line; in other keys `${...}` is kept as text. The resolved config
(the runs sink's `config.yaml`) records the expanded, absolute paths.

### Checkpoint files

Each checkpoint `<name>.ckpt` has two sidecars, written with every save
(latest, best, and a `train resave_*` output) and copied with it when the
latest is promoted to best:

- `<name>.ckpt.tokfp`: the tokenizer fingerprint, checked on load (see
  below);
- `<name>.ckpt.run`: who wrote it, one `key=value` per line: `run_id`
  (`<process run id>_<run name>`), `run_name` (the config file's stem, the
  run's identity), and for a run started with `train init_from_*` its
  lineage, `lineage.<i>.path`, `.sha256` and `.run_name`, the direct parent
  first. A sidecar written before lineage was recorded holds only the run id;
  its run name is everything after the first `_`.

#### Tokenizer fingerprint

The `.tokfp` sidecar holds one line, a 16-digit hex hash of
`tokenizer.type` (as written), `target_vocab_size`, `inter_file_boundary` and
the name and content of the tokenizer's own files. Only these files count:

| `tokenizer.type` | Files hashed |
|---|---|
| `only_seen_chars` (`char_seen`, `seen_chars`) | `<artifacts_dir>/char_seen.json` |
| `bpe`, `sentencepiece`, `spm` | `<artifacts_dir>/spm.model`, `<artifacts_dir>/spm.vocab` |
| `character` (`char`, `bytes`) | none: the config fields alone |
| any type, `artifacts_dir` empty or not a directory | `tokenizer.bpe_vocab_file` and `tokenizer.bpe_merges_file` |

Other files in `artifacts_dir` (journals, datasets, checkpoints) do not
change it, and neither does the directory's path: the same files elsewhere
give the same fingerprint. Before 2026-12-16 every file in `artifacts_dir`
was hashed; sidecars written over a directory that held only the
tokenizer's files still match.

A mismatch refuses the load, naming both values:
`tokenizer fingerprint mismatch file=<stored> runtime=<current>`. If the
tokenizer is known to be the one the checkpoint was trained with (its files
are unchanged, only the fingerprint rule or unrelated files changed), write
the runtime value into the sidecar by hand; no `litnicelm` command does it,
and `train resave_*` checks the sidecar before it saves:

```bash
ckpt="$LITNICELM_WORK_ROOT/synthetic/checkpoints/x_latest.ckpt"
cp "$ckpt.tokfp" "$ckpt.tokfp.old"
printf '%s\n' <runtime> > "$ckpt.tokfp"
```

Do the same for the best checkpoint. If the tokenizer did change, the
checkpoint's token ids mean something else: retrain instead.

`train fresh_overwrite` and `init_from_overwrite` replace `checkpoint.latest`
and `checkpoint.best` only when their `.run` sidecar names this run; a missing
or unparsable sidecar, or another run's name, is an error. Inference and
export read `checkpoint.best`.

Paths given on the command line, such as `export --out` and `--checkpoint`,
are not expanded by the program; the shell expands `$LITNICELM_WORK_ROOT`
there:

```bash
./build/litnicelm export --config conf/local/doyle/x.yaml \
    --out "$LITNICELM_WORK_ROOT/doyle/exports/x"
```

### Logging

Where log events go is set by a logging configuration file, separate from
run configs. The program looks for it in this order and uses the first one
found:

1. `--log-config <file>`
2. the `LITNICELM_LOG_CONFIG` environment variable
3. `conf/logging.yaml` in the current directory

When none is found, the program stops with exit code 1 and
`logging configuration is required`. The file is read before the run config,
so command-line and config errors are logged too.

```yaml
logging_conf:
  version: "1"
console:
  enabled: true
  types: [info, history, probe, warning, error]
  colors: auto        # auto: only on a terminal; always; never
file:
  enabled: true
  dir: "${LITNICELM_WORK_ROOT}/logs"
  types: [info, history, probe, warning, error]
```

- **Event types:** `info` (what the program is doing), `warning`, `error`,
  `probe` (tensor and memory diagnostics), `history` (metrics, checkpoints,
  decisions).
- **Console:** `info`, `history` and `probe` go to stdout; `warning` and
  `error` to stderr.
- **File:** `<dir>/<YYYY-MM-DD>/<process run id>_<operation>.log`, for example
  `logs/2026-11-29/20261129-021901-3fa2_train.log`. One line per event,
  `<local ISO time> <event name> <console text>`, without colors, flushed per
  line.

The log file is the same however the command is started: from a terminal,
with its output redirected, or by a script or agent. Redirection only adds a
copy of the console output. Usage text and generated text are program output
and go to stdout only.

What a run reports, and how often, stays in the run config's `logging.*` keys
(`show_train`, `report_every_n_steps`, `profile_backend_ops`, ...).

### Run records (tracking)

Tracking keeps a structured record of each run, separate from the log. Sinks
are plugins chosen with `tracking.sinks` in the run config:

| Sink | Writes | Default location |
|---|---|---|
| journal | One human-readable entry per operation | `paths.journal_file` (loaded by default) |
| runs | `runs/<run id>/` with config, metadata, metrics, events, summary | `<work root>/runs` |
| tensorboard | Event files for `tensorboard --logdir` | `<work root>/tensorboard` |

A sink's `dir` or `path` option overrides its default, e.g.
`tracking.runs.dir`. Run ids have the form `<process run id>_<run name>`, so
a command's log file, its `runs/` folders and its journal entries share the
same prefix.

### Python tools

`tools/common/work_root.py` provides `work_root()`, which applies the same
rule: the variable is required. Its `expand_config_paths()` expands
`${LITNICELM_WORK_ROOT}` in the same run-config keys as the program; the
PyTorch tools in `tools/litnicelm_vs_pytorch/` read run configs through it. `tools/vs_bench` writes its raw logs and
results to `<work root>/bench/<YYYY-MM-DD>/` and runs `litnicelm` from the
repository root, where `conf/logging.yaml` is found.

### Tests

`ctest` runs every test with `LITNICELM_WORK_ROOT=<build>/work_root_test` and
`LITNICELM_LOG_CONFIG=tests/logging_test.yaml`, so tests never write into a
real work root.

## Claims

The behaviour described under Machinery is recorded in
[CLAIMS.md](CLAIMS.md) as C16 (work root) and C17 (logging), with the commands
that reproduce it.
