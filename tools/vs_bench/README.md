# LitniceLM comparison

This directory is a standalone comparison project. The runner first explains
the complete plan, then executes parity and isolated training-speed runs.

Run it from the `tools/` directory:

```bash
python3 -m vs_bench
```

The comparison is configured by the `SPEC` instance at the top of `run.py`.
There is intentionally no command-line interface.

`LITNICELM_BENCH_OVERLAY=<path to an overlay .so>` loads that backend overlay
(`backend.overlays`) and measures the LitniceLM rows `preset:portable_fused`
(fp32) and `preset:max_fused` (bf16) only. The results JSON records the
overlay's file and sha256, and its plugin name and version from a release
`manifest.json` next to it (a manifest whose sha256 differs stops the run).
`LITNICELM_BENCH_LIBRARY_PATH=<dir>[:<dir>...]` prepends directories to
`LD_LIBRARY_PATH` of the LitniceLM processes only, for the libraries listed in
the release manifest; the PyTorch workers keep their own environment.

The runner locks the GPU at 1500 MHz with `sudo -n /usr/bin/nvidia-smi`,
verifies the sampled clock under load, and resets it on exit. It never opens a
password prompt. If permission is unavailable, it stops before training and
explains the narrowly scoped sudoers rule or manual lock command.

Child-process logs are written outside the repository under
`$LITNICELM_WORK_ROOT/bench/<date>/` (`LITNICELM_WORK_ROOT` is required; see
`tools/common/work_root.py`). The inputs (corpus, tokenized dataset, parity
export) are read from `$LITNICELM_WORK_ROOT/doyle/`; docs/COMPARISON.md
"Reproduce" builds them from a fresh clone. Compact structured results,
environment metadata, and PyTorch worker request JSON files are written there
as well. Each green PyTorch command names its request file and can be rerun
directly. The runner does not overwrite files under `docs/`.

Whole-process timing is differential: LitniceLM runs one and three complete
epochs with validation and checkpointing disabled, and PyTorch runs the exact
optimizer-step counts observed at those endpoints. Startup and teardown cost
cancel in `(T3 - T1) / (steps3 - steps1)`.

Every matched-step row also reports the realized layer/head/hidden/FFN
dimensions, tokens per optimizer step, and final training loss. The run fails
if dimensions or token counts differ, or if PyTorch's final loss is more than
the configured tolerance from LitniceLM's loss for the same precision and
repeat. PyTorch warms its CUDA kernels first, then resets model weights,
optimizer state, and the data cursor so warm-up updates do not enter the
matched-step loss.

Precision is the neutral comparison axis. Each precision gets its own report
section. Variants carry only neutral identity plus an adapter-owned options
mapping. LitniceLM contributes one option-free variant; PyTorch contributes
eager per-batch/end-read variants plus one end-read variant for every selected
`pytorch.compile_modes` entry. The report renders options generically, marks
the fastest PyTorch variant, and gives the LitniceLM/best-PyTorch throughput
ratio for each precision.

