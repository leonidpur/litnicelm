#!/usr/bin/env python3
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Run the hard-coded LitniceLM comparison specification."""

from datetime import date
import os
from pathlib import Path
from common.work_root import work_root

from .engines.litnicelm import LitniceLMEngine
from .engines.torch_engine import TorchEngine
from .engines.base import EngineResult
from .device.clock import LockedGpuClock
from .device.host_power import HostPowerCondition
from .measure.process import configure_raw_logs, raw_artifact_path
from .report.console import print_phase_result, print_phase_start, print_plan
from .report.json_report import write_json
from .report.markdown import render_markdown
from .spec import (
    ComparisonSpec,
    EnvironmentSpec,
    LitniceLMSettings,
    ParitySettings,
    TrainSpeedSettings,
    WorkloadSpec,
)
from .verticals.parity import ParityVertical
from .verticals.train_speed import TrainSpeedVertical
from .verticals.base import VerticalResult


# LITNICELM_BENCH_OVERLAY: a backend overlay library (e.g. a downloaded
# release asset, with its manifest.json next to it), loaded through
# backend.overlays. With it, the LitniceLM rows are the presets an overlay may
# add ops for: portable_fused in fp32, max_fused in bf16.
# LITNICELM_BENCH_LIBRARY_PATH: directories (colon-separated) prepended to
# LD_LIBRARY_PATH of the LitniceLM processes only, for the libraries the
# overlay's release manifest lists; the PyTorch workers are not affected.
OVERLAY_ATTENTION_MODES = (
    ("fp32", ("preset:portable_fused",)),
    ("bf16", ("preset:max_fused",)),
)


def _litnicelm_settings() -> LitniceLMSettings:
    overlay = os.environ.get("LITNICELM_BENCH_OVERLAY")
    if not overlay:
        return LitniceLMSettings()
    path = Path(overlay).resolve()
    if not path.is_file():
        raise SystemExit(f"LITNICELM_BENCH_OVERLAY: no file {path}")
    library_path = tuple(
        Path(directory).resolve()
        for directory in os.environ.get("LITNICELM_BENCH_LIBRARY_PATH", "").split(":")
        if directory
    )
    return LitniceLMSettings(
        backend_overlays=(path,),
        attention_modes_by_precision=OVERLAY_ATTENTION_MODES,
        library_path=library_path,
    )


SPEC = ComparisonSpec(
    workload=WorkloadSpec(
        n_layers=4,
        n_heads=4,
        d_model=256,
        d_ff=1024,
        position_encoding="rope",
        corpus_id="conan-doyle-clean-spm512",
        tokenized_corpus_path=work_root()
        / "doyle/conan-doyle-clean-spm512_tokenized_dataset.bin",
        seq_len=1024,
        batch_size=1,
        validation_fraction=0.1,
        validation_chunk_tokens=8192,
        window_stride=1024,
        accumulation_steps=4,
        seed=0,
        learning_rate=0.0006,
        beta1=0.9,
        beta2=0.95,
        epsilon=1e-8,
        weight_decay=0.1,
        grad_clip=0.06,
        lr_schedule="cosine",
        warmup_steps=107,
        min_lr_ratio=0.1,
        precisions=("fp32", "bf16"),
    ),
    environment=EnvironmentSpec(clock_mhz=1500),
    parity=ParitySettings(
        export_dir=work_root()
        / "doyle/exports"
        / "doyle_clean_spm512_seq1024_l4_d256_b1_rope_val_cosine_e12_accum4_fp32",
        precision="fp32",
        tolerance=1e-5,
    ),
    train_speed=TrainSpeedSettings(
        steps=300,
        repeats=3,
        differential_epochs=(1, 3),
        # Final training loss of every row vs LitniceLM's, same repeat and
        # precision. Observed in the locked-clock runs of 2026-11-22/23
        # (132 rows): at most 0.0041, with LitniceLM ~0.003 above PyTorch in
        # both precisions (different reduction orders and kernels, same
        # model and data). 0.02 is ~5x that: it absorbs repeat-to-repeat
        # noise but fails a variant that trains a different model.
        equivalence_loss_tolerance=0.02,
    ),
    litnicelm=_litnicelm_settings(),
)

RAW_LOG_ROOT = work_root() / "bench"


def main() -> None:
    """Explain, execute, and report every configured comparison vertical."""
    engines = (LitniceLMEngine(), TorchEngine())
    raw_log_directory = RAW_LOG_ROOT / date.today().isoformat()
    configure_raw_logs(raw_log_directory)
    results_path = raw_artifact_path("results.json")
    results: list[VerticalResult] = []

    def checkpoint_train_speed(rows: tuple[EngineResult, ...]) -> None:
        partial = VerticalResult(vertical="train_speed", engines=rows)
        write_json(
            results_path,
            SPEC,
            (*results, partial),
            raw_log_directory,
            status="incomplete",
        )

    verticals = (
        ParityVertical(),
        TrainSpeedVertical(on_progress=checkpoint_train_speed),
    )
    plans = tuple(vertical.plan(SPEC, engines) for vertical in verticals)
    print_plan(SPEC, plans)
    HostPowerCondition(SPEC.environment).preflight()
    try:
        with LockedGpuClock(SPEC.environment.clock_mhz) as clock:
            for vertical, plan in zip(verticals, plans, strict=True):
                print_phase_start(plan)
                result = vertical.run(SPEC, engines)
                results.append(result)
                write_json(
                    results_path,
                    SPEC,
                    results,
                    raw_log_directory,
                    status="clock_verification_pending",
                )
                print_phase_result(result)
            try:
                clock.verify_under_load(results)
            except RuntimeError:
                write_json(
                    results_path,
                    SPEC,
                    results,
                    raw_log_directory,
                    status="invalid_clock",
                )
                raise
            write_json(results_path, SPEC, results, raw_log_directory)
    except BaseException:
        print(f"\nPreserved partial results JSON: {results_path}", flush=True)
        raise
    print(f"\nResults JSON: {results_path}")
    print(f"Raw logs: {raw_log_directory}\n")
    print(render_markdown(results))


if __name__ == "__main__":
    main()

