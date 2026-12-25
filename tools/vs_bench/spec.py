# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Engine-neutral specification for a comparison run."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class WorkloadSpec:
    """Model, data, optimizer, and precision conditions shared by engines.

    Precision names are engine-neutral. ``fp32`` means FP32 throughout;
    ``bf16`` means BF16 activations and activation gradients with FP32 master
    weights. Each engine adapter translates these names to its native setup.
    """

    n_layers: int
    n_heads: int
    d_model: int
    d_ff: int
    position_encoding: str
    corpus_id: str
    tokenized_corpus_path: Path
    seq_len: int
    batch_size: int
    validation_fraction: float
    validation_chunk_tokens: int
    window_stride: int
    accumulation_steps: int
    seed: int
    learning_rate: float
    beta1: float
    beta2: float
    epsilon: float
    weight_decay: float
    grad_clip: float
    lr_schedule: str
    warmup_steps: int
    min_lr_ratio: float
    precisions: tuple[str, ...]

    @property
    def tokens_per_step(self) -> int:
        """Number of training tokens consumed by one optimizer step."""
        return self.seq_len * self.batch_size * self.accumulation_steps


@dataclass(frozen=True)
class EnvironmentSpec:
    """Hardware and process environment shared by all verticals."""

    clock_mhz: int
    # Host power is a benchmark condition: checked in preflight, and rows
    # measured under a different state are flagged.
    require_ac_power: bool = True
    platform_profile: str = "balanced"


@dataclass(frozen=True)
class ParitySettings:
    """Settings used only by the exported-model parity vertical."""

    export_dir: Path
    precision: str
    tolerance: float


@dataclass(frozen=True)
class TrainSpeedSettings:
    """Settings used only by the training-speed vertical."""

    steps: int
    repeats: int
    differential_epochs: tuple[int, int]
    equivalence_loss_tolerance: float


@dataclass(frozen=True)
class LitniceLMSettings:
    """LitniceLM-only axes and settings, translated by its adapter."""

    # Empty: every attention the binary registers (litnicelm list_variants).
    attention_modes: tuple[str, ...] = ()
    profile_skip_batches: int = 8
    profile_optimizer_steps: int = 3
    # Optimizer steps excluded from the [SteadyState] timing, like PyTorch's
    # benchmark_warmup_steps; the first covers one-time setup.
    steady_state_warmup_steps: int = 5
    # Backend overlay libraries (backend.overlays), in load order. Each may
    # have the release's manifest.json next to it; its name, version and
    # sha256 are recorded with the results.
    backend_overlays: tuple[Path, ...] = ()
    # Directories prepended to LD_LIBRARY_PATH of the LitniceLM processes
    # only (e.g. for libraries an overlay needs); the PyTorch workers keep
    # their own environment.
    library_path: tuple[Path, ...] = ()
    # (precision, attention modes) pairs: for a listed precision only these
    # modes are measured, instead of attention_modes.
    attention_modes_by_precision: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def modes_for(self, precision: str) -> tuple[str, ...]:
        """The modes listed for this precision, or () when none are."""
        return dict(self.attention_modes_by_precision).get(precision, ())


@dataclass(frozen=True)
class ComparisonSpec:
    """Complete comparison grouped by scope rather than by engine."""

    workload: WorkloadSpec
    environment: EnvironmentSpec
    parity: ParitySettings
    train_speed: TrainSpeedSettings
    litnicelm: LitniceLMSettings = field(default_factory=LitniceLMSettings)

