# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""LitniceLM configuration, subprocess, and profiler adapter."""

import os
import re
import subprocess
import tempfile
from pathlib import Path
from types import MappingProxyType

from ..spec import ComparisonSpec
from ..device.host_power import HostPowerCondition
from ..measure.process import run_sampled_process
from .base import Engine, EngineResult, EngineVariant


REPOSITORY = Path(__file__).resolve().parents[3]

# Every LitniceLM YAML choice not supplied by ComparisonSpec lives here.
NATIVE_CONFIG = MappingProxyType(
    {
        "backend.library": "./build/liblitnice_backend_cublas_plugin.so",
        "transformer_layers": 0,
        "parameter_bytes": 0,
        "optimizer_bytes": 0,
        "arena_alignment": 64,
        "max_steps": 1,
        "memory.alignment_bytes": 64,
        "training.diagnostics": "all disabled",
        "reporting.verbose_init": True,
    }
)

# Adapter mechanics that do not belong in LitniceLM's YAML.
# What each attention core computes, from its implementation (src/model/algo).
ATTENTION_BACKENDS = MappingProxyType(
    {
        "unfused": "unfused per-head GEMMs + separate scale, mask and softmax",
        "fused_inplace": "per-head GEMMs + one fused scaled causal softmax",
        "fused_inplace_multistream": (
            "per-head GEMMs + one fused scaled causal softmax, heads on multiple streams"
        ),
        "cudnn_flash": "the backend's fused causal attention (no score matrix)",
    }
)

ADAPTER_PARAMS = MappingProxyType(
    {
        "binary": "build/litnicelm",
        "base_config": (
            "conf/bench/"
            "doyle_clean_spm512_seq1024_l4_d256_b1_rope_val_cosine_e12_accum4.yaml"
        ),
        "benchmark.epochs": 2,
        "profiler.batch_step_pattern": r"^- batch_step total=(.+?) count=(\d+)",
        "steady_state.pattern": (
            r"\[SteadyState\] after (\d+) warm-up optimizer steps: "
            r"total=([0-9.]+) s steps=(\d+)"
        ),
    }
)


def _yaml_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        rendered = str(value)
        if "e" in rendered and "." not in rendered.split("e", 1)[0]:
            rendered = rendered.replace("e", ".0e", 1)
        return rendered
    if isinstance(value, Path):
        return f'"{value}"'
    if isinstance(value, tuple):
        return "[" + ", ".join(_yaml_value(item) for item in value) + "]"
    return str(value)


def _set_key(text: str, section: str | None, key: str, value: object) -> str:
    """Set one key while preserving the simple YAML form LitniceLM consumes."""
    rendered = _yaml_value(value)
    if section is None:
        pattern = rf"^{re.escape(key)}:.*$"
        if re.search(pattern, text, re.MULTILINE):
            return re.sub(pattern, f"{key}: {rendered}", text, count=1, flags=re.MULTILINE)
        return f"{key}: {rendered}\n" + text
    block = re.search(
        rf"^{re.escape(section)}:\n((?:[ \t]+.*\n|\n)*)", text, re.MULTILINE
    )
    if block is None:
        return text + f"\n{section}:\n  {key}: {rendered}\n"
    body = block.group(1)
    pattern = rf"^([ \t]+){re.escape(key)}:.*$"
    if re.search(pattern, body, re.MULTILINE):
        body = re.sub(
            pattern, rf"\g<1>{key}: {rendered}", body, count=1, flags=re.MULTILINE
        )
    else:
        body = f"  {key}: {rendered}\n" + body
    return text[: block.start(1)] + body + text[block.end(1) :]


def _seconds(duration: str) -> float:
    """Parse the duration formats emitted by the LitniceLM profiler."""
    match = re.fullmatch(r"(?:(\d+)m )?([0-9.]+) ?(s|ms|us)", duration.strip())
    if not match:
        raise ValueError(f"unknown duration {duration!r}")
    value = float(match.group(2)) * {"s": 1.0, "ms": 1e-3, "us": 1e-6}[
        match.group(3)
    ]
    return value + 60 * int(match.group(1) or 0)


def _disable_diagnostics(text: str) -> str:
    """Set every key in the nested training.diagnostics block to false."""
    block = re.search(r"^  diagnostics:\n((?:    .*\n|\n)*)", text, re.MULTILINE)
    if block is None:
        raise ValueError("base config has no training.diagnostics block")
    body = re.sub(r"^(\s+[^:]+):.*$", r"\1: false", block.group(1), flags=re.MULTILINE)
    return text[: block.start(1)] + body + text[block.end(1) :]


class LitniceLMEngine(Engine):
    """Translate the comparison spec into YAML and drive the LitniceLM binary."""

    @staticmethod
    def _native_precision(precision: str) -> str:
        """Translate a shared precision name to the LitniceLM config value."""
        return {"fp32": "fp32", "bf16": "bf16_mixed"}[precision]

    @property
    def name(self) -> str:
        return "LitniceLM"

    @property
    def determines_step_count(self) -> bool:
        return True

    def variants(
        self, spec: ComparisonSpec, vertical: str, precision: str
    ) -> tuple[EngineVariant, ...]:
        if vertical != "train_speed":
            return ()
        return tuple(
            EngineVariant(
                self.name,
                precision,
                attention_mode,
                {"attention_mode": attention_mode},
            )
            for attention_mode in (
                spec.litnicelm.modes_for(precision) or self.attention_modes(spec)
            )
            if self._runs_in(attention_mode, precision)
            and self._backend_runs(spec, precision, attention_mode)
        )

    def run_speed(
        self, spec: ComparisonSpec, variant: EngineVariant, steps: int
    ) -> EngineResult:
        del steps  # The unchanged LitniceLM path is epoch-driven.
        return self.train(
            spec, variant.precision, variant.options["attention_mode"]
        )

    def profile_variant(
        self, spec: ComparisonSpec, vertical: str, variant: EngineVariant
    ) -> dict[str, str]:
        if vertical != "train_speed":
            return {}
        attention_mode = variant.options["attention_mode"]
        if "multistream" in attention_mode:
            return {
                "attention_backend": self.attention_backend(attention_mode),
                "attention_backend_source": "LitniceLM implementation",
                "attention_cuda_kernels": "not profiled: multistream",
            }
        return self._profile_single_stream(spec, variant)

    def _profile_single_stream(
        self, spec: ComparisonSpec, variant: EngineVariant
    ) -> dict[str, str]:
        """Run and parse a separate operation-timing pass for one stream."""
        attention_mode = variant.options["attention_mode"]
        with tempfile.TemporaryDirectory(
            prefix="litnicelm_vs_bench_profile_"
        ) as temporary:
            workdir = Path(temporary)
            config = self.write_config(
                spec,
                variant.precision,
                attention_mode,
                workdir,
                validation_fraction=0.0,
                profile_backend_ops=True,
            )
            command = [
                str(self.binary),
                "train",
                "dry_run",
                "--config",
                str(config),
                "--epochs",
                "1",
            ]
            output = run_sampled_process(
                command, REPOSITORY, env=self._environment(spec)
            ).output

        header = re.search(
            r"backend operations: window_skip_batches=(\d+) "
            r"window_optimizer_steps=(\d+) mark_capacity=(\d+) "
            r"attention_mode=(\S+) stream_mode=(\S+)",
            output,
        )
        if header is None:
            raise ValueError("LitniceLM profiling output has no window header")
        if header.group(5) != "single_stream":
            raise ValueError(
                f"expected single-stream profile, got {header.group(5)}"
            )
        operations = re.findall(
            r"^- ([a-zA-Z0-9_]+) total_ms=([0-9.]+) count=(\d+) "
            r"share=([0-9.]+)%$",
            output,
            re.MULTILINE,
        )
        idle = re.search(
            r"^- idle_gaps total_ms=([0-9.]+) share=([0-9.]+)%$",
            output,
            re.MULTILINE,
        )
        dropped = re.search(
            r"^- dropped_marks count=(\d+)$", output, re.MULTILINE
        )
        if not operations or idle is None or dropped is None:
            raise ValueError("LitniceLM profiling output is incomplete")
        if int(dropped.group(1)) != 0:
            raise ValueError(f"LitniceLM profiling dropped {dropped.group(1)} marks")
        top = "; ".join(
            f"{name} {share}% ({total_ms} ms, n={count})"
            for name, total_ms, count, share in operations[:5]
        )
        evidence = f"{top}; idle gaps {idle.group(2)}% ({idle.group(1)} ms)"
        return {
            "attention_backend": self.attention_backend(variant.options["attention_mode"]),
            "attention_backend_source": "LitniceLM implementation",
            "attention_cuda_kernels": evidence,
            "profile_window": (
                f"skip {header.group(1)} batches; "
                f"{header.group(2)} optimizer steps; "
                f"capacity {header.group(3)} marks"
            ),
            "profile_stream_mode": header.group(5),
            "profile_dropped_marks": dropped.group(1),
        }

    def run_differential(
        self,
        spec: ComparisonSpec,
        variant: EngineVariant,
        step_counts: tuple[int, int] | None,
    ) -> tuple[EngineResult, EngineResult]:
        """Measure two checkpoint-free, validation-free whole-epoch runs."""
        del step_counts
        low, high = spec.train_speed.differential_epochs
        return (
            self.train(
                spec,
                variant.precision,
                variant.options["attention_mode"],
                epochs=low,
                operation="dry_run",
                validation_fraction=0.0,
            ),
            self.train(
                spec,
                variant.precision,
                variant.options["attention_mode"],
                epochs=high,
                operation="dry_run",
                validation_fraction=0.0,
            ),
        )

    def describe_setup(self, spec: ComparisonSpec) -> tuple[str, ...]:
        precisions = (self._native_precision(value) for value in spec.workload.precisions)
        native = tuple(f"native config {key}: {value}" for key, value in NATIVE_CONFIG.items())
        adapter = tuple(
            f"adapter parameter {key}: {value}" for key, value in ADAPTER_PARAMS.items()
        )
        return (
            "generate a temporary LitniceLM YAML from the shared spec",
            "drive the LitniceLM binary as a subprocess",
            f"request precisions: {', '.join(precisions)}",
            "expand LitniceLM attention modes: "
            + ", ".join(self.attention_modes(spec)),
        ) + tuple(
            f"{precision} measures only: {', '.join(modes)}"
            for precision, modes in spec.litnicelm.attention_modes_by_precision
        ) + tuple(
            f"backend overlay: {overlay}" for overlay in spec.litnicelm.backend_overlays
        ) + tuple(
            f"LitniceLM processes only, LD_LIBRARY_PATH prepended: {path}"
            for path in spec.litnicelm.library_path
        ) + native + adapter

    def attention_modes(self, spec: ComparisonSpec) -> tuple[str, ...]:
        """The spec's attention modes, or every one the binary registers.

        Registered modes are the attention names, then `preset:<name>` for
        each preset but `unfused` (the unfused attention already
        measures the unfused path); a preset mode sets model_algo.preset.
        """
        if spec.litnicelm.attention_modes:
            return spec.litnicelm.attention_modes
        modes = tuple(self._registered_attention())
        if not modes:
            raise RuntimeError(f"{self.binary} list_variants registered no attention")
        return modes

    def attention_backend(self, attention_mode: str) -> str:
        """What the attention core of this mode computes; a preset's core comes
        from its `list_variants` line `preset <name> attention=<core> ...`."""
        core = attention_mode
        if attention_mode.startswith("preset:"):
            name = attention_mode.split(":", 1)[1]
            completed = subprocess.run(
                [str(self.binary), "list_variants"],
                capture_output=True,
                text=True,
                check=True,
            )
            for line in completed.stdout.splitlines():
                fields = line.split()
                if fields[:2] == ["preset", name]:
                    core = next(
                        (f.split("=", 1)[1] for f in fields if f.startswith("attention=")),
                        "",
                    )
        return ATTENTION_BACKENDS.get(core, f"unknown attention core {core!r}")

    def _registered_attention(self) -> dict[str, str]:
        """Attention mode -> the only native precision it runs in, or "".

        From `list_variants` lines `attention <name> [experimental]
        [precision=<native precision>]` and `preset <name> ...
        [precision=<native precision>]`.
        """
        completed = subprocess.run(
            [str(self.binary), "list_variants"],
            capture_output=True,
            text=True,
            check=True,
        )
        registered: dict[str, str] = {}
        for line in completed.stdout.splitlines():
            fields = line.split()
            if fields[:1] == ["attention"]:
                mode = fields[1]
            elif fields[:1] == ["preset"] and fields[1] != "unfused":
                mode = f"preset:{fields[1]}"
            else:
                continue
            precision = next(
                (f.split("=", 1)[1] for f in fields[2:] if f.startswith("precision=")), ""
            )
            registered[mode] = precision
        return registered

    def _runs_in(self, attention_mode: str, precision: str) -> bool:
        """Whether the binary runs this attention mode in a shared precision."""
        only = self._registered_attention().get(attention_mode, "")
        return not only or only == self._native_precision(precision)

    # The host's refusal of a mode that needs a fused op no loaded library
    # provides (ModelAlgoFactory).
    REFUSAL_MARKER = "no loaded backend or overlay provides it"

    @classmethod
    def _refusal(cls, output: str) -> str:
        """The refusal line in `litnicelm inspect` output, or ""."""
        return next(
            (line.strip() for line in output.splitlines() if cls.REFUSAL_MARKER in line), ""
        )

    def _backend_runs(self, spec: ComparisonSpec, precision: str, attention_mode: str) -> bool:
        """Whether the configured backend (and its overlays) runs this mode.
        `litnicelm inspect` builds the model first and refuses a mode that
        needs a fused op no loaded library provides; such a mode is not
        measured. Any other inspect failure (e.g. no checkpoint yet) leaves
        the mode to the measured run. Probed once per (precision, mode)."""
        cache = self.__dict__.setdefault("_backend_runs_cache", {})
        if (precision, attention_mode) in cache:
            return cache[(precision, attention_mode)]
        with tempfile.TemporaryDirectory(prefix="litnicelm_vs_bench_probe_") as temporary:
            config = self.write_config(spec, precision, attention_mode, Path(temporary))
            completed = subprocess.run(
                [str(self.binary), "inspect", "--config", str(config)],
                cwd=REPOSITORY,
                env=self._environment(spec),
                capture_output=True,
                text=True,
                check=False,
            )
        refusal = self._refusal(completed.stdout + completed.stderr)
        if refusal:
            print(f"LitniceLM {precision} {attention_mode}: not measured ({refusal})")
        cache[(precision, attention_mode)] = not refusal
        return not refusal

    @staticmethod
    def _environment(spec: ComparisonSpec) -> dict[str, str] | None:
        """The LitniceLM child environment: this process's, with
        spec.litnicelm.library_path prepended to LD_LIBRARY_PATH; None (inherit)
        when no directory is given."""
        if not spec.litnicelm.library_path:
            return None
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        directories = [str(path) for path in spec.litnicelm.library_path]
        return {
            **os.environ,
            "LD_LIBRARY_PATH": ":".join(directories + ([existing] if existing else [])),
        }

    @property
    def binary(self) -> Path:
        return REPOSITORY / str(ADAPTER_PARAMS["binary"])

    @property
    def base_config(self) -> Path:
        return REPOSITORY / str(ADAPTER_PARAMS["base_config"])

    def config_text(
        self,
        spec: ComparisonSpec,
        precision: str,
        attention_mode: str,
        workdir: Path,
        validation_fraction: float | None = None,
        profile_backend_ops: bool = False,
    ) -> str:
        """Translate the shared spec and native settings into LitniceLM YAML."""
        text = self.base_config.read_text()
        workload = spec.workload
        shared_values = (
            ("model", "max_seq_len", workload.seq_len),
            ("model", "n_layers", workload.n_layers),
            ("model", "n_heads", workload.n_heads),
            ("model", "d_model", workload.d_model),
            ("model", "d_ff", workload.d_ff),
            ("model_algo", "position_encoding", workload.position_encoding),
            ("model_algo", "attention", attention_mode),
            ("tokenization", "output_binary", workload.tokenized_corpus_path),
            ("training", "train_seq_len", workload.seq_len),
            ("training", "window_stride", workload.window_stride),
            ("training", "batch_size", workload.batch_size),
            ("training", "batches_per_step", workload.accumulation_steps),
            ("training", "learning_rate", workload.learning_rate),
            ("training", "beta1", workload.beta1),
            ("training", "beta2", workload.beta2),
            ("training", "eps", workload.epsilon),
            ("training", "weight_decay", workload.weight_decay),
            ("training", "grad_clip", workload.grad_clip),
            ("training", "lr_schedule", workload.lr_schedule),
            ("training", "warmup_steps", workload.warmup_steps),
            ("training", "min_lr_ratio", workload.min_lr_ratio),
            ("training", "validation_fraction", workload.validation_fraction),
            ("training", "validation_chunk_tokens", workload.validation_chunk_tokens),
        )
        text = _set_key(text, None, "precision", self._native_precision(precision))
        for section, key, value in shared_values:
            text = _set_key(text, section, key, value)
        if validation_fraction is not None:
            text = _set_key(
                text, "training", "validation_fraction", validation_fraction
            )
        for dotted, value in NATIVE_CONFIG.items():
            if dotted == "training.diagnostics":
                text = _disable_diagnostics(text)
                continue
            section, separator, key = dotted.partition(".")
            text = _set_key(text, section if separator else None, key or section, value)
        if spec.litnicelm.backend_overlays:
            text = _set_key(
                text, "backend", "overlays", tuple(spec.litnicelm.backend_overlays)
            )
        if attention_mode.startswith("preset:"):
            # The preset chooses attention and projections; the keys it
            # replaces must stay at their defaults.
            text = _set_key(text, "model_algo", "preset", attention_mode.split(":", 1)[1])
            text = _set_key(text, "model_algo", "attention", "unfused")
        text = _set_key(
            text,
            "logging",
            "steady_state_warmup_steps",
            spec.litnicelm.steady_state_warmup_steps,
        )
        if profile_backend_ops:
            text = _set_key(text, "logging", "profile_backend_ops", True)
            text = _set_key(
                text,
                "logging",
                "profile_backend_skip_batches",
                spec.litnicelm.profile_skip_batches,
            )
            text = _set_key(
                text,
                "logging",
                "profile_backend_steps",
                spec.litnicelm.profile_optimizer_steps,
            )
        text = _set_key(text, "paths", "journal_file", workdir / "journal.txt")
        checkpoints = {
            "latest": workdir / "latest.ckpt",
            "best": workdir / "best.ckpt",
        }
        for key, value in checkpoints.items():
            text = _set_key(text, "checkpoint", key, value)
        return text

    def write_config(
        self,
        spec: ComparisonSpec,
        precision: str,
        attention_mode: str,
        workdir: Path,
        validation_fraction: float | None = None,
        profile_backend_ops: bool = False,
    ) -> Path:
        """Write one temporary native configuration and return its path."""
        path = workdir / (
            f"litnicelm_{self._native_precision(precision)}_{attention_mode}.yaml"
        )
        path.write_text(
            self.config_text(
                spec,
                precision,
                attention_mode,
                workdir,
                validation_fraction,
                profile_backend_ops,
            )
        )
        return path

    def parse_training_output(
        self, spec: ComparisonSpec, precision: str, output: str
    ) -> EngineResult:
        """Parse the same profiler and managed-memory fields as the old harness."""
        batch_lines = re.findall(
            str(ADAPTER_PARAMS["profiler.batch_step_pattern"]), output, re.MULTILINE
        )
        if len(batch_lines) != 1:
            raise ValueError(
                "expected exactly one top-level batch_step profiler line, "
                f"found {len(batch_lines)}"
            )
        total_seconds = _seconds(batch_lines[0][0])
        steps = int(batch_lines[0][1])
        managed = re.search(r"\| Total managed\s*\|\s*([0-9.]+)", output)
        losses = re.findall(
            r"Validation epoch \d+:.*?\| train ([0-9.eE+-]+),", output
        )
        tokens = steps * spec.workload.tokens_per_step
        steady = self._steady_state_metrics(spec, output)
        return EngineResult(
            engine=self.name,
            operation="train_speed",
            metrics={
                "precision": precision,
                "sync": "per batch",
                "steps": steps,
                "tokens_per_step": spec.workload.tokens_per_step,
                "tokens_per_s": tokens / total_seconds,
                "step_ms_mean": 1000 * total_seconds / steps,
                "engine_memory_mib": float(managed.group(1)) if managed else "unknown",
                "n_layers": spec.workload.n_layers,
                "n_heads": spec.workload.n_heads,
                "d_model": spec.workload.d_model,
                "d_ff": spec.workload.d_ff,
                **({"final_train_loss": float(losses[-1])} if losses else {}),
                **steady,
            },
        )

    @staticmethod
    def _steady_state_metrics(spec: ComparisonSpec, output: str) -> dict[str, float | int]:
        """[SteadyState] throughput after warm-up."""
        metrics: dict[str, float | int] = {}
        lines = re.findall(str(ADAPTER_PARAMS["steady_state.pattern"]), output)
        if len(lines) == 1:
            warmup, total, steps = int(lines[0][0]), float(lines[0][1]), int(lines[0][2])
            if steps > 0 and total > 0:
                metrics.update(
                    {
                        "steady_warmup_steps": warmup,
                        "steady_steps": steps,
                        "steady_step_ms": 1000.0 * total / steps,
                        "steady_tokens_per_s": steps * spec.workload.tokens_per_step / total,
                    }
                )
        return metrics

    def train(
        self,
        spec: ComparisonSpec,
        precision: str,
        attention_mode: str,
        epochs: int | None = None,
        operation: str = "train",
        validation_fraction: float | None = None,
    ) -> EngineResult:
        """Run the old epoch-driven LitniceLM benchmark path once."""
        with tempfile.TemporaryDirectory(prefix="litnicelm_vs_bench_") as temporary:
            config = self.write_config(
                spec,
                precision,
                attention_mode,
                Path(temporary),
                validation_fraction,
            )
            # A new temporary run each time: fresh_new, or the dry run.
            mode = "dry_run" if operation == "dry_run" else "fresh_new"
            command = [
                str(self.binary),
                "train",
                mode,
                "--config",
                str(config),
                "--epochs",
                str(epochs or ADAPTER_PARAMS["benchmark.epochs"]),
            ]
            measured = run_sampled_process(
                command, REPOSITORY, env=self._environment(spec)
            )
            measured.gpu.verify_clock(
                spec.environment.clock_mhz,
                f"LitniceLM precision={precision} attention_mode={attention_mode}",
            )
            result = self.parse_training_output(spec, precision, measured.output)
            return EngineResult(
                engine=result.engine,
                operation=result.operation,
                metrics={
                    **result.metrics,
                    "process_wall_seconds": measured.wall_seconds,
                    "process_peak_mib": measured.gpu.process_peak_mib,
                    "sm_clock_mhz": measured.gpu.mean_clock_mhz,
                    "sm_clock_min_mhz": measured.gpu.min_clock_mhz,
                    "sm_clock_max_mhz": measured.gpu.max_clock_mhz,
                    "sm_clock_sample_count": len(measured.gpu.clock_samples_mhz),
                    "sm_clock_outlier_count": measured.gpu.clock_outlier_count(
                        spec.environment.clock_mhz
                    ),
                    "sm_clock_stable": True,
                    **measured.state_metrics(),
                    **HostPowerCondition(spec.environment).row_flags(measured.host_state),
                    "epochs": epochs or ADAPTER_PARAMS["benchmark.epochs"],
                    "validation_enabled": validation_fraction != 0.0,
                    "checkpointing_enabled": operation != "dry_run",
                },
            )

    def run(
        self, spec: ComparisonSpec, operation: str, variant: EngineVariant | None = None
    ) -> EngineResult:
        del variant
        if operation != "train_speed":
            raise NotImplementedError(f"LitniceLM operation is not implemented: {operation}")
        attention_mode = self.attention_modes(spec)[0]
        return self.train(spec, spec.workload.precisions[0], attention_mode)

