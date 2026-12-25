# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Compact, reproducible JSON result reporting."""

from dataclasses import asdict
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Sequence

from ..measure.environment import backend_overlay_identity, power_state, software_versions
from ..spec import ComparisonSpec
from ..verticals.base import VerticalResult


def _command_output(command: list[str]) -> str:
    completed = subprocess.run(command, capture_output=True, text=True)
    return completed.stdout.strip() if completed.returncode == 0 else "unavailable"


def _json_value(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def write_json(
    path: Path,
    spec: ComparisonSpec,
    results: Sequence[VerticalResult],
    raw_log_directory: Path,
    status: str = "complete",
) -> None:
    """Write the spec, environment metadata, and every structured result row."""
    payload = {
        "status": status,
        "spec": _json_value(asdict(spec)),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "git_commit": _command_output(["git", "rev-parse", "HEAD"]),
            # Tracked files differ from git_commit: the run is not reproducible
            # from the commit alone (untracked files are ignored).
            "git_dirty": _command_output(
                ["git", "status", "--porcelain", "--untracked-files=no"]
            )
            != "",
            "gpu": _command_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version",
                    "--format=csv,noheader",
                ]
            ),
            "raw_logs": str(raw_log_directory),
            "versions": software_versions(),
            "backend_overlays": backend_overlay_identity(spec.litnicelm.backend_overlays),
            "state_at_write": power_state(),
        },
        "verticals": [
            {
                "name": result.vertical,
                "rows": [
                    {
                        "engine": row.engine,
                        "operation": row.operation,
                        **row.metrics,
                    }
                    for row in result.engines
                ],
            }
            for result in results
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")

