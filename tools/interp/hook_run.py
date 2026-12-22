# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Reader for a hook-run output directory, format litnicelm-hook-run-v2
(docs/HOOKS.md section 4): hook_run.json, hook_run.f32, vocab.json.

The data is memory-mapped, not read whole: rows [n_rows, n_points, d_model]
float32, one row per captured (prompt, position).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT = "litnicelm-hook-run-v2"


class HookRunError(ValueError):
    pass


@dataclass(frozen=True)
class Prompt:
    index: int
    ids: list            # the prompt's token ids
    positions: list      # absolute position of each row
    top_k_position: int  # the position the engine's top_k predicts from
    top_k: list          # [{id, token, logit, prob}], engine F32 logits
    rows: np.ndarray     # [n_rows, n_points, d_model] float32 (a view)


class HookRun:
    def __init__(self, path):
        self.path = Path(path)
        meta_file = self.path / "hook_run.json"
        if not meta_file.is_file():
            raise HookRunError(f"{self.path}: no hook_run.json (not a v2 hook-run directory)")
        self.meta = json.loads(meta_file.read_text())
        if self.meta.get("format") != FORMAT:
            raise HookRunError(f"{meta_file}: format {self.meta.get('format')!r}, want {FORMAT!r}")
        data = self.meta["data"]
        if data["dtype"] != "float32" or data["byte_order"] != "little" or data["layout"] != "rows":
            raise HookRunError(f"{meta_file}: data {data['dtype']}/{data['byte_order']}/"
                               f"{data['layout']}, want float32/little/rows")
        n_rows, n_points, d_model = data["shape"]
        data_file = self.path / data["file"]
        size = data_file.stat().st_size
        if size != data["bytes"] or size != n_rows * n_points * d_model * 4:
            raise HookRunError(f"{data_file}: {size} bytes, hook_run.json says {data['bytes']} "
                               f"for shape {data['shape']}")
        self.data = (np.memmap(data_file, dtype="<f4", mode="r", shape=(n_rows, n_points, d_model))
                     if size else np.zeros((0, n_points, d_model), np.float32))
        self.vocab = json.loads((self.path / self.meta["vocab"]).read_text())
        model = self.meta["model"]
        if len(self.vocab) != model["vocab_size"]:
            raise HookRunError(f"vocab.json has {len(self.vocab)} tokens, model has "
                               f"{model['vocab_size']}")
        if d_model != model["d_model"]:
            raise HookRunError(f"data d_model {d_model} != model d_model {model['d_model']}")
        self.points = list(self.meta["points"])
        if len(self.points) != n_points:
            raise HookRunError(f"{len(self.points)} points listed, data has {n_points}")
        at = 0
        for p in self.meta["prompts"]:
            if p["row_offset"] != at or p["n_rows"] != len(p["positions_abs"]):
                raise HookRunError(f"prompt {p['index']}: rows {p['row_offset']}+{p['n_rows']}, "
                                   f"expected offset {at} and {len(p['positions_abs'])} rows")
            at += p["n_rows"]
        if at != n_rows:
            raise HookRunError(f"prompts cover {at} rows, data has {n_rows}")

    @property
    def model(self):
        return self.meta["model"]

    @property
    def precision(self):
        return self.meta["model"]["precision"]

    @property
    def checkpoint_sha256(self):
        return self.meta["provenance"]["checkpoint"]["sha256"]

    def __len__(self):
        return len(self.meta["prompts"])

    def prompt(self, i):
        p = self.meta["prompts"][i]
        rows = self.data[p["row_offset"]:p["row_offset"] + p["n_rows"]]
        return Prompt(p["index"], p["ids"], p["positions_abs"], p["top_k_position"],
                      p["top_k"], rows)

    def prompts(self):
        for i in range(len(self)):
            yield self.prompt(i)

    def point_index(self, point):
        """Index of `point` in the data's point axis, or None when not captured."""
        return self.points.index(point) if point in self.points else None
