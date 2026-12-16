# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""External work root: datasets, checkpoints, exports, logs, bench records.

Same rule as the C++ PathExpander
(src/litnicelm_utils/include/litnicelm_utils/path_expander.hpp): the
LITNICELM_WORK_ROOT environment variable is required; unset or empty stops
the tool with the same message (docs/FOLDERS.md). expand_config_paths
expands ${LITNICELM_WORK_ROOT} in the same run-config keys as
src/config/config_mapper.cpp (is_path_key).
"""

import os
from pathlib import Path
from typing import Any

VARIABLE = "LITNICELM_WORK_ROOT"
MISSING = (
    "LITNICELM_WORK_ROOT is required: the directory for datasets, "
    "checkpoints, logs and run records (see docs/FOLDERS.md)"
)


def work_root() -> Path:
    """Return the work root from the environment; exit when it is not set."""
    value = os.environ.get(VARIABLE)
    if not value:
        raise SystemExit(MISSING)
    return Path(value)


# Run-config keys whose values are paths, as is_path_key in
# src/config/config_mapper.cpp.
PATH_KEYS = (
    "paths.journal_file",
    "checkpoint.source",
    "checkpoint.latest",
    "checkpoint.best",
    "tokenizer.training_corpus",
    "tokenizer.bpe_corpus_file",
    "tokenizer.artifacts_dir",
    "tokenizer.bpe_artifacts_dir",
    "tokenizer.bpe_vocab_file",
    "tokenizer.bpe_merges_file",
    "tokenization.input_corpus",
    "tokenization.output_binary",
    "tracking.tensorboard.dir",
    "tracking.runs.dir",
    "tracking.journal.path",
)


def expand(value: str, root: Path) -> str:
    """Replace ${LITNICELM_WORK_ROOT} in value by root, as PathExpander::expand:
    any other ${...}, or an unterminated ${, is an error."""
    root_text = str(root)
    while len(root_text) > 1 and root_text.endswith("/"):
        root_text = root_text[:-1]
    out = []
    pos = 0
    while True:
        open_ = value.find("${", pos)
        if open_ < 0:
            out.append(value[pos:])
            return "".join(out)
        close = value.find("}", open_ + 2)
        if close < 0:
            raise ValueError(f"unterminated ${{ in path: {value}")
        name = value[open_ + 2:close]
        if name != VARIABLE:
            raise ValueError(
                f"unknown variable ${{{name}}} in path: {value} "
                f"(only ${{{VARIABLE}}} is supported)")
        out.append(value[pos:open_])
        out.append(root_text)
        pos = close + 1


def expand_config_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    """Expand ${LITNICELM_WORK_ROOT} in the PATH_KEYS of a parsed run config,
    in place; other keys are left as they are. Requires the work root, as
    loading a config in litnicelm does. Returns cfg."""
    root = work_root()
    for key in PATH_KEYS:
        *parents, leaf = key.split(".")
        node = cfg
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict) and isinstance(node.get(leaf), str):
            try:
                node[leaf] = expand(node[leaf], root)
            except ValueError as e:
                raise ValueError(f"{key}: {e}") from None
    return cfg
