# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""External work root: datasets, checkpoints, exports, logs, bench records.

Same rule as the C++ PathExpander
(src/litnicelm_utils/include/litnicelm_utils/path_expander.hpp): the
LITNICELM_WORK_ROOT environment variable is required; unset or empty stops
the tool with the same message (docs/FOLDERS.md).
"""

import os
from pathlib import Path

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
