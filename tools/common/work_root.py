# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""External work root: datasets, checkpoints, exports, bench logs.

Same rule as the C++ PathExpander
(src/litnicelm_utils/include/litnicelm_utils/path_expander.hpp): the
LITNICELM_WORK_ROOT environment variable, or DEFAULT_ROOT when it is unset or
empty. Keep the two defaults identical.
"""

import os
from pathlib import Path

VARIABLE = "LITNICELM_WORK_ROOT"
DEFAULT_ROOT = "/mnt/ext_ssd/litnicelm"


def work_root() -> Path:
    """Return the work root from the environment, or the default."""
    return Path(os.environ.get(VARIABLE) or DEFAULT_ROOT)
