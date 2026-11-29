# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""common.work_root: expansion rules match PathExpander and config_mapper."""

import os
import unittest
from pathlib import Path
from unittest import mock

from common.work_root import VARIABLE, expand, expand_config_paths


class ExpandTest(unittest.TestCase):
    def test_placeholder_replaced(self):
        self.assertEqual(expand("${LITNICELM_WORK_ROOT}/a/b.bin", Path("/w")), "/w/a/b.bin")

    def test_trailing_slash_dropped(self):
        self.assertEqual(expand("${LITNICELM_WORK_ROOT}/x", Path("/w/")), "/w/x")

    def test_no_placeholder_unchanged(self):
        self.assertEqual(expand("/abs/x.ckpt", Path("/w")), "/abs/x.ckpt")

    def test_unknown_variable_is_error(self):
        with self.assertRaisesRegex(ValueError, "unknown variable"):
            expand("${HOME}/x", Path("/w"))

    def test_unterminated_is_error(self):
        with self.assertRaisesRegex(ValueError, "unterminated"):
            expand("${LITNICELM_WORK_ROOT/x", Path("/w"))


class ExpandConfigPathsTest(unittest.TestCase):
    def cfg(self):
        return {
            "paths": {"model_file_best": "${LITNICELM_WORK_ROOT}/p/best.ckpt"},
            "tokenization": {"output_binary": "${LITNICELM_WORK_ROOT}/p/d.bin"},
            "tracking": {"runs": {"dir": "${LITNICELM_WORK_ROOT}/runs"}},
            "inference": {"prompt": "${LITNICELM_WORK_ROOT} stays text"},
        }

    def test_path_keys_expanded_others_kept(self):
        with mock.patch.dict(os.environ, {VARIABLE: "/w"}):
            cfg = expand_config_paths(self.cfg())
        self.assertEqual(cfg["paths"]["model_file_best"], "/w/p/best.ckpt")
        self.assertEqual(cfg["tokenization"]["output_binary"], "/w/p/d.bin")
        self.assertEqual(cfg["tracking"]["runs"]["dir"], "/w/runs")
        self.assertEqual(cfg["inference"]["prompt"], "${LITNICELM_WORK_ROOT} stays text")

    def test_missing_sections_ignored(self):
        with mock.patch.dict(os.environ, {VARIABLE: "/w"}):
            self.assertEqual(expand_config_paths({"model": {"n_layers": 2}}),
                             {"model": {"n_layers": 2}})

    def test_error_names_key(self):
        with mock.patch.dict(os.environ, {VARIABLE: "/w"}):
            with self.assertRaisesRegex(ValueError, "paths.journal_file: unknown variable"):
                expand_config_paths({"paths": {"journal_file": "${X}/j.txt"}})

    def test_work_root_required(self):
        env = {k: v for k, v in os.environ.items() if k != VARIABLE}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(SystemExit):
                expand_config_paths(self.cfg())


if __name__ == "__main__":
    unittest.main()
