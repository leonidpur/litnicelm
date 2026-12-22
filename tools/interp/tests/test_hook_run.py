# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""interp.hook_run: the v2 reader on hand-made directories."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from interp.hook_run import HookRun, HookRunError
from interp.tests.fixtures import D, write_export, write_run


class HookRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.w = write_export(self.dir / "export")

    def tearDown(self):
        self.tmp.cleanup()

    def test_ragged_rows(self):
        data = write_run(self.dir / "run", self.w, lengths=(1, 3, 2))
        run = HookRun(self.dir / "run")
        self.assertEqual(len(run), 3)
        p = run.prompt(1)
        self.assertEqual(p.positions, [0, 1, 2])
        self.assertEqual(p.rows.shape, (3, 3, D))
        np.testing.assert_array_equal(p.rows, data[1:4])
        self.assertEqual(run.point_index(2), 2)
        self.assertIsNone(run.point_index(5))

    def test_refuses_v1(self):
        d = self.dir / "v1"
        d.mkdir()
        (d / "manifest.json").write_text("{}")
        with self.assertRaisesRegex(HookRunError, "no hook_run.json"):
            HookRun(d)

    def test_refuses_wrong_format(self):
        write_run(self.dir / "run", self.w)
        f = self.dir / "run" / "hook_run.json"
        meta = json.loads(f.read_text())
        meta["format"] = "litnicelm-capture-v1"
        f.write_text(json.dumps(meta))
        with self.assertRaisesRegex(HookRunError, "format"):
            HookRun(self.dir / "run")

    def test_refuses_truncated_data(self):
        write_run(self.dir / "run", self.w)
        f = self.dir / "run" / "hook_run.f32"
        f.write_bytes(f.read_bytes()[:-4])
        with self.assertRaisesRegex(HookRunError, "bytes"):
            HookRun(self.dir / "run")

    def test_refuses_bad_row_offset(self):
        write_run(self.dir / "run", self.w, lengths=(2, 2))
        f = self.dir / "run" / "hook_run.json"
        meta = json.loads(f.read_text())
        meta["prompts"][1]["row_offset"] = 1
        f.write_text(json.dumps(meta))
        with self.assertRaisesRegex(HookRunError, "prompt 1: rows"):
            HookRun(self.dir / "run")


if __name__ == "__main__":
    unittest.main()
