# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""interp.head and interp.logit_lens on hand-made directories."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from interp.head import OutputHead
from interp.logit_lens import BF16_NOTE, LensError, main, run_lens
from interp.tests.fixtures import D, N_LAYERS, V, head_logits, write_export, write_run


class HeadTest(unittest.TestCase):
    def test_matches_reference_formula(self):
        with tempfile.TemporaryDirectory() as t:
            w = write_export(Path(t) / "e")
            head = OutputHead.from_export(Path(t) / "e")
            x = np.random.default_rng(3).normal(0, 2, (5, D)).astype(np.float32)
            np.testing.assert_allclose(head.logits(x), head_logits(w, x), rtol=1e-12, atol=1e-12)
            self.assertEqual((head.d_model, head.vocab_size), (D, V))

    def test_layernorm_by_hand(self):
        head = OutputHead(np.ones(2), np.zeros(2), np.eye(2), 0.0)
        # mean 2, biased variance 1 -> [-1, 1]
        np.testing.assert_allclose(head.logits(np.array([1.0, 3.0])), [-1.0, 1.0])


class LensTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.w = write_export(self.dir / "export")

    def tearDown(self):
        self.tmp.cleanup()

    def test_ragged_all_positions(self):
        write_run(self.dir / "run", self.w, lengths=(1, 3, 2))
        lens = run_lens(self.dir / "run", self.dir / "export", top_k=2)
        self.assertEqual([len(p["positions"]) for p in lens["prompts"]], [1, 3, 2])
        self.assertEqual(lens["self_check"]["top1_agree"], 3)
        self.assertLess(lens["self_check"]["max_rel_logit_diff"], 1e-6)
        last = lens["prompts"][1]["positions"][-1]["points"]
        # at the final point the final top-1 is rank 0 and KL is 0
        self.assertEqual(last[N_LAYERS]["final_top1_rank"], 0)
        self.assertAlmostEqual(last[N_LAYERS]["kl_final"], 0.0, places=12)
        self.assertTrue(all(p["kl_final"] >= -1e-12 for p in last))
        self.assertEqual(len(last[0]["top"]), 2)
        self.assertEqual(lens["notes"], [])

    def test_refuses_checkpoint_mismatch(self):
        write_run(self.dir / "run", self.w, sha="cd" * 32)
        with self.assertRaisesRegex(LensError, "!= captured checkpoint sha256"):
            run_lens(self.dir / "run", self.dir / "export")
        lens = run_lens(self.dir / "run", self.dir / "export", allow_mismatch=True)
        self.assertTrue(lens["notes"][0].startswith("MISMATCH ALLOWED"))

    def test_refuses_export_without_source(self):
        w = write_export(self.dir / "old", sha=None)
        write_run(self.dir / "run", w)
        with self.assertRaisesRegex(LensError, "not recorded"):
            run_lens(self.dir / "run", self.dir / "old")

    def test_self_check_fails_on_wrong_head(self):
        write_run(self.dir / "run", self.w, engine_shift=0.5)
        with self.assertRaisesRegex(LensError, "does not reproduce"):
            run_lens(self.dir / "run", self.dir / "export")

    def test_self_check_needs_last_point(self):
        write_run(self.dir / "run", self.w, points=(0, 1))
        with self.assertRaisesRegex(LensError, "needs point 2"):
            run_lens(self.dir / "run", self.dir / "export")

    def test_bf16_note_printed(self):
        write_run(self.dir / "run", self.w, lengths=(2,), precision="bf16_mixed")
        out = io.StringIO()
        with redirect_stdout(out):
            rc = main(["--run", str(self.dir / "run"), "--export", str(self.dir / "export")])
        self.assertEqual(rc, 0)
        self.assertIn(BF16_NOTE, out.getvalue())
        self.assertEqual(BF16_NOTE, "bf16 capture: lens exact only to ~1e-3, recapture in "
                                    "fp32 for exact results")


if __name__ == "__main__":
    unittest.main()
