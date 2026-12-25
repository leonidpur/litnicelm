# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Backend overlay settings: YAML key, per-precision modes, recorded identity."""

import dataclasses
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ..engines.litnicelm import LitniceLMEngine, _yaml_value
from ..measure.environment import backend_overlay_identity
from ..run import OVERLAY_ATTENTION_MODES, SPEC
from ..spec import LitniceLMSettings


class OverlaySettingsTest(unittest.TestCase):
    def test_list_value_renders_as_flow_sequence(self) -> None:
        self.assertEqual(_yaml_value((Path("/a/x.so"), Path("/b/y.so"))), '["/a/x.so", "/b/y.so"]')

    def test_modes_for_precision(self) -> None:
        settings = LitniceLMSettings(attention_modes_by_precision=OVERLAY_ATTENTION_MODES)
        self.assertEqual(settings.modes_for("fp32"), ("preset:portable_fused",))
        self.assertEqual(settings.modes_for("bf16"), ("preset:max_fused",))
        self.assertEqual(LitniceLMSettings().modes_for("fp32"), ())

    def test_config_has_overlays_only_when_set(self) -> None:
        engine = LitniceLMEngine()
        with tempfile.TemporaryDirectory() as temporary:
            plain = engine.config_text(SPEC, "fp32", "unfused", Path(temporary))
            spec = dataclasses.replace(
                SPEC,
                litnicelm=LitniceLMSettings(backend_overlays=(Path("/r/libo.so"),)),
            )
            with_overlay = engine.config_text(spec, "fp32", "unfused", Path(temporary))
        self.assertNotIn("overlays:", plain)
        self.assertIn('overlays: ["/r/libo.so"]', with_overlay)


class LibraryPathTest(unittest.TestCase):
    def test_no_library_path_inherits(self) -> None:
        self.assertIsNone(LitniceLMEngine._environment(SPEC))

    def test_library_path_is_prepended(self) -> None:
        spec = dataclasses.replace(
            SPEC, litnicelm=LitniceLMSettings(library_path=(Path("/l1"), Path("/l2")))
        )
        environment = LitniceLMEngine._environment(spec)
        self.assertTrue(environment["LD_LIBRARY_PATH"].startswith("/l1:/l2"))


class OverlayIdentityTest(unittest.TestCase):
    def _release(self, directory: Path, sha256: str | None = None) -> Path:
        library = directory / "libo.so"
        library.write_bytes(b"overlay bytes")
        digest = hashlib.sha256(b"overlay bytes").hexdigest()
        manifest = {"plugin": "o", "version": "1.2.3", "file": "libo.so",
                    "sha256": sha256 or digest}
        (directory / "manifest.json").write_text(json.dumps(manifest))
        return library

    def test_identity_from_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = self._release(Path(temporary))
            [identity] = backend_overlay_identity((library,))
        self.assertEqual(identity["plugin"], "o")
        self.assertEqual(identity["version"], "1.2.3")
        self.assertEqual(identity["sha256"], hashlib.sha256(b"overlay bytes").hexdigest())

    def test_sha256_mismatch_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = self._release(Path(temporary), sha256="0" * 64)
            with self.assertRaises(RuntimeError):
                backend_overlay_identity((library,))

    def test_no_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary) / "libo.so"
            library.write_bytes(b"x")
            [identity] = backend_overlay_identity((library,))
        self.assertEqual(identity["version"], "unavailable")


if __name__ == "__main__":
    unittest.main()
