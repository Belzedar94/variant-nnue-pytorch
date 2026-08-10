"""Compact AliceNative-v2 architecture and serialization contracts."""

from __future__ import annotations

import unittest
from pathlib import Path
import struct
import tempfile

from alice_native_v2 import M512, S256, WIRE_HEADER, export_zero_fixture, verify_fixture


class AliceNativeV2Tests(unittest.TestCase):
    def test_frozen_payload_budgets(self) -> None:
        self.assertEqual(S256.payload_bytes, 24_586_564)
        self.assertEqual(M512.payload_bytes, 47_721_284)
        self.assertLess(S256.manifest()["serializedBytes"], 24_588_000)
        self.assertLess(M512.manifest()["serializedBytes"], 47_723_000)

    def test_manifest_is_self_consistent(self) -> None:
        for architecture, width in ((S256, 256), (M512, 512)):
            with self.subTest(profile=architecture.profile):
                manifest = architecture.manifest()
                self.assertEqual(manifest["manifestBytes"], len(__import__("json").dumps(
                    manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
                ).encode("ascii")))
                self.assertEqual(
                    manifest["serializedBytes"],
                    WIRE_HEADER.size + manifest["manifestBytes"] + architecture.payload_bytes,
                )
                self.assertEqual(manifest["profile"]["transformerHalfWidth"], width)
                self.assertEqual(manifest["features"]["pieceSquare"]["dimensions"], 45_056)
                self.assertIsNone(manifest["features"]["threat"])
                self.assertIsNone(manifest["features"]["pair"])

    def test_zero_fixture_is_loadable_and_component_hashes_are_not_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "zero.nnue"
            receipt = export_zero_fixture(path, S256)
            self.assertEqual(receipt, verify_fixture(path))
            with path.open("rb") as stream:
                stream.seek(WIRE_HEADER.size + S256.manifest()["manifestBytes"])
                self.assertEqual(struct.unpack("<I", stream.read(4))[0], S256.feature_transformer_hash)
                stream.seek(S256.feature_bytes - 4, 1)
                self.assertEqual(struct.unpack("<I", stream.read(4))[0], S256.dense_hash)

    def test_fixture_component_hash_corruption_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "zero.nnue"
            export_zero_fixture(path, S256)
            with path.open("r+b") as stream:
                stream.seek(WIRE_HEADER.size + S256.manifest()["manifestBytes"])
                stream.write(b"\0\0\0\0")
            with self.assertRaisesRegex(ValueError, "feature hash"):
                verify_fixture(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
