"""Compact AliceNative-v2 architecture and serialization contracts."""

from __future__ import annotations

import unittest

from alice_native_v2 import M512, S256, WIRE_HEADER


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
