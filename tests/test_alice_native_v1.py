"""Trainer-side AliceNative-v1 trace qualification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

from alice_native_v1 import (
    AliceFenError,
    AliceFullThreatsRelV1,
    AliceHalfKAv2HmRelV1,
    BASE_THREAT_DIMENSIONS,
    Position,
    piece_feature_index,
    trace_fen,
)


TEST_DIRECTORY = Path(__file__).resolve().parent
FIXTURE_PATH = TEST_DIRECTORY / "fixtures" / "alice_native_v1.json"


def trace_sha256(fen: str) -> str:
    payload = json.dumps(trace_fen(fen), sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest().upper()


class AliceNativeV1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_frozen_identity(self) -> None:
        self.assertEqual(AliceHalfKAv2HmRelV1.name, "AliceHalfKAv2_hm_Rel-v1")
        self.assertEqual(AliceHalfKAv2HmRelV1.hash, 0x5280C41E)
        self.assertEqual(AliceHalfKAv2HmRelV1.dimensions, 45_056)
        self.assertEqual(AliceFullThreatsRelV1.name, "AliceFullThreats_Rel-v1")
        self.assertEqual(AliceFullThreatsRelV1.hash, 0x6EE7B82C)
        self.assertEqual(AliceFullThreatsRelV1.dimensions, 119_616)

    def test_hand_computed_indices(self) -> None:
        self.assertEqual(piece_feature_index(0, 1, 12, "A", 4, "A"), 43_660)
        self.assertEqual(piece_feature_index(0, 1, 28, "B", 4, "A"), 44_380)

    def test_sealed_engine_parity_traces(self) -> None:
        for case in self.fixture["positions"]:
            with self.subTest(case=case["id"]):
                self.assertEqual(trace_sha256(case["fen"]), case["traceSha256"])

    def test_board_swap_invariance_and_local_sensitivity(self) -> None:
        by_id = {case["id"]: case for case in self.fixture["positions"]}
        source = trace_fen(by_id["golden-same"]["fen"])
        swapped = trace_fen(by_id["global-board-swap"]["fen"])
        mutated = trace_fen(by_id["local-layer-mutation"]["fen"])

        for perspective in range(2):
            source_numeric = (
                [(item["index"], item["relation"]) for item in source[perspective]["pieceFeatures"]],
                [(item["index"], item["relation"]) for item in source[perspective]["threatFeatures"]],
            )
            swapped_numeric = (
                [(item["index"], item["relation"]) for item in swapped[perspective]["pieceFeatures"]],
                [(item["index"], item["relation"]) for item in swapped[perspective]["threatFeatures"]],
            )
            self.assertEqual(source_numeric, swapped_numeric)

        source_pawn = next(item for item in source[0]["pieceFeatures"] if item["piece"] == "wP")
        mutated_pawn = next(item for item in mutated[0]["pieceFeatures"] if item["piece"] == "wP")
        self.assertEqual(mutated_pawn["index"] - source_pawn["index"], 704)

    def test_threat_relation_and_cross_layer_negative_control(self) -> None:
        by_id = {case["id"]: case for case in self.fixture["positions"]}
        same = trace_fen(by_id["threat-same"]["fen"])[0]["threatFeatures"]
        other = trace_fen(by_id["threat-other"]["fen"])[0]["threatFeatures"]
        cross = trace_fen(by_id["threat-cross-layer"]["fen"])[0]["threatFeatures"]

        selector = lambda item: (
            item["attacker"] == "wR"
            and item["from"] == "a1"
            and item["attacked"] == "bN"
            and item["to"] == "a8"
        )
        same_edge = next(item for item in same if selector(item))
        other_edge = next(item for item in other if selector(item))
        self.assertFalse(any(selector(item) for item in cross))
        self.assertEqual(other_edge["index"] - same_edge["index"], BASE_THREAT_DIMENSIONS)
        self.assertGreater(other_edge["index"], 65_535)

    def test_noncanonical_or_ambiguous_state_is_rejected(self) -> None:
        invalid = (
            "4k3/8/8/8/8/8/4P3/4K3 w - e3 0 1",
            "4k3/8/8/8/8/8/4P3/4K| w - - 0 1",
            "4k3/8/8/8/8/8/4||P3/4K3 w - - 0 1",
        )
        for fen in invalid:
            with self.subTest(fen=fen):
                with self.assertRaises(AliceFenError):
                    Position.from_fen(fen)


if __name__ == "__main__":
    unittest.main(verbosity=2)
