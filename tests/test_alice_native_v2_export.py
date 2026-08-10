"""Focused qualification for real AliceNative-v2 export and verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from alice_native_export_v2 import (
    AliceNativeV2ExportError,
    _validate_tensor_mapping,
    quantize_chunk,
)
from alice_native_verify_v2 import (
    AliceNativeV2VerificationError,
    IntegerParameters,
    evaluate_integer_trace,
    float32_bits,
    quantize_bits_independently,
    quantize_chunk_independently,
)


class AliceNativeV2QuantizationTests(unittest.TestCase):
    def test_integer_scale_ties_are_nearest_even(self) -> None:
        source = np.asarray([1 / 128, 3 / 128, -1 / 128, -3 / 128], dtype=np.float32)
        exported = quantize_chunk("stack.fc1.weight", source)
        verified = quantize_chunk_independently("stack.fc1.weight", source)
        self.assertEqual(exported.tolist(), [0, 2, 0, -2])
        self.assertEqual(verified.tolist(), [0, 2, 0, -2])

    def test_rational_fc2_quantization_matches_bit_oracle(self) -> None:
        generator = np.random.default_rng(0xA11CE201)
        source = generator.uniform(-1.6, 1.6, size=1024).astype(np.float32)
        exported = quantize_chunk("stack.fc2.weight", source).astype(np.int64)
        scalar = np.asarray(
            [
                quantize_bits_independently("stack.fc2.weight", int(bits))
                for bits in source.view(np.uint32)
            ],
            dtype=np.int64,
        )
        vector = quantize_chunk_independently("stack.fc2.weight", source)
        np.testing.assert_array_equal(exported, scalar)
        np.testing.assert_array_equal(exported, vector)

    def test_nonfinite_and_unsaturated_overflow_are_rejected(self) -> None:
        with self.assertRaisesRegex(AliceNativeV2ExportError, "non-finite"):
            quantize_chunk("ft.bias", np.asarray([float("nan")], dtype=np.float32))
        with self.assertRaisesRegex(AliceNativeV2ExportError, "unsaturated"):
            quantize_chunk("stack.fc1.weight", np.asarray([2.0], dtype=np.float32))
        with self.assertRaises(AliceNativeV2VerificationError):
            quantize_bits_independently("stack.fc1.weight", float32_bits(2.0))


class AliceNativeV2CheckpointRejectionTests(unittest.TestCase):
    def test_missing_extra_wrong_shape_and_nonfinite_reject(self) -> None:
        shapes = {"a": (2,), "b": (1,)}
        valid = {"a": torch.zeros(2), "b": torch.zeros(1)}
        self.assertEqual(set(_validate_tensor_mapping(valid, shapes, "fixture")), set(shapes))
        for invalid in (
            {"a": torch.zeros(2)},
            {**valid, "extra": torch.zeros(1)},
            {"a": torch.zeros(3), "b": torch.zeros(1)},
            {"a": torch.tensor([0.0, float("inf")]), "b": torch.zeros(1)},
        ):
            with self.assertRaises(AliceNativeV2ExportError):
                _validate_tensor_mapping(invalid, shapes, "fixture")

    def test_tensor_aliases_reject(self) -> None:
        storage = torch.zeros(3)
        with self.assertRaisesRegex(AliceNativeV2ExportError, "aliases"):
            _validate_tensor_mapping(
                {"a": storage[:2], "b": storage[2:]},
                {"a": (2,), "b": (1,)},
                "fixture",
            )


class AliceNativeV2ContractTests(unittest.TestCase):
    def test_contract_files_are_canonical_and_hash_frozen(self) -> None:
        root = Path(__file__).resolve().parents[1] / "contracts" / "alice"
        expected = {
            "native-quant-v2-compact-v1.json": "561B9040F0FC33A36DC05EDC700C9F40130D0B467EF78E957BAA743BB2EEC14F",
            "native-checkpoint-v2-m512-expanded-v1.json": "5B925781C27B6DF05824BCC79D8CBD46685A130C1608ED3A645EC62A55A808B2",
        }
        for name, expected_sha in expected.items():
            with self.subTest(contract=name):
                raw = (root / name).read_bytes()
                canonical = (
                    json.dumps(
                        json.loads(raw),
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=True,
                    ).encode("ascii")
                    + b"\n"
                )
                self.assertEqual(raw, canonical)
                self.assertEqual(hashlib.sha256(raw).hexdigest().upper(), expected_sha)

    def test_scalar_integer_reference_exposes_every_stage(self) -> None:
        parameters = IntegerParameters(
            ft_bias=np.zeros(512, dtype=np.int16),
            piece_weight=np.zeros((45_056, 512), dtype=np.int16),
            piece_psqt=np.zeros((45_056, 8), dtype=np.int32),
            fc0_bias=np.zeros((8, 16), dtype=np.int32),
            fc0_weight=np.zeros((8, 16, 1_024), dtype=np.int8),
            fc1_bias=np.zeros((8, 32), dtype=np.int32),
            fc1_weight=np.zeros((8, 32, 32), dtype=np.int8),
            fc2_bias=np.zeros((8, 1), dtype=np.int32),
            fc2_weight=np.zeros((8, 1, 32), dtype=np.int8),
        )
        result = evaluate_integer_trace(
            parameters,
            {
                "schema": "alice-native-v2-index-trace-v1",
                "sideToMove": 0,
                "pieceCount": 2,
                "phase": 0,
                "pieceFeatures": [[0, 1], [2, 3]],
            },
        )
        self.assertEqual(result["nativeNnueValue"], 0)
        self.assertEqual(len(result["denseInput"]), 1_024)
        self.assertEqual(len(result["fc0Linear"]), 16)
        self.assertEqual(len(result["fc1Input"]), 32)
        self.assertFalse(result["adjustedEntertainmentWeightingApplied"])

    def test_independent_verifier_does_not_import_exporter(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "alice_native_verify_v2.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("alice_native_export_v2", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
