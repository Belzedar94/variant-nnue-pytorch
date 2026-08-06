"""Exact quantization qualification for alice-native-quant-v1."""

from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from alice_native_export_v1 import (
    AliceNativeExportError,
    CHECKPOINT_SCHEMA_SHA256,
    QUANTIZATION_CONTRACT_SHA256,
    SPECS,
    quantize_chunk,
)
from alice_native_verify_v1 import (
    AliceNativeVerificationError,
    float32_bits,
    quantize_bits,
    quantize_chunk_independently,
)


class AliceNativeQuantizationTests(unittest.TestCase):
    def assert_quantizes(self, name: str, values: list[float], expected: list[int]) -> None:
        source = np.asarray(values, dtype=np.float32)
        exported = quantize_chunk(name, source).astype(np.int64).tolist()
        independently_verified = [quantize_bits(name, int(bits)) for bits in source.view(np.uint32)]
        vector_verified = quantize_chunk_independently(name, source).tolist()
        self.assertEqual(exported, expected)
        self.assertEqual(independently_verified, expected)
        self.assertEqual(vector_verified, expected)

    def test_contract_identities_are_frozen(self) -> None:
        self.assertEqual(
            QUANTIZATION_CONTRACT_SHA256,
            "DD8571715CB7711BEE46785D0FBAC9F480ECCADD1D6CC9EF71D652554F80F9C8",
        )
        self.assertEqual(
            CHECKPOINT_SCHEMA_SHA256,
            "A7E667BB5B7B978E474A392960CF6A72A5F1A9B074DDFC97C6FA13166B5D3413",
        )

        contract_directory = Path(__file__).resolve().parents[1] / "contracts" / "alice"
        expected = {
            "native-quant-v1.json": QUANTIZATION_CONTRACT_SHA256,
            "native-checkpoint-v1.json": CHECKPOINT_SCHEMA_SHA256,
        }
        for name, expected_sha in expected.items():
            with self.subTest(contract=name):
                raw = (contract_directory / name).read_bytes()
                canonical = (
                    json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":")).encode(
                        "ascii"
                    )
                    + b"\n"
                )
                self.assertEqual(raw, canonical)
                self.assertEqual(hashlib.sha256(raw).hexdigest().upper(), expected_sha)

    def test_power_of_two_half_ties_are_nearest_even(self) -> None:
        self.assert_quantizes(
            "ft.bias",
            [0.5 / 256, 1.5 / 256, 2.5 / 256, -0.5 / 256, -1.5 / 256, -2.5 / 256],
            [0, 2, 2, 0, -2, -2],
        )

    def test_psqt_non_power_of_two_half_ties_are_nearest_even(self) -> None:
        self.assert_quantizes(
            "threat.psqt",
            [1 / 256, 3 / 256, -1 / 256, -3 / 256],
            [38, 112, -38, -112],
        )

    def test_all_tensor_scales_match_the_independent_quantizer(self) -> None:
        for spec in SPECS:
            with self.subTest(tensor=spec.name):
                values = np.asarray(
                    [0.0, -0.0, 1 / spec.scale, -1 / spec.scale, 17 / spec.scale],
                    dtype=np.float32,
                )
                observed = quantize_chunk(spec.name, values).astype(np.int64).tolist()
                independent = [
                    quantize_bits(spec.name, int(bits)) for bits in values.view(np.uint32)
                ]
                self.assertEqual(observed, [0, 0, 1, -1, 17])
                self.assertEqual(independent, observed)

    def test_exact_symmetric_boundaries_pass_and_one_ulp_outside_fails(self) -> None:
        for spec in SPECS:
            with self.subTest(tensor=spec.name):
                upper = np.float32(spec.maximum / spec.scale)
                lower = np.float32(spec.minimum / spec.scale)
                if float(upper) * spec.scale <= spec.maximum:
                    self.assertEqual(
                        int(quantize_chunk(spec.name, np.asarray([upper], dtype=np.float32))[0]),
                        spec.maximum,
                    )
                    self.assertEqual(
                        int(
                            quantize_chunk_independently(
                                spec.name, np.asarray([upper], dtype=np.float32)
                            )[0]
                        ),
                        spec.maximum,
                    )
                if float(lower) * spec.scale >= spec.minimum:
                    self.assertEqual(
                        int(quantize_chunk(spec.name, np.asarray([lower], dtype=np.float32))[0]),
                        spec.minimum,
                    )
                    self.assertEqual(
                        int(
                            quantize_chunk_independently(
                                spec.name, np.asarray([lower], dtype=np.float32)
                            )[0]
                        ),
                        spec.minimum,
                    )

                outside = np.nextafter(upper, np.float32(math.inf), dtype=np.float32)
                with self.assertRaises(AliceNativeExportError):
                    quantize_chunk(spec.name, np.asarray([outside], dtype=np.float32))
                with self.assertRaises(AliceNativeVerificationError):
                    quantize_bits(spec.name, float32_bits(float(outside)))
                with self.assertRaises(AliceNativeVerificationError):
                    quantize_chunk_independently(
                        spec.name, np.asarray([outside], dtype=np.float32)
                    )

    def test_nonfinite_and_wrong_dtype_are_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(AliceNativeExportError):
                    quantize_chunk("ft.bias", np.asarray([value], dtype=np.float32))
                with self.assertRaises(AliceNativeVerificationError):
                    quantize_bits("ft.bias", float32_bits(value))
                with self.assertRaises(AliceNativeVerificationError):
                    quantize_chunk_independently(
                        "ft.bias", np.asarray([value], dtype=np.float32)
                    )

        with self.assertRaises(AliceNativeExportError):
            quantize_chunk("ft.bias", np.asarray([0.0], dtype=np.float64))

    def test_finite_subnormals_and_negative_zero_quantize_to_zero(self) -> None:
        values = np.asarray([np.float32(1e-45), np.float32(-1e-45), np.float32(-0.0)])
        self.assertEqual(quantize_chunk("ft.bias", values).tolist(), [0, 0, 0])
        self.assertEqual(
            [quantize_bits("ft.bias", int(bits)) for bits in values.view(np.uint32)],
            [0, 0, 0],
        )
        self.assertEqual(quantize_chunk_independently("ft.bias", values).tolist(), [0, 0, 0])

    def test_vector_verifier_matches_scalar_bit_arithmetic(self) -> None:
        random = np.random.default_rng(0xA11CE001)
        for spec in SPECS:
            with self.subTest(tensor=spec.name):
                source = random.uniform(-0.49, 0.49, size=4_096).astype(np.float32)
                scalar = np.asarray(
                    [quantize_bits(spec.name, int(bits)) for bits in source.view(np.uint32)],
                    dtype=np.int64,
                )
                vector = quantize_chunk_independently(spec.name, source)
                self.assertTrue(np.array_equal(vector, scalar))

                random_bits = random.integers(0, 1 << 32, size=4_096, dtype=np.uint32)
                valid_bits: list[int] = []
                valid_results: list[int] = []
                for bits in random_bits:
                    try:
                        result = quantize_bits(spec.name, int(bits))
                    except AliceNativeVerificationError:
                        continue
                    valid_bits.append(int(bits))
                    valid_results.append(result)
                bit_source = np.asarray(valid_bits, dtype=np.uint32).view(np.float32).copy()
                bit_vector = quantize_chunk_independently(spec.name, bit_source)
                self.assertEqual(bit_vector.tolist(), valid_results)

    def test_vector_verifier_rejects_nonfinite_and_out_of_domain_values(self) -> None:
        for value in (math.nan, math.inf, -math.inf, 1.0):
            with self.subTest(value=value):
                with self.assertRaises(AliceNativeVerificationError):
                    quantize_chunk_independently(
                        "threat.weight", np.asarray([value], dtype=np.float32)
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
