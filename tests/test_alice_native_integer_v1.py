"""Stage-by-stage integer inference qualification for AliceNative-v1."""

from __future__ import annotations

import unittest

from alice_native_integer_v1 import (
    AliceNativeInferenceError,
    BLACK,
    SparseNativeParameters,
    WHITE,
    evaluate_integer,
    trunc0,
)


def empty_features() -> tuple[list[list[int]], list[list[int]]]:
    return [[], []], [[], []]


class AliceNativeIntegerTests(unittest.TestCase):
    def test_phase_boundaries_are_exact(self) -> None:
        pieces, threats = empty_features()
        parameters = SparseNativeParameters()
        expected = {
            2: 0,
            4: 0,
            5: 1,
            8: 1,
            9: 2,
            12: 2,
            13: 3,
            16: 3,
            17: 4,
            20: 4,
            21: 5,
            24: 5,
            25: 6,
            28: 6,
            29: 7,
            32: 7,
        }
        for piece_count, phase in expected.items():
            with self.subTest(piece_count=piece_count):
                trace = evaluate_integer(parameters, pieces, threats, WHITE, piece_count)
                self.assertEqual(trace["phase"], phase)

    def test_product_pooling_and_side_to_move_order(self) -> None:
        parameters = SparseNativeParameters()
        white_row = [0] * 1_024
        white_row[0] = white_row[512] = 255
        black_row = [0] * 1_024
        black_row[1] = black_row[513] = 255
        parameters.piece_weight = {10: white_row, 20: black_row}
        pieces = [[10], [20]]
        threats = [[], []]

        white = evaluate_integer(parameters, pieces, threats, WHITE, 2)
        black = evaluate_integer(parameters, pieces, threats, BLACK, 2)
        self.assertEqual(white["transformedByPerspective"][WHITE][:2], [127, 0])
        self.assertEqual(white["transformedByPerspective"][BLACK][:2], [0, 127])
        self.assertEqual(white["transformedInput"][:2], [127, 0])
        self.assertEqual(white["transformedInput"][512:514], [0, 127])
        self.assertEqual(black["transformedInput"][:2], [0, 127])
        self.assertEqual(black["transformedInput"][512:514], [127, 0])

    def test_negative_square_linear_concatenation_and_skip(self) -> None:
        parameters = SparseNativeParameters()
        parameters.fc0_bias[0][0] = -16_384
        parameters.fc0_bias[0][1] = 16_384
        parameters.fc0_bias[0][30] = 100
        parameters.fc0_bias[0][31] = -50
        parameters.fc1_bias[0][0] = -8_192
        parameters.fc1_bias[0][1] = 8_192
        parameters.fc2_weight[0][0][0] = 1
        parameters.fc2_weight[0][0][32] = 2
        parameters.fc2_weight[0][0][64] = 3
        parameters.fc2_weight[0][0][96] = 4
        pieces, threats = empty_features()

        trace = evaluate_integer(parameters, pieces, threats, WHITE, 2)
        self.assertEqual(trace["fc0Squared"][:2], [127, 127])
        self.assertEqual(trace["fc0Linear"][:2], [0, 127])
        self.assertEqual(trace["fc1Squared"][:2], [127, 127])
        self.assertEqual(trace["fc1Linear"][:2], [0, 127])
        self.assertEqual(trace["fc2Raw"], 127 + 0 + 3 * 127 + 4 * 0)
        self.assertEqual(trace["skip"], 150)

    def test_positional_and_psqt_components_are_divided_separately(self) -> None:
        parameters = SparseNativeParameters()
        parameters.fc0_bias[0][30] = 26
        psqt = [30] + [0] * 7
        parameters.piece_psqt = {7: psqt}
        trace = evaluate_integer(parameters, [[7], []], [[], []], WHITE, 2)

        self.assertEqual(trace["positionalRaw16"], 15)
        self.assertEqual(trace["psqtRaw16"], 15)
        self.assertEqual(trace["positionalValue"], 0)
        self.assertEqual(trace["psqtValue"], 0)
        self.assertEqual(trace["nativeNnueValue"], 0)
        self.assertEqual(trunc0(trace["positionalRaw16"] + trace["psqtRaw16"], 16), 1)

    def test_negative_odd_psqt_division_is_toward_zero(self) -> None:
        parameters = SparseNativeParameters()
        parameters.piece_psqt = {3: [-3] + [0] * 7}
        trace = evaluate_integer(parameters, [[3], []], [[], []], WHITE, 2)
        self.assertEqual(trace["psqtRaw16"], -1)

    def test_accumulator_and_squared_activation_domain_violations_fail(self) -> None:
        pieces, threats = empty_features()
        accumulator_overflow = SparseNativeParameters()
        accumulator_overflow.ft_bias[0] = 32_768
        with self.assertRaisesRegex(AliceNativeInferenceError, "ft.accumulator"):
            evaluate_integer(accumulator_overflow, pieces, threats, WHITE, 2)

        squared_domain = SparseNativeParameters()
        squared_domain.fc0_bias[0][0] = 32_768
        with self.assertRaisesRegex(AliceNativeInferenceError, r"fc0\[0\]"):
            evaluate_integer(squared_domain, pieces, threats, WHITE, 2)

    def test_invalid_piece_count_and_side_are_rejected(self) -> None:
        pieces, threats = empty_features()
        parameters = SparseNativeParameters()
        for piece_count in (1, 33):
            with self.assertRaises(AliceNativeInferenceError):
                evaluate_integer(parameters, pieces, threats, WHITE, piece_count)
        with self.assertRaises(AliceNativeInferenceError):
            evaluate_integer(parameters, pieces, threats, 2, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
