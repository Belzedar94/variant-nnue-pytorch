"""Sparse integer reference inference for AliceNative-v1 qualification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


WHITE = 0
BLACK = 1
L1 = 1_024
TRANSFORMED_HALF = 512
PSQT_BUCKETS = 8
STACKS = 8
HIDDEN = 32
I16_MIN = -32_768
I16_MAX = 32_767
I32_MIN = -2_147_483_648
I32_MAX = 2_147_483_647


class AliceNativeInferenceError(ValueError):
    """Raised when integer inference leaves a qualified arithmetic domain."""


def _zeros(rows: int, columns: int) -> list[list[int]]:
    return [[0] * columns for _ in range(rows)]


def _zero_stack_weights(rows: int, outputs: int, inputs: int) -> list[list[list[int]]]:
    return [[[0] * inputs for _ in range(outputs)] for _ in range(rows)]


@dataclass
class SparseNativeParameters:
    """Logical integer tensors with sparse feature rows and complete dense stacks."""

    ft_bias: list[int] = field(default_factory=lambda: [0] * L1)
    piece_weight: Mapping[int, Sequence[int]] = field(default_factory=dict)
    threat_weight: Mapping[int, Sequence[int]] = field(default_factory=dict)
    piece_psqt: Mapping[int, Sequence[int]] = field(default_factory=dict)
    threat_psqt: Mapping[int, Sequence[int]] = field(default_factory=dict)
    fc0_bias: list[list[int]] = field(default_factory=lambda: _zeros(STACKS, HIDDEN))
    fc0_weight: list[list[list[int]]] = field(
        default_factory=lambda: _zero_stack_weights(STACKS, HIDDEN, L1)
    )
    fc1_bias: list[list[int]] = field(default_factory=lambda: _zeros(STACKS, HIDDEN))
    fc1_weight: list[list[list[int]]] = field(
        default_factory=lambda: _zero_stack_weights(STACKS, HIDDEN, 64)
    )
    fc2_bias: list[list[int]] = field(default_factory=lambda: _zeros(STACKS, 1))
    fc2_weight: list[list[list[int]]] = field(
        default_factory=lambda: _zero_stack_weights(STACKS, 1, 128)
    )


def trunc0(numerator: int, denominator: int) -> int:
    """Signed integer division toward zero."""

    if denominator <= 0:
        raise AliceNativeInferenceError("The integer reference requires a positive denominator.")
    quotient = abs(numerator) // denominator
    return -quotient if numerator < 0 else quotient


def _checked_i16(value: int, label: str) -> int:
    if not I16_MIN <= value <= I16_MAX:
        raise AliceNativeInferenceError(f"{label} is outside the signed-i16 domain: {value}.")
    return value


def _checked_i32(value: int, label: str) -> int:
    if not I32_MIN <= value <= I32_MAX:
        raise AliceNativeInferenceError(f"{label} is outside the signed-i32 domain: {value}.")
    return value


def _row(mapping: Mapping[int, Sequence[int]], index: int, width: int, label: str) -> Sequence[int]:
    row = mapping.get(index)
    if row is None:
        return (0,) * width
    if len(row) != width:
        raise AliceNativeInferenceError(f"{label}[{index}] has width {len(row)}, expected {width}.")
    return row


def _affine(weights: Sequence[Sequence[int]], biases: Sequence[int], inputs: Sequence[int], label: str) -> list[int]:
    if len(weights) != len(biases):
        raise AliceNativeInferenceError(f"{label} row and bias counts differ.")
    result: list[int] = []
    for output, (row, bias) in enumerate(zip(weights, biases, strict=True)):
        if len(row) != len(inputs):
            raise AliceNativeInferenceError(
                f"{label}.weight[{output}] has width {len(row)}, expected {len(inputs)}."
            )
        total = int(bias)
        for weight, value in zip(row, inputs, strict=True):
            total += int(weight) * int(value)
        result.append(_checked_i32(total, f"{label}[{output}]"))
    return result


def _linear(value: int, shift: int) -> int:
    return min(127, max(0, value // (1 << shift)))


def _square(value: int, shift: int, label: str) -> int:
    _checked_i16(value, label)
    return min(127, (value * value) // (1 << (2 * shift + 7)))


def evaluate_integer(
    parameters: SparseNativeParameters,
    piece_features: Sequence[Sequence[int]],
    threat_features: Sequence[Sequence[int]],
    side_to_move: int,
    piece_count: int,
) -> dict[str, object]:
    """Return every normative integer stage for one Alice position."""

    if side_to_move not in (WHITE, BLACK):
        raise AliceNativeInferenceError("Side to move must be WHITE or BLACK.")
    if len(piece_features) != 2 or len(threat_features) != 2:
        raise AliceNativeInferenceError("Exactly two perspective feature lists are required.")
    if len(parameters.ft_bias) != L1:
        raise AliceNativeInferenceError("ft.bias must contain exactly 1,024 lanes.")
    if not 2 <= piece_count <= 32:
        raise AliceNativeInferenceError("AliceNative-v1 requires between 2 and 32 pieces.")

    accumulators: list[list[int]] = []
    psqt_accumulators: list[list[int]] = []
    for perspective in (WHITE, BLACK):
        accumulator = [int(value) for value in parameters.ft_bias]
        psqt = [0] * PSQT_BUCKETS
        for index in piece_features[perspective]:
            weights = _row(parameters.piece_weight, index, L1, "pieceSquare.weight")
            psqt_weights = _row(parameters.piece_psqt, index, PSQT_BUCKETS, "pieceSquare.psqt")
            for lane, value in enumerate(weights):
                accumulator[lane] += int(value)
            for bucket, value in enumerate(psqt_weights):
                psqt[bucket] += int(value)
        for index in threat_features[perspective]:
            weights = _row(parameters.threat_weight, index, L1, "threat.weight")
            psqt_weights = _row(parameters.threat_psqt, index, PSQT_BUCKETS, "threat.psqt")
            for lane, value in enumerate(weights):
                accumulator[lane] += int(value)
            for bucket, value in enumerate(psqt_weights):
                psqt[bucket] += int(value)

        accumulators.append(
            [_checked_i16(value, f"ft.accumulator[{perspective},{lane}]") for lane, value in enumerate(accumulator)]
        )
        psqt_accumulators.append(
            [_checked_i32(value, f"psqt.accumulator[{perspective},{bucket}]") for bucket, value in enumerate(psqt)]
        )

    transformed: list[list[int]] = []
    for perspective in (WHITE, BLACK):
        current: list[int] = []
        for lane in range(TRANSFORMED_HALF):
            left = min(255, max(0, accumulators[perspective][lane]))
            right = min(255, max(0, accumulators[perspective][lane + TRANSFORMED_HALF]))
            current.append((left * right) // 512)
        transformed.append(current)

    dense_input = transformed[side_to_move] + transformed[side_to_move ^ 1]
    phase = (piece_count - 1) // 4
    z0 = _affine(parameters.fc0_weight[phase], parameters.fc0_bias[phase], dense_input, "fc0")
    s0 = [_square(value, 7, f"fc0[{index}]") for index, value in enumerate(z0)]
    r0 = [_linear(value, 7) for value in z0]
    y1 = s0 + r0

    z1 = _affine(parameters.fc1_weight[phase], parameters.fc1_bias[phase], y1, "fc1")
    s1 = [_square(value, 6, f"fc1[{index}]") for index, value in enumerate(z1)]
    r1 = [_linear(value, 6) for value in z1]
    y2 = s0 + r0 + s1 + r1

    z2_values = _affine(parameters.fc2_weight[phase], parameters.fc2_bias[phase], y2, "fc2")
    if len(z2_values) != 1:
        raise AliceNativeInferenceError("fc2 must produce exactly one output.")
    z2 = z2_values[0]
    skip = int(z0[30]) - int(z0[31])
    fwd_out = _checked_i32(int(z2) + skip, "fwdOut")
    positional_raw16 = _checked_i32(trunc0(fwd_out * 9_600, 16_384), "positionalRaw16")
    psqt_difference = (
        int(psqt_accumulators[side_to_move][phase])
        - int(psqt_accumulators[side_to_move ^ 1][phase])
    )
    psqt_raw16 = _checked_i32(trunc0(psqt_difference, 2), "psqtRaw16")
    positional_value = trunc0(positional_raw16, 16)
    psqt_value = trunc0(psqt_raw16, 16)

    return {
        "featureAccumulator": accumulators,
        "psqtAccumulator": psqt_accumulators,
        "transformedByPerspective": transformed,
        "transformedInput": dense_input,
        "phase": phase,
        "fc0Raw": z0,
        "fc0Squared": s0,
        "fc0Linear": r0,
        "fc1Raw": z1,
        "fc1Squared": s1,
        "fc1Linear": r1,
        "fc2Raw": z2,
        "skip": skip,
        "fwdOut": fwd_out,
        "positionalRaw16": positional_raw16,
        "psqtRaw16": psqt_raw16,
        "positionalValue": positional_value,
        "psqtValue": psqt_value,
        "nativeNnueValue": positional_value + psqt_value,
    }
