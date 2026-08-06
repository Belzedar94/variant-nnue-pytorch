"""Independent exact-binary32 verifier primitives for AliceNative-v1.

This module intentionally does not import the exporter or reuse its tensor
table. Quantization is derived from IEEE-754 bit fields and integer arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct


class AliceNativeVerificationError(ValueError):
    """Raised when a source value violates the frozen native contract."""


@dataclass(frozen=True)
class IndependentSpec:
    scale: int
    minimum: int
    maximum: int


INDEPENDENT_SPECS = {
    "ft.bias": IndependentSpec(256, -32_767, 32_767),
    "threat.weight": IndependentSpec(256, -127, 127),
    "threat.psqt": IndependentSpec(9_600, -2_147_483_647, 2_147_483_647),
    "pieceSquare.weight": IndependentSpec(256, -32_767, 32_767),
    "pieceSquare.psqt": IndependentSpec(9_600, -2_147_483_647, 2_147_483_647),
    "stack.fc0.bias": IndependentSpec(16_384, -2_147_483_647, 2_147_483_647),
    "stack.fc0.weight": IndependentSpec(128, -127, 127),
    "stack.fc1.bias": IndependentSpec(8_192, -2_147_483_647, 2_147_483_647),
    "stack.fc1.weight": IndependentSpec(64, -127, 127),
    "stack.fc2.bias": IndependentSpec(16_384, -2_147_483_647, 2_147_483_647),
    "stack.fc2.weight": IndependentSpec(128, -127, 127),
}


def float32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def quantize_bits(name: str, bits: int) -> int:
    """Quantize one binary32 bit pattern by exact rational nearest-even rounding."""

    if name not in INDEPENDENT_SPECS:
        raise AliceNativeVerificationError(f"Unknown AliceNative-v1 tensor: {name}")
    if not 0 <= bits <= 0xFFFFFFFF:
        raise AliceNativeVerificationError("A binary32 bit pattern must be an unsigned u32.")

    spec = INDEPENDENT_SPECS[name]
    sign = -1 if bits >> 31 else 1
    exponent_bits = (bits >> 23) & 0xFF
    fraction = bits & 0x7FFFFF
    if exponent_bits == 0xFF:
        raise AliceNativeVerificationError(f"{name} contains NaN or infinity.")
    if exponent_bits == 0:
        significand = fraction
        exponent = -149
    else:
        significand = (1 << 23) | fraction
        exponent = exponent_bits - 127 - 23

    if significand == 0:
        return 0

    numerator = significand * spec.scale
    if exponent >= 0:
        numerator <<= exponent
        denominator = 1
    else:
        denominator = 1 << -exponent

    if numerator > spec.maximum * denominator:
        raise AliceNativeVerificationError(f"{name} is outside its unsaturated domain.")

    quotient, remainder = divmod(numerator, denominator)
    doubled = remainder * 2
    if doubled > denominator or (doubled == denominator and quotient % 2):
        quotient += 1
    result = sign * quotient
    if not spec.minimum <= result <= spec.maximum:
        raise AliceNativeVerificationError(f"{name} rounded outside its symmetric range.")
    return result
