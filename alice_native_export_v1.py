"""Canonical quantization primitives for AliceNative-v1 export.

The historical writer is intentionally not imported. Full checkpoint and wire
orchestration is added only after these primitives and their independent
verification path are frozen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


QUANTIZATION_ID = "alice-native-quant-v1"
QUANTIZATION_CONTRACT_SHA256 = (
    "DD8571715CB7711BEE46785D0FBAC9F480ECCADD1D6CC9EF71D652554F80F9C8"
)
CHECKPOINT_SCHEMA_SHA256 = (
    "A7E667BB5B7B978E474A392960CF6A72A5F1A9B074DDFC97C6FA13166B5D3413"
)


class AliceNativeExportError(ValueError):
    """Raised when a checkpoint element cannot be exported losslessly."""


@dataclass(frozen=True)
class QuantizationSpec:
    name: str
    scale: int
    wire_dtype: str
    minimum: int
    maximum: int

    @property
    def numpy_dtype(self) -> np.dtype:
        return np.dtype(self.wire_dtype)


SPECS = (
    QuantizationSpec("ft.bias", 256, "<i2", -32_767, 32_767),
    QuantizationSpec("threat.weight", 256, "i1", -127, 127),
    QuantizationSpec("threat.psqt", 9_600, "<i4", -2_147_483_647, 2_147_483_647),
    QuantizationSpec("pieceSquare.weight", 256, "<i2", -32_767, 32_767),
    QuantizationSpec(
        "pieceSquare.psqt", 9_600, "<i4", -2_147_483_647, 2_147_483_647
    ),
    QuantizationSpec("stack.fc0.bias", 16_384, "<i4", -2_147_483_647, 2_147_483_647),
    QuantizationSpec("stack.fc0.weight", 128, "i1", -127, 127),
    QuantizationSpec("stack.fc1.bias", 8_192, "<i4", -2_147_483_647, 2_147_483_647),
    QuantizationSpec("stack.fc1.weight", 64, "i1", -127, 127),
    QuantizationSpec("stack.fc2.bias", 16_384, "<i4", -2_147_483_647, 2_147_483_647),
    QuantizationSpec("stack.fc2.weight", 128, "i1", -127, 127),
)
SPEC_BY_NAME = {spec.name: spec for spec in SPECS}


def quantize_chunk(name: str, values: np.ndarray) -> np.ndarray:
    """Quantize a C-order float32 chunk with exact binary64 products and RNE-even."""

    if name not in SPEC_BY_NAME:
        raise AliceNativeExportError(f"Unknown AliceNative-v1 tensor: {name}")
    if values.dtype != np.dtype("float32"):
        raise AliceNativeExportError(f"{name} must be IEEE-754 binary32, got {values.dtype}.")

    spec = SPEC_BY_NAME[name]
    finite = np.isfinite(values)
    if not bool(np.all(finite)):
        flat_index = int(np.flatnonzero(~finite.reshape(-1, order="C"))[0])
        raise AliceNativeExportError(f"{name} contains a non-finite value at flat index {flat_index}.")

    # A binary32 significand multiplied by every v1 integer scale is exact in
    # binary64. Domain comparison therefore happens before nearest-even rounding.
    scaled = values.astype(np.float64, copy=False) * spec.scale
    outside = (scaled < spec.minimum) | (scaled > spec.maximum)
    if bool(np.any(outside)):
        flat_index = int(np.flatnonzero(outside.reshape(-1, order="C"))[0])
        value = values.reshape(-1, order="C")[flat_index]
        raise AliceNativeExportError(
            f"{name} is outside its unsaturated domain at flat index {flat_index}: {value!r}."
        )

    rounded = np.rint(scaled)
    invalid = (rounded < spec.minimum) | (rounded > spec.maximum)
    if bool(np.any(invalid)):
        flat_index = int(np.flatnonzero(invalid.reshape(-1, order="C"))[0])
        raise AliceNativeExportError(
            f"{name} rounded outside its symmetric integer range at flat index {flat_index}."
        )

    result = rounded.astype(spec.numpy_dtype, casting="unsafe", copy=True)
    if not result.flags.c_contiguous:
        result = np.ascontiguousarray(result)
    return result
