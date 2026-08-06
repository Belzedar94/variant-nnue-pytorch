"""Independent checkpoint-to-wire verifier for AliceNative-v1.

This module intentionally does not import the exporter or reuse its tensor
table, ordering code, or quantizer. Quantization is derived from IEEE-754 bit
fields and integer arithmetic, then every exported integer is compared.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from typing import Iterator, Mapping, Protocol, Sequence

import numpy as np
from safetensors import safe_open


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

WIRE_VERSION = 0xA11CE001
ARCHITECTURE_HASH = 0xEC7CCD50
FEATURE_TRANSFORMER_HASH = 0x8F4FBC46
DENSE_HASH = 0x63337116
NATIVE_WIRE_BYTES = 220_315_747
MANIFEST_SHA256 = "BFEAC25BC943190C2512B03DD3BC955FD5D3D9FE55109440B81F3DC6A7C883CA"
QUANTIZATION_CONTRACT_SHA256 = (
    "DD8571715CB7711BEE46785D0FBAC9F480ECCADD1D6CC9EF71D652554F80F9C8"
)
CHECKPOINT_SCHEMA_SHA256 = (
    "A7E667BB5B7B978E474A392960CF6A72A5F1A9B074DDFC97C6FA13166B5D3413"
)
MANIFEST_PATH = (
    Path(__file__).resolve().parent / "contracts" / "alice" / "native-nnue-v1-manifest.json"
)

INDEPENDENT_TENSOR_SHAPES = {
    "ft.bias": (1_024,),
    "threat.weight": (119_616, 1_024),
    "threat.psqt": (119_616, 8),
    "pieceSquare.weight": (45_056, 1_024),
    "pieceSquare.psqt": (45_056, 8),
    "stack.fc0.bias": (8, 32),
    "stack.fc0.weight": (8, 32, 1_024),
    "stack.fc1.bias": (8, 32),
    "stack.fc1.weight": (8, 32, 64),
    "stack.fc2.bias": (8, 1),
    "stack.fc2.weight": (8, 1, 128),
}
INDEPENDENT_WIRE_DTYPES = {
    "ft.bias": "<i2",
    "threat.weight": "i1",
    "threat.psqt": "<i4",
    "pieceSquare.weight": "<i2",
    "pieceSquare.psqt": "<i4",
    "stack.fc0.bias": "<i4",
    "stack.fc0.weight": "i1",
    "stack.fc1.bias": "<i4",
    "stack.fc1.weight": "i1",
    "stack.fc2.bias": "<i4",
    "stack.fc2.weight": "i1",
}
INDEPENDENT_FEATURE_ORDER = (
    "ft.bias",
    "threat.weight",
    "threat.psqt",
    "pieceSquare.weight",
    "pieceSquare.psqt",
)
INDEPENDENT_DENSE_ORDER = (
    "stack.fc0.bias",
    "stack.fc0.weight",
    "stack.fc1.bias",
    "stack.fc1.weight",
    "stack.fc2.bias",
    "stack.fc2.weight",
)
INDEPENDENT_METADATA = {
    "format": "alice-native-checkpoint-v1",
    "architecture": "AliceNative-v1",
    "engineCommit": "762dd1da9a5db458180b2c5db6c53dc40ec61e1a",
    "wireVersion": "A11CE001",
    "manifestSha256": MANIFEST_SHA256,
    "tensorLayout": "alice-native-tensors-v1",
    "quantization": "alice-native-quant-v1",
    "featureTransformerHash": "8F4FBC46",
    "denseHash": "63337116",
    "compositeHash": "EC7CCD50",
}


class VerificationSource(Protocol):
    def keys(self) -> Sequence[str]: ...

    def metadata(self) -> Mapping[str, str]: ...

    def shape(self, name: str) -> tuple[int, ...]: ...

    def dtype(self, name: str) -> str: ...

    def iter_chunks(self, name: str, stack: int | None = None) -> Iterator[np.ndarray]: ...


class SafeTensorVerificationSource:
    """Lazy independent reader for one immutable Safetensors checkpoint."""

    def __init__(self, path: Path):
        self.path = path
        self._context = None
        self._reader = None

    def __enter__(self) -> "SafeTensorVerificationSource":
        self._context = safe_open(self.path, framework="numpy", device="cpu")
        self._reader = self._context.__enter__()
        return self

    def __exit__(self, exception_type, exception, traceback) -> None:
        if self._context is None:
            raise AliceNativeVerificationError("The Safetensors checkpoint is not open.")
        self._context.__exit__(exception_type, exception, traceback)
        self._reader = None
        self._context = None

    @property
    def reader(self):
        if self._reader is None:
            raise AliceNativeVerificationError("The Safetensors checkpoint is not open.")
        return self._reader

    def keys(self) -> Sequence[str]:
        return tuple(self.reader.keys())

    def metadata(self) -> Mapping[str, str]:
        return dict(self.reader.metadata() or {})

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.reader.get_slice(name).get_shape())

    def dtype(self, name: str) -> str:
        return str(self.reader.get_slice(name).get_dtype())

    def iter_chunks(self, name: str, stack: int | None = None) -> Iterator[np.ndarray]:
        tensor_slice = self.reader.get_slice(name)
        shape = tuple(tensor_slice.get_shape())
        if stack is not None:
            if len(shape) < 2 or not 0 <= stack < shape[0]:
                raise AliceNativeVerificationError(f"Invalid stack {stack} for {name}.")
            yield np.ascontiguousarray(tensor_slice[stack], dtype=np.float32)
            return

        trailing = math.prod(shape[1:]) if len(shape) > 1 else 1
        rows_per_chunk = max(1, (1 << 20) // trailing)
        for start in range(0, shape[0], rows_per_chunk):
            stop = min(shape[0], start + rows_per_chunk)
            yield np.ascontiguousarray(tensor_slice[start:stop], dtype=np.float32)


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


def quantize_chunk_independently(name: str, values: np.ndarray) -> np.ndarray:
    """Vectorized integer-bit quantization independent from the export path."""

    if name not in INDEPENDENT_SPECS:
        raise AliceNativeVerificationError(f"Unknown AliceNative-v1 tensor: {name}")
    if values.dtype != np.dtype("float32") or not values.flags.c_contiguous:
        raise AliceNativeVerificationError(f"{name} must be C-order IEEE-754 binary32.")

    spec = INDEPENDENT_SPECS[name]
    bits = values.view(np.uint32).reshape(-1, order="C")
    exponent_bits = ((bits >> 23) & 0xFF).astype(np.int16)
    nonfinite = exponent_bits == 0xFF
    if bool(np.any(nonfinite)):
        index = int(np.flatnonzero(nonfinite)[0])
        raise AliceNativeVerificationError(
            f"{name} contains NaN or infinity at flat index {index}."
        )

    fraction = (bits & 0x7FFFFF).astype(np.uint64)
    normal = exponent_bits != 0
    significand = fraction.copy()
    significand[normal] |= np.uint64(1 << 23)
    exponents = np.where(normal, exponent_bits - 150, -149).astype(np.int16)
    numerators = significand * np.uint64(spec.scale)
    magnitudes = np.zeros(bits.size, dtype=np.uint64)

    nonzero = significand != 0
    for exponent in np.unique(exponents[nonzero]):
        exponent_value = int(exponent)
        positions = np.flatnonzero(nonzero & (exponents == exponent))
        current = numerators[positions]
        if exponent_value >= 0:
            limit = spec.maximum >> exponent_value
            outside = current > np.uint64(limit)
            if bool(np.any(outside)):
                index = int(positions[int(np.flatnonzero(outside)[0])])
                raise AliceNativeVerificationError(
                    f"{name} is outside its unsaturated domain at flat index {index}."
                )
            magnitudes[positions] = current << exponent_value
            continue

        shift = -exponent_value
        exact_limit = spec.maximum << shift
        if exact_limit < 1 << 64:
            outside = current > np.uint64(exact_limit)
            if bool(np.any(outside)):
                index = int(positions[int(np.flatnonzero(outside)[0])])
                raise AliceNativeVerificationError(
                    f"{name} is outside its unsaturated domain at flat index {index}."
                )

        if shift >= 64:
            continue
        quotient = current >> shift
        remainder = current - (quotient << shift)
        denominator = np.uint64(1 << shift)
        doubled = remainder << 1
        round_up = (doubled > denominator) | (
            (doubled == denominator) & ((quotient & np.uint64(1)) != 0)
        )
        magnitudes[positions] = quotient + round_up.astype(np.uint64)

    signed = magnitudes.astype(np.int64)
    negative = (bits >> 31) != 0
    signed[negative] *= -1
    invalid = (signed < spec.minimum) | (signed > spec.maximum)
    if bool(np.any(invalid)):
        index = int(np.flatnonzero(invalid)[0])
        raise AliceNativeVerificationError(
            f"{name} rounded outside its symmetric range at flat index {index}."
        )
    return signed.reshape(values.shape, order="C")


@dataclass
class VerificationStatistics:
    name: str
    shape: tuple[int, ...]
    dtype: str
    scale: int
    element_count: int = 0
    checkpoint_hash: object = field(init=False, repr=False)
    integer_hash: object = field(init=False, repr=False)
    minimum_integer: int | None = None
    maximum_integer: int | None = None
    negative_boundary_count: int = 0
    positive_boundary_count: int = 0
    wire_sections: list[dict[str, int | str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.checkpoint_hash = hashlib.sha256()
        self.integer_hash = hashlib.sha256()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _handle_sha256(source) -> tuple[str, int]:
    source.seek(0)
    digest = hashlib.sha256()
    byte_count = 0
    while chunk := source.read(1 << 20):
        digest.update(chunk)
        byte_count += len(chunk)
    source.seek(0)
    return digest.hexdigest().upper(), byte_count


def _manifest_bytes() -> bytes:
    raw = MANIFEST_PATH.read_bytes()
    if not raw.endswith(b"\n") or raw.endswith(b"\n\n"):
        raise AliceNativeVerificationError(
            "The independent native manifest must have exactly one terminal line feed."
        )
    manifest = raw[:-1]
    if len(manifest) != 1_043:
        raise AliceNativeVerificationError(
            f"Independent native manifest length changed: {len(manifest)}."
        )
    observed = hashlib.sha256(manifest).hexdigest().upper()
    if observed != MANIFEST_SHA256:
        raise AliceNativeVerificationError(
            f"Independent native manifest SHA-256 mismatch: {observed}."
        )
    return manifest


def _load_receipt(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    try:
        parsed = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AliceNativeVerificationError("The export receipt is not valid JSON.") from error
    if raw != _canonical_json_bytes(parsed):
        raise AliceNativeVerificationError("The export receipt is not canonical JSON.")
    if not isinstance(parsed, dict):
        raise AliceNativeVerificationError("The export receipt root must be an object.")
    return parsed


def _validate_source(source: VerificationSource) -> None:
    observed_keys = set(source.keys())
    expected_keys = set(INDEPENDENT_TENSOR_SHAPES)
    if observed_keys != expected_keys:
        raise AliceNativeVerificationError(
            "Checkpoint tensor inventory mismatch; "
            f"missing={sorted(expected_keys - observed_keys)}, "
            f"extra={sorted(observed_keys - expected_keys)}."
        )
    metadata = dict(source.metadata())
    if metadata != INDEPENDENT_METADATA:
        raise AliceNativeVerificationError(
            f"Checkpoint metadata mismatch; expected {INDEPENDENT_METADATA}, got {metadata}."
        )
    for name, shape in INDEPENDENT_TENSOR_SHAPES.items():
        if source.shape(name) != shape:
            raise AliceNativeVerificationError(
                f"{name} shape mismatch: expected {shape}, got {source.shape(name)}."
            )
        if source.dtype(name) != "F32":
            raise AliceNativeVerificationError(
                f"{name} must use Safetensors F32, got {source.dtype(name)}."
            )


def _read_exact(source, byte_count: int, label: str) -> bytes:
    payload = source.read(byte_count)
    if len(payload) != byte_count:
        raise AliceNativeVerificationError(
            f"The native wire is truncated in {label}: expected {byte_count}, got {len(payload)}."
        )
    return payload


def _verify_section(
    network,
    checkpoint: VerificationSource,
    statistics: VerificationStatistics,
    *,
    stack: int | None,
) -> None:
    name = statistics.name
    start = network.tell()
    section_checkpoint_hash = hashlib.sha256()
    section_integer_hash = hashlib.sha256()
    section_elements = 0
    wire_dtype = np.dtype(statistics.dtype)
    spec = INDEPENDENT_SPECS[name]

    for chunk in checkpoint.iter_chunks(name, stack=stack):
        if chunk.dtype != np.dtype("float32") or not chunk.flags.c_contiguous:
            raise AliceNativeVerificationError(f"{name} yielded a non-C-order float32 chunk.")
        expected64 = quantize_chunk_independently(name, chunk).reshape(-1, order="C")
        expected_wire = expected64.astype(wire_dtype, casting="unsafe", copy=True)
        byte_count = expected_wire.size * wire_dtype.itemsize
        observed_payload = _read_exact(network, byte_count, name)
        observed = np.frombuffer(observed_payload, dtype=wire_dtype).astype(np.int64)
        mismatch = observed != expected64
        if bool(np.any(mismatch)):
            local_index = int(np.flatnonzero(mismatch)[0])
            raise AliceNativeVerificationError(
                f"{name} integer mismatch at section index {section_elements + local_index}: "
                f"checkpoint={int(expected64[local_index])}, wire={int(observed[local_index])}."
            )

        float_payload = chunk.astype("<f4", copy=False).tobytes(order="C")
        integer_payload = expected_wire.tobytes(order="C")
        statistics.checkpoint_hash.update(float_payload)
        statistics.integer_hash.update(integer_payload)
        section_checkpoint_hash.update(float_payload)
        section_integer_hash.update(integer_payload)
        statistics.element_count += expected64.size
        section_elements += expected64.size
        if expected64.size:
            minimum = int(expected64.min())
            maximum = int(expected64.max())
            statistics.minimum_integer = (
                minimum
                if statistics.minimum_integer is None
                else min(statistics.minimum_integer, minimum)
            )
            statistics.maximum_integer = (
                maximum
                if statistics.maximum_integer is None
                else max(statistics.maximum_integer, maximum)
            )
            statistics.negative_boundary_count += int(
                np.count_nonzero(expected64 == spec.minimum)
            )
            statistics.positive_boundary_count += int(
                np.count_nonzero(expected64 == spec.maximum)
            )

    expected_shape = (
        INDEPENDENT_TENSOR_SHAPES[name][1:]
        if stack is not None
        else INDEPENDENT_TENSOR_SHAPES[name]
    )
    expected_elements = math.prod(expected_shape)
    if section_elements != expected_elements:
        raise AliceNativeVerificationError(
            f"{name} section count mismatch: expected {expected_elements}, got {section_elements}."
        )
    section: dict[str, int | str] = {
        "offset": start,
        "bytes": network.tell() - start,
        "elementCount": section_elements,
        "checkpointFloatBytesSha256": section_checkpoint_hash.hexdigest().upper(),
        "quantizedIntegerBytesSha256": section_integer_hash.hexdigest().upper(),
    }
    if stack is not None:
        section["stack"] = stack
    statistics.wire_sections.append(section)


def _expected_tensor_receipt(statistics: VerificationStatistics) -> dict[str, object]:
    return {
        "name": statistics.name,
        "shape": list(statistics.shape),
        "dtype": statistics.dtype,
        "scale": statistics.scale,
        "elementCount": statistics.element_count,
        "wireSections": statistics.wire_sections,
        "wireBytes": sum(int(section["bytes"]) for section in statistics.wire_sections),
        "checkpointFloatBytesSha256": statistics.checkpoint_hash.hexdigest().upper(),
        "quantizedIntegerBytesSha256": statistics.integer_hash.hexdigest().upper(),
        "minimumInteger": statistics.minimum_integer,
        "maximumInteger": statistics.maximum_integer,
        "negativeBoundaryCount": statistics.negative_boundary_count,
        "positiveBoundaryCount": statistics.positive_boundary_count,
        "nonFiniteCount": 0,
        "outOfRangeCount": 0,
        "saturationCount": 0,
    }


def _validated_sha256(value: str, label: str) -> str:
    canonical = value.upper()
    if re.fullmatch(r"[0-9A-F]{64}", canonical) is None:
        raise AliceNativeVerificationError(
            f"{label} must be exactly 64 hexadecimal characters."
        )
    return canonical


def verify_source_against_wire(
    checkpoint: VerificationSource,
    network_path: Path,
    receipt_path: Path,
    *,
    checkpoint_sha256: str,
    checkpoint_path: Path | None = None,
) -> dict[str, object]:
    """Independently compare every checkpoint element with one native wire."""

    checkpoint_sha256 = _validated_sha256(checkpoint_sha256, "Checkpoint SHA-256")
    if checkpoint_path is not None and _file_sha256(checkpoint_path) != checkpoint_sha256:
        raise AliceNativeVerificationError("Checkpoint SHA-256 changed before verification.")
    _validate_source(checkpoint)
    receipt = _load_receipt(receipt_path)
    manifest = _manifest_bytes()

    statistics = {
        name: VerificationStatistics(
            name,
            shape,
            INDEPENDENT_WIRE_DTYPES[name],
            INDEPENDENT_SPECS[name].scale,
        )
        for name, shape in INDEPENDENT_TENSOR_SHAPES.items()
    }

    with network_path.open("rb") as network:
        network_sha256_before, network_bytes = _handle_sha256(network)
        if network_bytes != NATIVE_WIRE_BYTES:
            raise AliceNativeVerificationError(
                f"Native wire size mismatch: expected {NATIVE_WIRE_BYTES}, got {network_bytes}."
            )
        header = _read_exact(network, 12, "header")
        version, architecture, manifest_length = struct.unpack("<III", header)
        if (version, architecture, manifest_length) != (
            WIRE_VERSION,
            ARCHITECTURE_HASH,
            len(manifest),
        ):
            raise AliceNativeVerificationError("Native wire header mismatch.")
        if _read_exact(network, manifest_length, "manifest") != manifest:
            raise AliceNativeVerificationError("Native wire manifest mismatch.")
        if struct.unpack("<I", _read_exact(network, 4, "feature hash"))[0] != FEATURE_TRANSFORMER_HASH:
            raise AliceNativeVerificationError("Native feature-transformer hash mismatch.")

        for name in INDEPENDENT_FEATURE_ORDER:
            _verify_section(network, checkpoint, statistics[name], stack=None)
        for stack in range(8):
            observed_dense_hash = struct.unpack(
                "<I", _read_exact(network, 4, f"dense hash {stack}")
            )[0]
            if observed_dense_hash != DENSE_HASH:
                raise AliceNativeVerificationError(
                    f"Native dense hash mismatch at stack {stack}."
                )
            for name in INDEPENDENT_DENSE_ORDER:
                _verify_section(network, checkpoint, statistics[name], stack=stack)

        if network.tell() != NATIVE_WIRE_BYTES or network.read(1):
            raise AliceNativeVerificationError("Native wire EOF mismatch.")
        network_sha256_after, repeated_bytes = _handle_sha256(network)
        if repeated_bytes != network_bytes or network_sha256_after != network_sha256_before:
            raise AliceNativeVerificationError("Native wire bytes changed during verification.")

    if checkpoint_path is not None and _file_sha256(checkpoint_path) != checkpoint_sha256:
        raise AliceNativeVerificationError("Checkpoint bytes changed during verification.")

    exporter_commit = receipt.get("exporterCommit")
    if not isinstance(exporter_commit, str) or re.fullmatch(r"[0-9a-f]{40}", exporter_commit) is None:
        raise AliceNativeVerificationError("Receipt exporterCommit is not a complete Git commit.")
    metadata_sha256 = hashlib.sha256(
        _canonical_json_bytes(dict(checkpoint.metadata()))
    ).hexdigest().upper()
    expected_receipt: dict[str, object] = {
        "receiptFormat": "alice-native-export-receipt-v1",
        "checkpointFormat": "alice-native-checkpoint-v1",
        "checkpointSha256": checkpoint_sha256,
        "checkpointMetadataSha256": metadata_sha256,
        "engineCommit": INDEPENDENT_METADATA["engineCommit"],
        "exporterCommit": exporter_commit,
        "quantizationContractSha256": QUANTIZATION_CONTRACT_SHA256,
        "checkpointSchemaSha256": CHECKPOINT_SCHEMA_SHA256,
        "manifestSha256": MANIFEST_SHA256,
        "wireVersion": "A11CE001",
        "architectureHash": "EC7CCD50",
        "featureTransformerHash": "8F4FBC46",
        "denseHash": "63337116",
        "networkBytes": NATIVE_WIRE_BYTES,
        "networkSha256": network_sha256_before,
        "tensors": [
            _expected_tensor_receipt(statistics[name]) for name in INDEPENDENT_TENSOR_SHAPES
        ],
    }
    if receipt != expected_receipt:
        raise AliceNativeVerificationError(
            "The canonical receipt does not match the independently reconstructed receipt."
        )

    return {
        "verificationFormat": "alice-native-independent-verification-v1",
        "checkpointSha256": checkpoint_sha256,
        "networkSha256": network_sha256_before,
        "networkBytes": NATIVE_WIRE_BYTES,
        "tensorCount": len(statistics),
        "elementCount": sum(item.element_count for item in statistics.values()),
        "mismatchCount": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Independently verify an AliceNative-v1 checkpoint and integer network."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("network", type=Path)
    parser.add_argument("receipt", type=Path)
    arguments = parser.parse_args()

    checkpoint_sha256 = _file_sha256(arguments.checkpoint)
    with SafeTensorVerificationSource(arguments.checkpoint) as source:
        report = verify_source_against_wire(
            source,
            arguments.network,
            arguments.receipt,
            checkpoint_sha256=checkpoint_sha256,
            checkpoint_path=arguments.checkpoint,
        )
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
