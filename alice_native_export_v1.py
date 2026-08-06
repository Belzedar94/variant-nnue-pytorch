"""Strict checkpoint validation and canonical AliceNative-v1 wire export.

The historical writer is intentionally not imported. Every source tensor is
preflighted, quantized again while writing, and compared across both passes
before a create-if-absent network and receipt pair can be published.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
from typing import Iterator, Mapping, Protocol, Sequence

import numpy as np
from safetensors import safe_open


QUANTIZATION_ID = "alice-native-quant-v1"
QUANTIZATION_CONTRACT_SHA256 = (
    "DD8571715CB7711BEE46785D0FBAC9F480ECCADD1D6CC9EF71D652554F80F9C8"
)
CHECKPOINT_SCHEMA_SHA256 = (
    "A7E667BB5B7B978E474A392960CF6A72A5F1A9B074DDFC97C6FA13166B5D3413"
)
MANIFEST_SHA256 = "BFEAC25BC943190C2512B03DD3BC955FD5D3D9FE55109440B81F3DC6A7C883CA"

WIRE_VERSION = 0xA11CE001
ARCHITECTURE_HASH = 0xEC7CCD50
FEATURE_TRANSFORMER_HASH = 0x8F4FBC46
DENSE_HASH = 0x63337116
NATIVE_WIRE_BYTES = 220_315_747
CONTRACT_DIRECTORY = Path(__file__).resolve().parent / "contracts" / "alice"
MANIFEST_PATH = CONTRACT_DIRECTORY / "native-nnue-v1-manifest.json"

TENSOR_SHAPES = {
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
FEATURE_TENSORS = (
    "ft.bias",
    "threat.weight",
    "threat.psqt",
    "pieceSquare.weight",
    "pieceSquare.psqt",
)
DENSE_TENSORS = (
    "stack.fc0.bias",
    "stack.fc0.weight",
    "stack.fc1.bias",
    "stack.fc1.weight",
    "stack.fc2.bias",
    "stack.fc2.weight",
)
EXPECTED_METADATA = {
    "format": "alice-native-checkpoint-v1",
    "architecture": "AliceNative-v1",
    "engineCommit": "762dd1da9a5db458180b2c5db6c53dc40ec61e1a",
    "wireVersion": "A11CE001",
    "manifestSha256": MANIFEST_SHA256,
    "tensorLayout": "alice-native-tensors-v1",
    "quantization": QUANTIZATION_ID,
    "featureTransformerHash": "8F4FBC46",
    "denseHash": "63337116",
    "compositeHash": "EC7CCD50",
}


class AliceNativeExportError(ValueError):
    """Raised when a checkpoint element cannot be exported losslessly."""


class CheckpointSource(Protocol):
    def keys(self) -> Sequence[str]: ...

    def metadata(self) -> Mapping[str, str]: ...

    def shape(self, name: str) -> tuple[int, ...]: ...

    def dtype(self, name: str) -> str: ...

    def iter_chunks(self, name: str, stack: int | None = None) -> Iterator[np.ndarray]: ...


class SafeTensorSource:
    """Lazy CPU reader for a strict Alice native export checkpoint."""

    def __init__(self, path: Path):
        self.path = path
        self._context = None
        self._reader = None

    def __enter__(self) -> "SafeTensorSource":
        self._context = safe_open(self.path, framework="numpy", device="cpu")
        self._reader = self._context.__enter__()
        return self

    def __exit__(self, exception_type, exception, traceback) -> None:
        assert self._context is not None
        self._context.__exit__(exception_type, exception, traceback)
        self._reader = None
        self._context = None

    @property
    def reader(self):
        if self._reader is None:
            raise AliceNativeExportError("The Safetensors checkpoint is not open.")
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
                raise AliceNativeExportError(f"Invalid stack {stack} for {name}.")
            yield np.ascontiguousarray(tensor_slice[stack], dtype=np.float32)
            return

        trailing = math.prod(shape[1:]) if len(shape) > 1 else 1
        rows_per_chunk = max(1, (1 << 20) // trailing)
        for start in range(0, shape[0], rows_per_chunk):
            stop = min(shape[0], start + rows_per_chunk)
            yield np.ascontiguousarray(tensor_slice[start:stop], dtype=np.float32)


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


@dataclass
class TensorStatistics:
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

    def __post_init__(self) -> None:
        self.checkpoint_hash = hashlib.sha256()
        self.integer_hash = hashlib.sha256()


def _canonical_contract(path: Path, expected_sha256: str) -> bytes:
    raw = path.read_bytes()
    canonical = (
        json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":")).encode("ascii")
        + b"\n"
    )
    if raw != canonical:
        raise AliceNativeExportError(f"Contract is not canonical JSON: {path}")
    observed = hashlib.sha256(raw).hexdigest().upper()
    if observed != expected_sha256:
        raise AliceNativeExportError(
            f"Contract SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {observed}."
        )
    return raw


def _manifest_bytes() -> bytes:
    raw = MANIFEST_PATH.read_bytes()
    if not raw.endswith(b"\n") or raw.endswith(b"\n\n"):
        raise AliceNativeExportError("The native manifest must have exactly one terminal line feed.")
    manifest = raw[:-1]
    if len(manifest) != 1_043:
        raise AliceNativeExportError(f"Native manifest length changed: {len(manifest)}.")
    observed = hashlib.sha256(manifest).hexdigest().upper()
    if observed != MANIFEST_SHA256:
        raise AliceNativeExportError(
            f"Native manifest SHA-256 mismatch: expected {MANIFEST_SHA256}, got {observed}."
        )
    return manifest


def validate_source(source: CheckpointSource) -> None:
    """Validate exact checkpoint identity without loading complete tensors."""

    _canonical_contract(CONTRACT_DIRECTORY / "native-quant-v1.json", QUANTIZATION_CONTRACT_SHA256)
    _canonical_contract(CONTRACT_DIRECTORY / "native-checkpoint-v1.json", CHECKPOINT_SCHEMA_SHA256)
    _manifest_bytes()

    observed_keys = set(source.keys())
    expected_keys = set(TENSOR_SHAPES)
    missing = sorted(expected_keys - observed_keys)
    extra = sorted(observed_keys - expected_keys)
    if missing or extra:
        raise AliceNativeExportError(
            f"Checkpoint tensor inventory mismatch; missing={missing}, extra={extra}."
        )
    observed_metadata = dict(source.metadata())
    if observed_metadata != EXPECTED_METADATA:
        raise AliceNativeExportError(
            f"Checkpoint metadata mismatch; expected {EXPECTED_METADATA}, got {observed_metadata}."
        )
    for name, shape in TENSOR_SHAPES.items():
        observed_shape = source.shape(name)
        if observed_shape != shape:
            raise AliceNativeExportError(
                f"{name} shape mismatch: expected {shape}, got {observed_shape}."
            )
        if source.dtype(name) != "F32":
            raise AliceNativeExportError(
                f"{name} must use Safetensors F32, got {source.dtype(name)}."
            )


def _preflight(source: CheckpointSource) -> tuple[dict[str, TensorStatistics], dict[str, np.ndarray]]:
    statistics: dict[str, TensorStatistics] = {}
    retained_dense: dict[str, np.ndarray] = {}

    for name, shape in TENSOR_SHAPES.items():
        spec = SPEC_BY_NAME[name]
        stats = TensorStatistics(name, shape, spec.wire_dtype, spec.scale)
        dense_chunks: list[np.ndarray] = []
        for chunk in source.iter_chunks(name):
            if chunk.dtype != np.dtype("float32") or not chunk.flags.c_contiguous:
                raise AliceNativeExportError(f"{name} yielded a non-C-order float32 chunk.")
            quantized = quantize_chunk(name, chunk)
            float_bytes = chunk.astype("<f4", copy=False).tobytes(order="C")
            integer_bytes = quantized.tobytes(order="C")
            stats.checkpoint_hash.update(float_bytes)
            stats.integer_hash.update(integer_bytes)
            stats.element_count += chunk.size
            if chunk.size:
                minimum = int(quantized.min())
                maximum = int(quantized.max())
                stats.minimum_integer = (
                    minimum if stats.minimum_integer is None else min(stats.minimum_integer, minimum)
                )
                stats.maximum_integer = (
                    maximum if stats.maximum_integer is None else max(stats.maximum_integer, maximum)
                )
                stats.negative_boundary_count += int(np.count_nonzero(quantized == spec.minimum))
                stats.positive_boundary_count += int(np.count_nonzero(quantized == spec.maximum))
            if name in DENSE_TENSORS:
                dense_chunks.append(quantized)

        expected_elements = math.prod(shape)
        if stats.element_count != expected_elements:
            raise AliceNativeExportError(
                f"{name} element count mismatch: expected {expected_elements}, got {stats.element_count}."
            )
        statistics[name] = stats
        if dense_chunks:
            retained_dense[name] = np.concatenate(
                [chunk.reshape(-1, order="C") for chunk in dense_chunks]
            ).reshape(shape)

    _validate_dense_envelopes(retained_dense)
    return statistics, retained_dense


def _affine_bounds(weights: np.ndarray, biases: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weights64 = weights.astype(np.int64, copy=False)
    biases64 = biases.astype(np.int64, copy=False)
    lower = biases64 + 127 * np.minimum(weights64, 0).sum(axis=1, dtype=np.int64)
    upper = biases64 + 127 * np.maximum(weights64, 0).sum(axis=1, dtype=np.int64)
    return lower, upper


def _require_bounds(
    label: str,
    lower: np.ndarray,
    upper: np.ndarray,
    minimum: int,
    maximum: int,
    domain: str,
) -> None:
    invalid = (lower < minimum) | (upper > maximum)
    if bool(np.any(invalid)):
        row = int(np.flatnonzero(invalid)[0])
        raise AliceNativeExportError(
            f"{label} affine envelope exceeds {domain} at row {row}: "
            f"[{int(lower[row])}, {int(upper[row])}]."
        )


def _validate_dense_envelopes(tensors: Mapping[str, np.ndarray]) -> None:
    for stack in range(8):
        fc0_lower, fc0_upper = _affine_bounds(
            tensors["stack.fc0.weight"][stack], tensors["stack.fc0.bias"][stack]
        )
        fc1_lower, fc1_upper = _affine_bounds(
            tensors["stack.fc1.weight"][stack], tensors["stack.fc1.bias"][stack]
        )
        fc2_lower, fc2_upper = _affine_bounds(
            tensors["stack.fc2.weight"][stack], tensors["stack.fc2.bias"][stack]
        )
        _require_bounds(
            f"stack[{stack}].fc0", fc0_lower, fc0_upper, -32_768, 32_767, "signed i16"
        )
        _require_bounds(
            f"stack[{stack}].fc1", fc1_lower, fc1_upper, -32_768, 32_767, "signed i16"
        )
        _require_bounds(
            f"stack[{stack}].fc2",
            fc2_lower,
            fc2_upper,
            -2_147_483_648,
            2_147_483_647,
            "signed i32",
        )
        fwd_lower = fc2_lower[0] + fc0_lower[30] - fc0_upper[31]
        fwd_upper = fc2_upper[0] + fc0_upper[30] - fc0_lower[31]
        _require_bounds(
            f"stack[{stack}].fwdOut",
            np.asarray([fwd_lower], dtype=np.int64),
            np.asarray([fwd_upper], dtype=np.int64),
            -2_147_483_648,
            2_147_483_647,
            "signed i32",
        )


def _write_u32(output, value: int) -> None:
    output.write(struct.pack("<I", value))


def _write_tensor(
    output,
    source: CheckpointSource,
    name: str,
    offsets: dict[str, list[dict[str, int]]],
    checkpoint_hash,
    integer_hash,
    stack: int | None = None,
) -> None:
    start = output.tell()
    elements = 0
    section_checkpoint_hash = hashlib.sha256()
    section_integer_hash = hashlib.sha256()
    for chunk in source.iter_chunks(name, stack=stack):
        if chunk.dtype != np.dtype("float32") or not chunk.flags.c_contiguous:
            raise AliceNativeExportError(f"{name} yielded a non-C-order float32 chunk.")
        quantized = quantize_chunk(name, chunk)
        float_payload = chunk.astype("<f4", copy=False).tobytes(order="C")
        payload = quantized.tobytes(order="C")
        checkpoint_hash.update(float_payload)
        integer_hash.update(payload)
        section_checkpoint_hash.update(float_payload)
        section_integer_hash.update(payload)
        if payload and not bool(np.any(quantized)):
            output.seek(len(payload), os.SEEK_CUR)
        else:
            output.write(payload)
        elements += quantized.size
    expected_shape = TENSOR_SHAPES[name][1:] if stack is not None else TENSOR_SHAPES[name]
    if elements != math.prod(expected_shape):
        raise AliceNativeExportError(
            f"{name} write count mismatch: expected {math.prod(expected_shape)}, got {elements}."
        )
    end = output.tell()
    section = {
        "offset": start,
        "bytes": end - start,
        "elementCount": elements,
        "checkpointFloatBytesSha256": section_checkpoint_hash.hexdigest().upper(),
        "quantizedIntegerBytesSha256": section_integer_hash.hexdigest().upper(),
    }
    if stack is not None:
        section["stack"] = stack
    offsets.setdefault(name, []).append(section)


def _structural_self_read(path: Path, manifest: bytes) -> None:
    if path.stat().st_size != NATIVE_WIRE_BYTES:
        raise AliceNativeExportError(
            f"Exported wire file size mismatch: expected {NATIVE_WIRE_BYTES}, "
            f"got {path.stat().st_size}."
        )
    with path.open("rb") as source:
        header = source.read(12)
        if len(header) != 12:
            raise AliceNativeExportError("Exported wire header is truncated.")
        version, architecture, manifest_length = struct.unpack("<III", header)
        if (version, architecture, manifest_length) != (
            WIRE_VERSION,
            ARCHITECTURE_HASH,
            len(manifest),
        ):
            raise AliceNativeExportError("Exported wire header failed its structural self-read.")
        if source.read(manifest_length) != manifest:
            raise AliceNativeExportError("Exported manifest failed its structural self-read.")
        if source.read(4) != struct.pack("<I", FEATURE_TRANSFORMER_HASH):
            raise AliceNativeExportError("Exported feature-transformer hash changed.")
        feature_bytes = sum(
            math.prod(TENSOR_SHAPES[name]) * SPEC_BY_NAME[name].numpy_dtype.itemsize
            for name in FEATURE_TENSORS
        )
        source.seek(feature_bytes, os.SEEK_CUR)
        for stack in range(8):
            if source.read(4) != struct.pack("<I", DENSE_HASH):
                raise AliceNativeExportError(f"Exported dense hash changed at stack {stack}.")
            dense_bytes = sum(
                math.prod(TENSOR_SHAPES[name][1:]) * SPEC_BY_NAME[name].numpy_dtype.itemsize
                for name in DENSE_TENSORS
            )
            source.seek(dense_bytes, os.SEEK_CUR)
        if source.tell() != NATIVE_WIRE_BYTES or source.read(1):
            raise AliceNativeExportError("Exported wire length or EOF is invalid.")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def _validated_sha256(value: str, label: str) -> str:
    canonical = value.upper()
    if re.fullmatch(r"[0-9A-F]{64}", canonical) is None:
        raise AliceNativeExportError(f"{label} must be exactly 64 hexadecimal characters.")
    return canonical


def _validated_revision(value: str) -> str:
    canonical = value.lower()
    if re.fullmatch(r"[0-9a-f]{40}", canonical) is None:
        raise AliceNativeExportError(
            "The exporter revision must be one complete 40-character Git commit."
        )
    return canonical


def _unlink_if_same_file(published: Path, staged: Path) -> None:
    try:
        if published.exists() and os.path.samefile(published, staged):
            published.unlink()
    except FileNotFoundError:
        pass


def _publish_staged_pair(
    staged_network: Path,
    network_path: Path,
    staged_receipt: Path | None,
    receipt_path: Path | None,
) -> None:
    """Create new public names and remove a partial network on pair failure."""

    os.link(staged_network, network_path)
    try:
        if receipt_path is not None:
            if staged_receipt is None:
                raise AliceNativeExportError("A receipt destination requires a staged receipt.")
            os.link(staged_receipt, receipt_path)
    except Exception:
        _unlink_if_same_file(network_path, staged_network)
        raise


def _hashes_match(observed, expected) -> bool:
    return observed.digest() == expected.digest()


def export_source(
    source: CheckpointSource,
    output_path: Path,
    *,
    checkpoint_sha256: str,
    exporter_revision: str,
    receipt_path: Path | None = None,
    checkpoint_path: Path | None = None,
) -> dict[str, object]:
    """Export one authenticated source and publish only a fully checked wire."""

    checkpoint_sha256 = _validated_sha256(checkpoint_sha256, "Checkpoint SHA-256")
    exporter_revision = _validated_revision(exporter_revision)
    if output_path.exists():
        raise AliceNativeExportError(f"Refusing to replace an existing network: {output_path}")
    if receipt_path is not None and receipt_path.exists():
        raise AliceNativeExportError(f"Refusing to replace an existing receipt: {receipt_path}")
    if receipt_path is not None and receipt_path.resolve() == output_path.resolve():
        raise AliceNativeExportError("The network and receipt paths must be different.")
    if checkpoint_path is not None and _file_sha256(checkpoint_path) != checkpoint_sha256:
        raise AliceNativeExportError("Checkpoint SHA-256 changed before export validation.")
    validate_source(source)
    statistics, _ = _preflight(source)
    manifest = _manifest_bytes()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary = tempfile.NamedTemporaryFile(
        mode="w+b", prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    receipt_temporary_path: Path | None = None
    offsets: dict[str, list[dict[str, int]]] = {}
    try:
        with temporary as output:
            _write_u32(output, WIRE_VERSION)
            _write_u32(output, ARCHITECTURE_HASH)
            _write_u32(output, len(manifest))
            output.write(manifest)
            _write_u32(output, FEATURE_TRANSFORMER_HASH)
            write_checkpoint_hashes = {name: hashlib.sha256() for name in TENSOR_SHAPES}
            write_integer_hashes = {name: hashlib.sha256() for name in TENSOR_SHAPES}
            for name in FEATURE_TENSORS:
                _write_tensor(
                    output,
                    source,
                    name,
                    offsets,
                    write_checkpoint_hashes[name],
                    write_integer_hashes[name],
                )
                if not _hashes_match(
                    write_checkpoint_hashes[name], statistics[name].checkpoint_hash
                ):
                    raise AliceNativeExportError(
                        f"{name} checkpoint bytes changed between preflight and wire writing."
                    )
                if not _hashes_match(
                    write_integer_hashes[name], statistics[name].integer_hash
                ):
                    raise AliceNativeExportError(
                        f"{name} integer bytes changed between preflight and wire writing."
                    )
            for stack in range(8):
                _write_u32(output, DENSE_HASH)
                for name in DENSE_TENSORS:
                    _write_tensor(
                        output,
                        source,
                        name,
                        offsets,
                        write_checkpoint_hashes[name],
                        write_integer_hashes[name],
                        stack=stack,
                    )
            if output.tell() != NATIVE_WIRE_BYTES:
                raise AliceNativeExportError(
                    f"Exported wire size mismatch: expected {NATIVE_WIRE_BYTES}, got {output.tell()}."
                )
            output.truncate()
            output.flush()
            os.fsync(output.fileno())

        for name, stats in statistics.items():
            if not _hashes_match(write_checkpoint_hashes[name], stats.checkpoint_hash):
                raise AliceNativeExportError(
                    f"{name} checkpoint bytes changed between preflight and wire writing."
                )
            if not _hashes_match(write_integer_hashes[name], stats.integer_hash):
                raise AliceNativeExportError(
                    f"{name} integer bytes changed between preflight and wire writing."
                )

        _structural_self_read(temporary_path, manifest)
        network_sha256 = _file_sha256(temporary_path)

        tensor_receipts = []
        for name in TENSOR_SHAPES:
            stats = statistics[name]
            tensor_receipts.append(
                {
                    "name": name,
                    "shape": list(stats.shape),
                    "dtype": stats.dtype,
                    "scale": stats.scale,
                    "elementCount": stats.element_count,
                    "wireSections": offsets[name],
                    "wireBytes": sum(section["bytes"] for section in offsets[name]),
                    "checkpointFloatBytesSha256": stats.checkpoint_hash.hexdigest().upper(),
                    "quantizedIntegerBytesSha256": stats.integer_hash.hexdigest().upper(),
                    "minimumInteger": stats.minimum_integer,
                    "maximumInteger": stats.maximum_integer,
                    "negativeBoundaryCount": stats.negative_boundary_count,
                    "positiveBoundaryCount": stats.positive_boundary_count,
                    "nonFiniteCount": 0,
                    "outOfRangeCount": 0,
                    "saturationCount": 0,
                }
            )

        metadata_bytes = _canonical_json_bytes(dict(source.metadata()))
        receipt: dict[str, object] = {
            "receiptFormat": "alice-native-export-receipt-v1",
            "checkpointFormat": "alice-native-checkpoint-v1",
            "checkpointSha256": checkpoint_sha256,
            "checkpointMetadataSha256": hashlib.sha256(metadata_bytes).hexdigest().upper(),
            "engineCommit": EXPECTED_METADATA["engineCommit"],
            "exporterCommit": exporter_revision,
            "quantizationContractSha256": QUANTIZATION_CONTRACT_SHA256,
            "checkpointSchemaSha256": CHECKPOINT_SCHEMA_SHA256,
            "manifestSha256": MANIFEST_SHA256,
            "wireVersion": "A11CE001",
            "architectureHash": "EC7CCD50",
            "featureTransformerHash": "8F4FBC46",
            "denseHash": "63337116",
            "networkBytes": NATIVE_WIRE_BYTES,
            "networkSha256": network_sha256,
            "tensors": tensor_receipts,
        }

        if receipt_path is not None:
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{receipt_path.name}.",
                suffix=".tmp",
                dir=receipt_path.parent,
                delete=False,
            ) as receipt_file:
                receipt_file.write(_canonical_json_bytes(receipt))
                receipt_file.flush()
                os.fsync(receipt_file.fileno())
                receipt_temporary_path = Path(receipt_file.name)

        if checkpoint_path is not None and _file_sha256(checkpoint_path) != checkpoint_sha256:
            raise AliceNativeExportError("Checkpoint bytes changed during export.")

        # Hard links provide create-if-absent publication. The staged names stay
        # alive until both destinations exist, so a partial pair can be rolled
        # back only when it still names the exact staged inode.
        _publish_staged_pair(
            temporary_path,
            output_path,
            receipt_temporary_path,
            receipt_path,
        )

        temporary_path.unlink()
        if receipt_temporary_path is not None:
            receipt_temporary_path.unlink()
        return receipt
    except Exception:
        temporary_path.unlink(missing_ok=True)
        if receipt_temporary_path is not None:
            receipt_temporary_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Export an AliceNative-v1 integer network.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--exporter-revision", required=True)
    arguments = parser.parse_args()

    checkpoint_before = _file_sha256(arguments.checkpoint)
    with SafeTensorSource(arguments.checkpoint) as source:
        receipt = export_source(
            source,
            arguments.output,
            checkpoint_sha256=checkpoint_before,
            exporter_revision=arguments.exporter_revision,
            receipt_path=arguments.receipt,
            checkpoint_path=arguments.checkpoint,
        )
    print(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
