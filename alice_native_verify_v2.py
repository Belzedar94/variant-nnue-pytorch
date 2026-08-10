"""Independent verifier and scalar integer reference for AliceNative-v2-M512.

This module deliberately does not import the exporter or reuse its quantizer.
Wire values are derived independently from binary32 bit patterns and compared
element by element with the authenticated training checkpoint.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Iterator, Mapping
import zlib

import numpy as np
import torch


WIRE_MAGIC = b"ALNNV2\0\0"
WIRE_VERSION = 0xA11CE201
WIRE_HEADER = struct.Struct("<8sIIQII")
FEATURE_HASH = 0x5280C01E
DENSE_HASH = 0x633376CA
PAYLOAD_BYTES = 47_721_284
SERIALIZED_BYTES = 47_722_778
MANIFEST_BYTES = 1_462
MANIFEST_SHA256 = "6A31720B2DF45AE9B96577E9DBCE767673DEBCADC1A357DAEE2053B864DCA3D4"
ARCHITECTURE_SHA256 = "59C11FD6144D08756614962A6F4E3DEF072C6184500946D5639F1F5FFCEAC2AA"
QUANTIZATION_SHA256 = "561B9040F0FC33A36DC05EDC700C9F40130D0B467EF78E957BAA743BB2EEC14F"
CHECKPOINT_ADAPTER_SHA256 = "5B925781C27B6DF05824BCC79D8CBD46685A130C1608ED3A645EC62A55A808B2"
SOURCE_SCHEMA = "ALICE_V2_TIED_LEGACY_CHECKPOINT_V1"
TOP_LEVEL_KEYS = {
    "configuration",
    "environment",
    "expanded_state",
    "model_state",
    "optimizer_state",
    "progress",
    "rng_state",
    "schema",
    "source",
    "state_sha256",
}

CONTRACT_DIRECTORY = Path(__file__).resolve().parent / "contracts" / "alice"
MANIFEST_PATH = CONTRACT_DIRECTORY / "native-nnue-v2-m512-manifest.json"

EXPANDED_SHAPES = {
    "input.bias": (520,),
    "input.weight": (45_056, 520),
    "layer_stacks.l1.bias": (128,),
    "layer_stacks.l1.weight": (128, 1_024),
    "layer_stacks.l1_fact.weight": (16, 1_024),
    "layer_stacks.l2.bias": (256,),
    "layer_stacks.l2.weight": (256, 16),
    "layer_stacks.output.bias": (8,),
    "layer_stacks.output.weight": (8, 32),
}

MODEL_SHAPES = dict(EXPANDED_SHAPES)
MODEL_SHAPES["input.weight"] = (22_528, 520)

WIRE_SHAPES = {
    "ft.bias": (512,),
    "pieceSquare.weight": (45_056, 512),
    "pieceSquare.psqt": (45_056, 8),
    "stack.fc0.bias": (8, 16),
    "stack.fc0.weight": (8, 16, 1_024),
    "stack.fc1.bias": (8, 32),
    "stack.fc1.weight": (8, 32, 32),
    "stack.fc2.bias": (8, 1),
    "stack.fc2.weight": (8, 1, 32),
}

FEATURE_TENSORS = ("ft.bias", "pieceSquare.weight", "pieceSquare.psqt")
DENSE_TENSORS = (
    "stack.fc0.bias",
    "stack.fc0.weight",
    "stack.fc1.bias",
    "stack.fc1.weight",
    "stack.fc2.bias",
    "stack.fc2.weight",
)


class AliceNativeV2VerificationError(ValueError):
    """Raised when checkpoint, receipt, and network are not the same artifact."""


@dataclass(frozen=True)
class IndependentSpec:
    numerator: int
    denominator: int
    dtype: str
    minimum: int
    maximum: int


SPECS = {
    "ft.bias": IndependentSpec(127, 1, "<i2", -32_767, 32_767),
    "pieceSquare.weight": IndependentSpec(127, 1, "<i2", -32_767, 32_767),
    "pieceSquare.psqt": IndependentSpec(9_600, 1, "<i4", -2_147_483_647, 2_147_483_647),
    "stack.fc0.bias": IndependentSpec(8_128, 1, "<i4", -2_147_483_647, 2_147_483_647),
    "stack.fc0.weight": IndependentSpec(64, 1, "i1", -127, 127),
    "stack.fc1.bias": IndependentSpec(8_128, 1, "<i4", -2_147_483_647, 2_147_483_647),
    "stack.fc1.weight": IndependentSpec(64, 1, "i1", -127, 127),
    "stack.fc2.bias": IndependentSpec(9_600, 1, "<i4", -2_147_483_647, 2_147_483_647),
    "stack.fc2.weight": IndependentSpec(9_600, 127, "i1", -127, 127),
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def _read_exact(stream, size: int, label: str) -> bytes:
    payload = stream.read(size)
    if len(payload) != size:
        raise AliceNativeV2VerificationError(f"Truncated {label}.")
    return payload


def float32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def quantize_bits_independently(name: str, bits: int) -> int:
    if name not in SPECS or not 0 <= bits <= 0xFFFFFFFF:
        raise AliceNativeV2VerificationError("Invalid tensor name or binary32 bit pattern.")
    spec = SPECS[name]
    sign = -1 if bits >> 31 else 1
    exponent_bits = (bits >> 23) & 0xFF
    fraction = bits & 0x7FFFFF
    if exponent_bits == 0xFF:
        raise AliceNativeV2VerificationError(f"{name} contains NaN or infinity.")
    if exponent_bits == 0:
        significand, exponent = fraction, -149
    else:
        significand, exponent = (1 << 23) | fraction, exponent_bits - 150
    if significand == 0:
        return 0
    numerator = significand * spec.numerator
    denominator = spec.denominator
    if exponent >= 0:
        numerator <<= exponent
    else:
        denominator <<= -exponent
    signed_numerator = sign * numerator
    if signed_numerator < spec.minimum * denominator or signed_numerator > spec.maximum * denominator:
        raise AliceNativeV2VerificationError(f"{name} is outside its unsaturated domain.")
    quotient, remainder = divmod(numerator, denominator)
    doubled = remainder * 2
    if doubled > denominator or (doubled == denominator and quotient & 1):
        quotient += 1
    result = sign * quotient
    if not spec.minimum <= result <= spec.maximum:
        raise AliceNativeV2VerificationError(f"{name} rounded outside its range.")
    return result


def quantize_chunk_independently(name: str, values: np.ndarray) -> np.ndarray:
    if name not in SPECS:
        raise AliceNativeV2VerificationError(f"Unknown tensor: {name}.")
    if values.dtype != np.dtype("float32") or not values.flags.c_contiguous:
        raise AliceNativeV2VerificationError(f"{name} must be contiguous binary32.")
    spec = SPECS[name]
    bits = values.view(np.uint32).reshape(-1)
    exponent_bits = ((bits >> 23) & 0xFF).astype(np.int16)
    if bool(np.any(exponent_bits == 0xFF)):
        raise AliceNativeV2VerificationError(f"{name} contains NaN or infinity.")
    if spec.denominator != 1:
        result = np.fromiter(
            (quantize_bits_independently(name, int(bit_pattern)) for bit_pattern in bits),
            dtype=np.int64,
            count=bits.size,
        )
        return result.reshape(values.shape)

    fraction = (bits & 0x7FFFFF).astype(np.uint64)
    normal = exponent_bits != 0
    significand = fraction.copy()
    significand[normal] |= np.uint64(1 << 23)
    exponents = np.where(normal, exponent_bits - 150, -149).astype(np.int16)
    numerators = significand * np.uint64(spec.numerator)
    magnitudes = np.zeros(bits.size, dtype=np.uint64)
    nonzero = significand != 0
    for exponent in np.unique(exponents[nonzero]):
        exponent_value = int(exponent)
        positions = np.flatnonzero(nonzero & (exponents == exponent))
        current = numerators[positions]
        if exponent_value >= 0:
            limit = spec.maximum >> exponent_value
            if bool(np.any(current > np.uint64(limit))):
                raise AliceNativeV2VerificationError(f"{name} exceeds its domain.")
            magnitudes[positions] = current << exponent_value
            continue
        shift = -exponent_value
        if shift < 64:
            exact_limit = spec.maximum << shift
            if exact_limit < 1 << 64 and bool(np.any(current > np.uint64(exact_limit))):
                raise AliceNativeV2VerificationError(f"{name} exceeds its domain.")
            quotient = current >> shift
            remainder = current - (quotient << shift)
            denominator = np.uint64(1 << shift)
            doubled = remainder << 1
            up = (doubled > denominator) | (
                (doubled == denominator) & ((quotient & np.uint64(1)) != 0)
            )
            magnitudes[positions] = quotient + up.astype(np.uint64)
    signed = magnitudes.astype(np.int64)
    signed[(bits >> 31) != 0] *= -1
    if bool(np.any((signed < spec.minimum) | (signed > spec.maximum))):
        raise AliceNativeV2VerificationError(f"{name} rounded outside its range.")
    return signed.reshape(values.shape)


def _validate_state(value: object, shapes: Mapping[str, tuple[int, ...]], label: str) -> dict[str, torch.Tensor]:
    if not isinstance(value, Mapping) or set(value) != set(shapes):
        raise AliceNativeV2VerificationError(f"{label} tensor inventory mismatch.")
    result: dict[str, torch.Tensor] = {}
    for name, shape in shapes.items():
        tensor = value[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tuple(tensor.shape) != shape
            or tensor.dtype != torch.float32
            or tensor.device.type != "cpu"
            or not tensor.is_contiguous()
            or not bool(torch.isfinite(tensor).all())
        ):
            raise AliceNativeV2VerificationError(f"{label}.{name} violates shape/dtype/finite contract.")
        result[name] = tensor.detach()
    return result


def _load_checkpoint(path: Path, expected_sha256: str) -> tuple[Mapping[str, object], dict[str, torch.Tensor]]:
    if _file_sha256(path) != expected_sha256.upper():
        raise AliceNativeV2VerificationError("Checkpoint SHA-256 mismatch.")
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if (
        not isinstance(payload, Mapping)
        or set(payload) != TOP_LEVEL_KEYS
        or payload.get("schema") != SOURCE_SCHEMA
    ):
        raise AliceNativeV2VerificationError("Checkpoint schema mismatch.")
    configuration = payload.get("configuration")
    if not isinstance(configuration, Mapping) or (
        configuration.get("architecture"),
        configuration.get("precision"),
        configuration.get("feature"),
    ) != ("AliceNative-v2-M512", "float32", "AliceHalfKAv2_hm_Rel-v1"):
        raise AliceNativeV2VerificationError("Checkpoint configuration mismatch.")
    expanded = _validate_state(payload.get("expanded_state"), EXPANDED_SHAPES, "expanded_state")
    model = _validate_state(payload.get("model_state"), MODEL_SHAPES, "model_state")
    relations = expanded["input.weight"].reshape(32, 2, 704, 520)
    if not torch.equal(relations[:, 0], relations[:, 1]):
        raise AliceNativeV2VerificationError("Expanded SAME/OTHER rows are not tied.")
    if not torch.equal(relations[:, 0].reshape(22_528, 520), model["input.weight"]):
        raise AliceNativeV2VerificationError("Expanded and tied input states differ.")
    for name in expanded:
        if name != "input.weight" and not torch.equal(expanded[name], model[name]):
            raise AliceNativeV2VerificationError(f"Expanded and model states differ for {name}.")
    state_digest = hashlib.sha256()
    for name in sorted(model):
        tensor = model[name]
        state_digest.update(name.encode("utf-8") + b"\0")
        state_digest.update(str(tensor.dtype).encode("ascii") + b"\0")
        state_digest.update(
            json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii")
        )
        state_digest.update(b"\0")
        state_digest.update(tensor.numpy().astype("<f4", copy=False).tobytes(order="C"))
    if payload.get("state_sha256") != state_digest.hexdigest().upper():
        raise AliceNativeV2VerificationError("Checkpoint state SHA-256 mismatch.")
    return payload, expanded


def _adapt_independently(expanded: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    padded = torch.zeros((8, 32, 32), dtype=torch.float32)
    padded[:, :, :16] = expanded["layer_stacks.l2.weight"].reshape(8, 32, 16)
    return {
        "ft.bias": expanded["input.bias"][:512].clone(),
        "pieceSquare.weight": expanded["input.weight"][:, :512].clone(),
        "pieceSquare.psqt": expanded["input.weight"][:, 512:].clone(),
        "stack.fc0.bias": expanded["layer_stacks.l1.bias"].reshape(8, 16).clone(),
        "stack.fc0.weight": (
            expanded["layer_stacks.l1.weight"].reshape(8, 16, 1_024)
            + expanded["layer_stacks.l1_fact.weight"].reshape(1, 16, 1_024)
        ),
        "stack.fc1.bias": expanded["layer_stacks.l2.bias"].reshape(8, 32).clone(),
        "stack.fc1.weight": padded,
        "stack.fc2.bias": expanded["layer_stacks.output.bias"].reshape(8, 1).clone(),
        "stack.fc2.weight": expanded["layer_stacks.output.weight"].reshape(8, 1, 32).clone(),
    }


def _iter_chunks(tensor: torch.Tensor, stack: int | None = None) -> Iterator[np.ndarray]:
    if stack is not None:
        yield np.ascontiguousarray(tensor[stack].numpy(), dtype=np.float32)
        return
    trailing = math.prod(tensor.shape[1:]) if tensor.ndim > 1 else 1
    rows = max(1, (1 << 20) // trailing)
    for start in range(0, tensor.shape[0], rows):
        yield np.ascontiguousarray(tensor[start : start + rows].numpy(), dtype=np.float32)


@dataclass
class ObservedTensor:
    name: str
    float_hash: object = field(default_factory=hashlib.sha256, repr=False)
    integer_hash: object = field(default_factory=hashlib.sha256, repr=False)
    elements: int = 0
    minimum: int | None = None
    maximum: int | None = None
    sections: list[dict[str, object]] = field(default_factory=list)


def _compare_tensor(stream, tensor: torch.Tensor, name: str, observed: ObservedTensor, stack: int | None = None) -> None:
    start = stream.tell()
    section_float = hashlib.sha256()
    section_integer = hashlib.sha256()
    section_elements = 0
    dtype = np.dtype(SPECS[name].dtype)
    for values in _iter_chunks(tensor, stack=stack):
        expected64 = quantize_chunk_independently(name, values)
        expected = expected64.astype(dtype, casting="unsafe", copy=False)
        wire = np.frombuffer(_read_exact(stream, expected.nbytes, name), dtype=dtype).reshape(expected.shape)
        if not np.array_equal(wire, expected):
            flat = int(np.flatnonzero((wire != expected).reshape(-1))[0])
            raise AliceNativeV2VerificationError(f"{name} wire mismatch at section flat index {flat}.")
        float_bytes = values.astype("<f4", copy=False).tobytes(order="C")
        integer_bytes = wire.tobytes(order="C")
        observed.float_hash.update(float_bytes)
        observed.integer_hash.update(integer_bytes)
        section_float.update(float_bytes)
        section_integer.update(integer_bytes)
        observed.elements += wire.size
        section_elements += wire.size
        if wire.size:
            low, high = int(wire.min()), int(wire.max())
            observed.minimum = low if observed.minimum is None else min(observed.minimum, low)
            observed.maximum = high if observed.maximum is None else max(observed.maximum, high)
    section: dict[str, object] = {
        "offset": start,
        "bytes": stream.tell() - start,
        "elementCount": section_elements,
        "checkpointFloatBytesSha256": section_float.hexdigest().upper(),
        "quantizedIntegerBytesSha256": section_integer.hexdigest().upper(),
    }
    if stack is not None:
        section["stack"] = stack
    observed.sections.append(section)


def _validate_manifest(encoded: bytes) -> dict[str, object]:
    contract = MANIFEST_PATH.read_bytes()
    if not contract.endswith(b"\n") or contract[:-1] != encoded:
        raise AliceNativeV2VerificationError("Embedded manifest differs from canonical contract.")
    if len(encoded) != MANIFEST_BYTES or hashlib.sha256(encoded).hexdigest().upper() != MANIFEST_SHA256:
        raise AliceNativeV2VerificationError("Embedded manifest identity mismatch.")
    manifest = json.loads(encoded)
    if (
        manifest.get("architectureSha256") != ARCHITECTURE_SHA256
        or manifest.get("quantizationContractSha256") != QUANTIZATION_SHA256
        or manifest.get("checkpointAdapter", {}).get("sha256") != CHECKPOINT_ADAPTER_SHA256
    ):
        raise AliceNativeV2VerificationError("Manifest contract hashes differ.")
    return manifest


def verify_network(
    checkpoint_path: Path,
    network_path: Path,
    receipt_path: Path,
    *,
    checkpoint_sha256: str,
) -> dict[str, object]:
    checkpoint, expanded = _load_checkpoint(checkpoint_path, checkpoint_sha256)
    tensors = _adapt_independently(expanded)
    receipt = json.loads(receipt_path.read_text(encoding="ascii"))
    if receipt.get("checkpointSha256") != checkpoint_sha256.upper():
        raise AliceNativeV2VerificationError("Receipt checkpoint identity mismatch.")
    observed = {name: ObservedTensor(name) for name in WIRE_SHAPES}
    with network_path.open("rb") as stream:
        header = _read_exact(stream, WIRE_HEADER.size, "header")
        if zlib.crc32(header[:-4]) & 0xFFFFFFFF != struct.unpack_from("<I", header, 28)[0]:
            raise AliceNativeV2VerificationError("Header CRC32 mismatch.")
        magic, version, manifest_size, payload_size, manifest_crc, _header_crc = WIRE_HEADER.unpack(header)
        if (magic, version, manifest_size, payload_size) != (
            WIRE_MAGIC,
            WIRE_VERSION,
            MANIFEST_BYTES,
            PAYLOAD_BYTES,
        ):
            raise AliceNativeV2VerificationError("Wire header identity mismatch.")
        encoded_manifest = _read_exact(stream, manifest_size, "manifest")
        if zlib.crc32(encoded_manifest) & 0xFFFFFFFF != manifest_crc:
            raise AliceNativeV2VerificationError("Manifest CRC32 mismatch.")
        manifest = _validate_manifest(encoded_manifest)
        if struct.unpack("<I", _read_exact(stream, 4, "feature hash"))[0] != FEATURE_HASH:
            raise AliceNativeV2VerificationError("Feature-transformer hash mismatch.")
        for name in FEATURE_TENSORS:
            _compare_tensor(stream, tensors[name], name, observed[name])
        for stack in range(8):
            if struct.unpack("<I", _read_exact(stream, 4, f"dense hash {stack}"))[0] != DENSE_HASH:
                raise AliceNativeV2VerificationError(f"Dense hash mismatch at stack {stack}.")
            for name in DENSE_TENSORS:
                _compare_tensor(stream, tensors[name], name, observed[name], stack=stack)
        if stream.read(1):
            raise AliceNativeV2VerificationError("Trailing wire bytes are forbidden.")

    if network_path.stat().st_size != SERIALIZED_BYTES:
        raise AliceNativeV2VerificationError("Serialized network size mismatch.")
    network_sha256 = _file_sha256(network_path)
    payload_digest = hashlib.sha256()
    with network_path.open("rb") as stream:
        stream.seek(WIRE_HEADER.size + MANIFEST_BYTES)
        while block := stream.read(8 * 1024 * 1024):
            payload_digest.update(block)
    payload_sha256 = payload_digest.hexdigest().upper()
    required_receipt = {
        "networkBytes": SERIALIZED_BYTES,
        "networkSha256": network_sha256,
        "payloadBytes": PAYLOAD_BYTES,
        "payloadSha256": payload_sha256,
        "manifestBytes": MANIFEST_BYTES,
        "manifestSha256": MANIFEST_SHA256,
        "architectureSha256": ARCHITECTURE_SHA256,
        "quantizationContractSha256": QUANTIZATION_SHA256,
        "checkpointAdapterSha256": CHECKPOINT_ADAPTER_SHA256,
        "payloadAuthenticatedByContainer": False,
        "requiredExternalEngineOption": "Alice Native SHA256",
    }
    for name, expected in required_receipt.items():
        if receipt.get(name) != expected:
            raise AliceNativeV2VerificationError(
                f"Receipt {name} mismatch: expected {expected!r}, got {receipt.get(name)!r}."
            )
    receipt_tensors = {entry["name"]: entry for entry in receipt.get("tensors", [])}
    if set(receipt_tensors) != set(WIRE_SHAPES):
        raise AliceNativeV2VerificationError("Receipt tensor inventory mismatch.")
    for name, value in observed.items():
        expected_elements = math.prod(WIRE_SHAPES[name])
        entry = receipt_tensors[name]
        if (
            value.elements != expected_elements
            or entry.get("elementCount") != expected_elements
            or entry.get("checkpointFloatBytesSha256") != value.float_hash.hexdigest().upper()
            or entry.get("quantizedIntegerBytesSha256") != value.integer_hash.hexdigest().upper()
            or entry.get("wireSections") != value.sections
            or entry.get("minimumInteger") != value.minimum
            or entry.get("maximumInteger") != value.maximum
            or entry.get("saturationCount") != 0
        ):
            raise AliceNativeV2VerificationError(f"Receipt tensor evidence mismatch for {name}.")
    source_receipts = {entry["name"]: entry for entry in receipt.get("sourceTensors", [])}
    if set(source_receipts) != set(EXPANDED_SHAPES):
        raise AliceNativeV2VerificationError("Receipt source tensor inventory mismatch.")
    for name, tensor in expanded.items():
        float_bytes = tensor.numpy().astype("<f4", copy=False).tobytes(order="C")
        entry = source_receipts[name]
        if (
            entry.get("shape") != list(tensor.shape)
            or entry.get("elementCount") != tensor.numel()
            or entry.get("floatBytesSha256")
            != hashlib.sha256(float_bytes).hexdigest().upper()
        ):
            raise AliceNativeV2VerificationError(
                f"Receipt source tensor evidence mismatch for {name}."
            )
    canceled = expanded["input.bias"][512:].numpy().astype("<f4", copy=False).tobytes()
    if receipt.get("canceledPsqtBias", {}).get("floatBytesSha256") != hashlib.sha256(canceled).hexdigest().upper():
        raise AliceNativeV2VerificationError("Canceled PSQT bias evidence mismatch.")
    return {
        "verified": True,
        "architecture": manifest["architecture"],
        "checkpointSha256": checkpoint_sha256.upper(),
        "checkpointStateSha256": checkpoint.get("state_sha256"),
        "networkBytes": SERIALIZED_BYTES,
        "networkSha256": network_sha256,
        "payloadBytes": PAYLOAD_BYTES,
        "payloadSha256": payload_sha256,
        "manifestBytes": MANIFEST_BYTES,
        "manifestSha256": MANIFEST_SHA256,
        "tensorCount": len(observed),
        "wireValueCount": sum(value.elements for value in observed.values()),
    }


@dataclass
class IntegerParameters:
    ft_bias: np.ndarray
    piece_weight: np.ndarray
    piece_psqt: np.ndarray
    fc0_bias: np.ndarray
    fc0_weight: np.ndarray
    fc1_bias: np.ndarray
    fc1_weight: np.ndarray
    fc2_bias: np.ndarray
    fc2_weight: np.ndarray


def read_integer_parameters(network_path: Path) -> IntegerParameters:
    with network_path.open("rb") as stream:
        header = _read_exact(stream, WIRE_HEADER.size, "header")
        if zlib.crc32(header[:-4]) & 0xFFFFFFFF != struct.unpack_from("<I", header, 28)[0]:
            raise AliceNativeV2VerificationError("Header CRC mismatch.")
        magic, version, manifest_size, payload_size, manifest_crc, _crc = WIRE_HEADER.unpack(header)
        if magic != WIRE_MAGIC or version != WIRE_VERSION or payload_size != PAYLOAD_BYTES:
            raise AliceNativeV2VerificationError("Wire identity mismatch.")
        manifest = _read_exact(stream, manifest_size, "manifest")
        if zlib.crc32(manifest) & 0xFFFFFFFF != manifest_crc:
            raise AliceNativeV2VerificationError("Manifest CRC mismatch.")
        _validate_manifest(manifest)
        if struct.unpack("<I", _read_exact(stream, 4, "feature hash"))[0] != FEATURE_HASH:
            raise AliceNativeV2VerificationError("Feature hash mismatch.")
        def array(dtype: str, shape: tuple[int, ...], label: str) -> np.ndarray:
            count = math.prod(shape)
            return np.frombuffer(_read_exact(stream, count * np.dtype(dtype).itemsize, label), dtype=dtype).reshape(shape).copy()
        ft_bias = array("<i2", (512,), "ft.bias")
        piece_weight = array("<i2", (45_056, 512), "pieceSquare.weight")
        piece_psqt = array("<i4", (45_056, 8), "pieceSquare.psqt")
        dense_arrays: dict[str, list[np.ndarray]] = {name: [] for name in DENSE_TENSORS}
        for stack in range(8):
            if struct.unpack("<I", _read_exact(stream, 4, "dense hash"))[0] != DENSE_HASH:
                raise AliceNativeV2VerificationError(f"Dense hash mismatch at stack {stack}.")
            for name in DENSE_TENSORS:
                dtype = SPECS[name].dtype
                shape = WIRE_SHAPES[name][1:]
                dense_arrays[name].append(array(dtype, shape, name))
        if stream.read(1):
            raise AliceNativeV2VerificationError("Trailing wire bytes.")
    return IntegerParameters(
        ft_bias,
        piece_weight,
        piece_psqt,
        np.stack(dense_arrays["stack.fc0.bias"]),
        np.stack(dense_arrays["stack.fc0.weight"]),
        np.stack(dense_arrays["stack.fc1.bias"]),
        np.stack(dense_arrays["stack.fc1.weight"]),
        np.stack(dense_arrays["stack.fc2.bias"]),
        np.stack(dense_arrays["stack.fc2.weight"]),
    )


def _trunc0(value: int, denominator: int) -> int:
    quotient = abs(value) // denominator
    return -quotient if value < 0 else quotient


def _checked_i32(values: np.ndarray, label: str) -> np.ndarray:
    values64 = values.astype(np.int64, copy=False)
    if int(values64.min()) < -2_147_483_648 or int(values64.max()) > 2_147_483_647:
        raise AliceNativeV2VerificationError(f"{label} exceeds signed i32.")
    return values64


def evaluate_integer_trace(parameters: IntegerParameters, trace: Mapping[str, object]) -> dict[str, object]:
    if trace.get("schema") != "alice-native-v2-index-trace-v1":
        raise AliceNativeV2VerificationError("Integer trace schema mismatch.")
    perspectives = trace.get("pieceFeatures")
    if not isinstance(perspectives, list) or len(perspectives) != 2:
        raise AliceNativeV2VerificationError("Trace requires two perspective feature lists.")
    side_to_move = int(trace.get("sideToMove", -1))
    piece_count = int(trace.get("pieceCount", -1))
    if side_to_move not in (0, 1) or not 2 <= piece_count <= 32:
        raise AliceNativeV2VerificationError("Trace side-to-move or piece count is invalid.")
    phase = (piece_count - 1) // 4
    if "phase" in trace and int(trace["phase"]) != phase:
        raise AliceNativeV2VerificationError("Trace phase differs from piece-count phase.")
    accumulators: list[np.ndarray] = []
    psqt: list[np.ndarray] = []
    for perspective, raw_indices in enumerate(perspectives):
        if not isinstance(raw_indices, list) or len(raw_indices) > 32:
            raise AliceNativeV2VerificationError("Perspective features must be a list of at most 32 indices.")
        indices = np.asarray(raw_indices, dtype=np.int64)
        if indices.size and (int(indices.min()) < 0 or int(indices.max()) >= 45_056):
            raise AliceNativeV2VerificationError("Feature index is outside 0..45055.")
        if len(set(int(value) for value in indices)) != indices.size:
            raise AliceNativeV2VerificationError("Duplicate feature indices are forbidden.")
        accumulator = parameters.ft_bias.astype(np.int64)
        material = np.zeros(8, dtype=np.int64)
        if indices.size:
            accumulator = accumulator + parameters.piece_weight[indices].astype(np.int64).sum(axis=0)
            material = material + parameters.piece_psqt[indices].astype(np.int64).sum(axis=0)
        if int(accumulator.min()) < -32_768 or int(accumulator.max()) > 32_767:
            raise AliceNativeV2VerificationError(f"Perspective {perspective} FT accumulator exceeds i16.")
        _checked_i32(material, f"perspective {perspective} PSQT")
        accumulators.append(accumulator)
        psqt.append(material)
    transformed = [np.clip(value, 0, 127).astype(np.int64) for value in accumulators]
    dense_input = np.concatenate((transformed[side_to_move], transformed[side_to_move ^ 1]))
    fc0_raw = _checked_i32(
        parameters.fc0_bias[phase].astype(np.int64)
        + parameters.fc0_weight[phase].astype(np.int64) @ dense_input,
        "fc0",
    )
    fc0 = np.clip(fc0_raw >> 6, 0, 127).astype(np.int64)
    fc1_input = np.concatenate((fc0, np.zeros(16, dtype=np.int64)))
    fc1_raw = _checked_i32(
        parameters.fc1_bias[phase].astype(np.int64)
        + parameters.fc1_weight[phase].astype(np.int64) @ fc1_input,
        "fc1",
    )
    fc1 = np.clip(fc1_raw >> 6, 0, 127).astype(np.int64)
    fc2_raw_array = _checked_i32(
        parameters.fc2_bias[phase].astype(np.int64)
        + parameters.fc2_weight[phase].astype(np.int64) @ fc1,
        "fc2",
    )
    fc2_raw = int(fc2_raw_array[0])
    psqt_difference = int(psqt[side_to_move][phase] - psqt[side_to_move ^ 1][phase])
    material_raw = _trunc0(psqt_difference, 2)
    mixed_raw = fc2_raw + material_raw
    if not -2_147_483_648 <= mixed_raw <= 2_147_483_647:
        raise AliceNativeV2VerificationError("Mixed raw output exceeds signed i32.")
    return {
        "schema": "alice-native-v2-integer-trace-v1",
        "sideToMove": side_to_move,
        "pieceCount": piece_count,
        "phase": phase,
        "featureAccumulator": [value.tolist() for value in accumulators],
        "psqtAccumulator": [value.tolist() for value in psqt],
        "transformedByPerspective": [value.tolist() for value in transformed],
        "denseInput": dense_input.tolist(),
        "fc0Raw": fc0_raw.tolist(),
        "fc0Linear": fc0.tolist(),
        "fc1Input": fc1_input.tolist(),
        "fc1Raw": fc1_raw.tolist(),
        "fc1Linear": fc1.tolist(),
        "fc2Raw": fc2_raw,
        "psqtDifference": psqt_difference,
        "materialRaw": material_raw,
        "mixedRaw": mixed_raw,
        "nativeNnueValue": _trunc0(mixed_raw, 16),
        "adjustedEntertainmentWeightingApplied": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--checkpoint", type=Path, required=True)
    verify.add_argument("--checkpoint-sha256", required=True)
    verify.add_argument("--network", type=Path, required=True)
    verify.add_argument("--receipt", type=Path, required=True)
    trace = subparsers.add_parser("trace")
    trace.add_argument("--network", type=Path, required=True)
    trace.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        result = verify_network(
            args.checkpoint,
            args.network,
            args.receipt,
            checkpoint_sha256=args.checkpoint_sha256,
        )
    else:
        parameters = read_integer_parameters(args.network)
        result = evaluate_integer_trace(parameters, json.loads(args.input.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
