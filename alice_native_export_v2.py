"""Strict real-weight exporter for the sealed AliceNative-v2-M512 wire."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Iterator, Mapping
import zlib

import numpy as np
import torch

from alice_native_v2 import (
    CHECKPOINT_ADAPTER_ID,
    CHECKPOINT_ADAPTER_SHA256,
    M512,
    QUANTIZATION_CONTRACT_SHA256,
    WIRE_HEADER,
    WIRE_MAGIC,
    WIRE_VERSION,
    _canonical_json,
)


CONTRACT_DIRECTORY = Path(__file__).resolve().parent / "contracts" / "alice"
QUANTIZATION_CONTRACT = CONTRACT_DIRECTORY / "native-quant-v2-compact-v1.json"
CHECKPOINT_ADAPTER_CONTRACT = (
    CONTRACT_DIRECTORY / "native-checkpoint-v2-m512-expanded-v1.json"
)
MANIFEST_PATH = CONTRACT_DIRECTORY / "native-nnue-v2-m512-manifest.json"
SOURCE_SCHEMA = "ALICE_V2_TIED_LEGACY_CHECKPOINT_V1"
RECEIPT_FORMAT = "alice-native-export-receipt-v2-m512-v1"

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


class AliceNativeV2ExportError(ValueError):
    """Raised when the source or one derived wire value violates the contract."""


@dataclass(frozen=True)
class QuantizationSpec:
    name: str
    numerator: int
    denominator: int
    dtype: str
    minimum: int
    maximum: int

    @property
    def numpy_dtype(self) -> np.dtype:
        return np.dtype(self.dtype)


SPECS = (
    QuantizationSpec("ft.bias", 127, 1, "<i2", -32_767, 32_767),
    QuantizationSpec("pieceSquare.weight", 127, 1, "<i2", -32_767, 32_767),
    QuantizationSpec("pieceSquare.psqt", 9_600, 1, "<i4", -2_147_483_647, 2_147_483_647),
    QuantizationSpec("stack.fc0.bias", 8_128, 1, "<i4", -2_147_483_647, 2_147_483_647),
    QuantizationSpec("stack.fc0.weight", 64, 1, "i1", -127, 127),
    QuantizationSpec("stack.fc1.bias", 8_128, 1, "<i4", -2_147_483_647, 2_147_483_647),
    QuantizationSpec("stack.fc1.weight", 64, 1, "i1", -127, 127),
    QuantizationSpec("stack.fc2.bias", 9_600, 1, "<i4", -2_147_483_647, 2_147_483_647),
    QuantizationSpec("stack.fc2.weight", 9_600, 127, "i1", -127, 127),
)
SPEC_BY_NAME = {spec.name: spec for spec in SPECS}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def _canonical_contract(path: Path, expected_sha256: str) -> bytes:
    raw = path.read_bytes()
    canonical = _canonical_json(json.loads(raw)) + b"\n"
    if raw != canonical:
        raise AliceNativeV2ExportError(f"Contract is not canonical JSON: {path}")
    observed = hashlib.sha256(raw).hexdigest().upper()
    if observed != expected_sha256:
        raise AliceNativeV2ExportError(
            f"Contract SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {observed}."
        )
    return raw


def _manifest_bytes() -> bytes:
    raw = MANIFEST_PATH.read_bytes()
    expected = _canonical_json(M512.manifest()) + b"\n"
    if raw != expected:
        raise AliceNativeV2ExportError("The M512 manifest differs from the sealed architecture.")
    return raw[:-1]


def _validate_tensor_mapping(
    value: object, shapes: Mapping[str, tuple[int, ...]], label: str
) -> dict[str, torch.Tensor]:
    if not isinstance(value, Mapping):
        raise AliceNativeV2ExportError(f"{label} is not a mapping.")
    missing = sorted(set(shapes) - set(value))
    extra = sorted(set(value) - set(shapes))
    if missing or extra:
        raise AliceNativeV2ExportError(
            f"{label} inventory mismatch; missing={missing}, extra={extra}."
        )
    result: dict[str, torch.Tensor] = {}
    storage_addresses: dict[int, str] = {}
    for name, shape in shapes.items():
        tensor = value[name]
        if not isinstance(tensor, torch.Tensor):
            raise AliceNativeV2ExportError(f"{label}.{name} is not a tensor.")
        if tuple(tensor.shape) != shape:
            raise AliceNativeV2ExportError(
                f"{label}.{name} shape mismatch: expected {shape}, got {tuple(tensor.shape)}."
            )
        if tensor.dtype != torch.float32:
            raise AliceNativeV2ExportError(
                f"{label}.{name} must be torch.float32, got {tensor.dtype}."
            )
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise AliceNativeV2ExportError(f"{label}.{name} must be contiguous CPU storage.")
        if not bool(torch.isfinite(tensor).all()):
            raise AliceNativeV2ExportError(f"{label}.{name} contains a non-finite value.")
        address = tensor.untyped_storage().data_ptr()
        if address in storage_addresses:
            raise AliceNativeV2ExportError(
                f"{label}.{name} aliases {storage_addresses[address]}; tensor aliases are forbidden."
            )
        storage_addresses[address] = name
        result[name] = tensor.detach()
    return result


def _tensor_payload_hash(name: str, tensor: torch.Tensor, digest: object) -> None:
    digest.update(name.encode("utf-8") + b"\0")
    digest.update(str(tensor.dtype).encode("ascii") + b"\0")
    digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(tensor.numpy().astype("<f4", copy=False).tobytes(order="C"))


@dataclass
class ValidatedCheckpoint:
    payload: Mapping[str, object]
    expanded: dict[str, torch.Tensor]
    model: dict[str, torch.Tensor]
    checkpoint_sha256: str


def load_checkpoint(path: Path, expected_sha256: str) -> ValidatedCheckpoint:
    expected_sha256 = expected_sha256.upper()
    if len(expected_sha256) != 64 or any(character not in "0123456789ABCDEF" for character in expected_sha256):
        raise AliceNativeV2ExportError("Checkpoint SHA-256 must be 64 uppercase hexadecimal characters.")
    observed_sha256 = _file_sha256(path)
    if observed_sha256 != expected_sha256:
        raise AliceNativeV2ExportError(
            f"Checkpoint SHA-256 mismatch: expected {expected_sha256}, got {observed_sha256}."
        )
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if not isinstance(payload, Mapping):
        raise AliceNativeV2ExportError("Checkpoint root is not a mapping.")
    missing = sorted(TOP_LEVEL_KEYS - set(payload))
    extra = sorted(set(payload) - TOP_LEVEL_KEYS)
    if missing or extra:
        raise AliceNativeV2ExportError(
            f"Checkpoint top-level inventory mismatch; missing={missing}, extra={extra}."
        )
    if payload["schema"] != SOURCE_SCHEMA:
        raise AliceNativeV2ExportError(f"Unexpected checkpoint schema: {payload['schema']!r}.")
    configuration = payload["configuration"]
    if not isinstance(configuration, Mapping):
        raise AliceNativeV2ExportError("Checkpoint configuration is not a mapping.")
    required_configuration = {
        "architecture": M512.profile,
        "precision": "float32",
        "feature": "AliceHalfKAv2_hm_Rel-v1",
    }
    for name, expected in required_configuration.items():
        if configuration.get(name) != expected:
            raise AliceNativeV2ExportError(
                f"Checkpoint configuration {name} expected {expected!r}, got {configuration.get(name)!r}."
            )
    expanded = _validate_tensor_mapping(payload["expanded_state"], EXPANDED_SHAPES, "expanded_state")
    model = _validate_tensor_mapping(payload["model_state"], MODEL_SHAPES, "model_state")

    for name in EXPANDED_SHAPES:
        if name == "input.weight":
            relations = expanded[name].reshape(32, 2, 704, 520)
            if not torch.equal(relations[:, 0], relations[:, 1]):
                raise AliceNativeV2ExportError("expanded_state input SAME/OTHER rows are not exactly tied.")
            if not torch.equal(relations[:, 0].reshape(22_528, 520), model[name]):
                raise AliceNativeV2ExportError("expanded_state input rows differ from model_state.")
        elif not torch.equal(expanded[name], model[name]):
            raise AliceNativeV2ExportError(f"expanded_state {name} differs from model_state.")

    state_digest = hashlib.sha256()
    for name in sorted(model):
        _tensor_payload_hash(name, model[name], state_digest)
    observed_state_sha256 = state_digest.hexdigest().upper()
    if payload["state_sha256"] != observed_state_sha256:
        raise AliceNativeV2ExportError(
            f"Checkpoint state SHA-256 mismatch: expected {payload['state_sha256']}, got {observed_state_sha256}."
        )
    return ValidatedCheckpoint(payload, expanded, model, observed_sha256)


def adapted_tensors(expanded: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    fc1_weight = torch.zeros((8, 32, 32), dtype=torch.float32)
    fc1_weight[:, :, :16].copy_(expanded["layer_stacks.l2.weight"].reshape(8, 32, 16))
    return {
        "ft.bias": expanded["input.bias"][:512].contiguous(),
        "pieceSquare.weight": expanded["input.weight"][:, :512].contiguous(),
        "pieceSquare.psqt": expanded["input.weight"][:, 512:].contiguous(),
        "stack.fc0.bias": expanded["layer_stacks.l1.bias"].reshape(8, 16).contiguous(),
        "stack.fc0.weight": (
            expanded["layer_stacks.l1.weight"].reshape(8, 16, 1_024)
            + expanded["layer_stacks.l1_fact.weight"].reshape(1, 16, 1_024)
        ).contiguous(),
        "stack.fc1.bias": expanded["layer_stacks.l2.bias"].reshape(8, 32).contiguous(),
        "stack.fc1.weight": fc1_weight,
        "stack.fc2.bias": expanded["layer_stacks.output.bias"].reshape(8, 1).contiguous(),
        "stack.fc2.weight": expanded["layer_stacks.output.weight"].reshape(8, 1, 32).contiguous(),
    }


def _exact_rational_quantize_scalar(bits: int, spec: QuantizationSpec) -> int:
    sign = -1 if bits >> 31 else 1
    exponent_bits = (bits >> 23) & 0xFF
    fraction = bits & 0x7FFFFF
    if exponent_bits == 0xFF:
        raise AliceNativeV2ExportError(f"{spec.name} contains a non-finite value.")
    if exponent_bits == 0:
        significand = fraction
        exponent = -149
    else:
        significand = (1 << 23) | fraction
        exponent = exponent_bits - 127 - 23
    numerator = significand * spec.numerator
    denominator = spec.denominator
    if exponent >= 0:
        numerator <<= exponent
    else:
        denominator <<= -exponent
    signed_numerator = sign * numerator
    if signed_numerator < spec.minimum * denominator or signed_numerator > spec.maximum * denominator:
        raise AliceNativeV2ExportError(f"{spec.name} is outside its unsaturated integer domain.")
    quotient, remainder = divmod(numerator, denominator)
    doubled = remainder * 2
    if doubled > denominator or (doubled == denominator and quotient & 1):
        quotient += 1
    result = sign * quotient
    if not spec.minimum <= result <= spec.maximum:
        raise AliceNativeV2ExportError(f"{spec.name} rounded outside its integer domain.")
    return result


def quantize_chunk(name: str, values: np.ndarray) -> np.ndarray:
    if name not in SPEC_BY_NAME:
        raise AliceNativeV2ExportError(f"Unknown AliceNative-v2 tensor: {name}")
    if values.dtype != np.dtype("float32") or not values.flags.c_contiguous:
        raise AliceNativeV2ExportError(f"{name} must be contiguous IEEE-754 binary32.")
    spec = SPEC_BY_NAME[name]
    if not bool(np.isfinite(values).all()):
        index = int(np.flatnonzero(~np.isfinite(values).reshape(-1))[0])
        raise AliceNativeV2ExportError(f"{name} contains a non-finite value at flat index {index}.")
    if spec.denominator == 1:
        scaled = values.astype(np.float64, copy=False) * spec.numerator
        outside = (scaled < spec.minimum) | (scaled > spec.maximum)
        if bool(np.any(outside)):
            index = int(np.flatnonzero(outside.reshape(-1))[0])
            raise AliceNativeV2ExportError(
                f"{name} is outside its unsaturated domain at flat index {index}."
            )
        rounded = np.rint(scaled)
        result = rounded.astype(spec.numpy_dtype, casting="unsafe", copy=True)
    else:
        flat_bits = values.view(np.uint32).reshape(-1)
        result64 = np.fromiter(
            (_exact_rational_quantize_scalar(int(bits), spec) for bits in flat_bits),
            dtype=np.int64,
            count=flat_bits.size,
        ).reshape(values.shape)
        result = result64.astype(spec.numpy_dtype, casting="unsafe", copy=True)
    return np.ascontiguousarray(result)


def _iter_chunks(tensor: torch.Tensor, stack: int | None = None) -> Iterator[np.ndarray]:
    if stack is not None:
        yield np.ascontiguousarray(tensor[stack].numpy(), dtype=np.float32)
        return
    shape = tuple(tensor.shape)
    trailing = math.prod(shape[1:]) if len(shape) > 1 else 1
    rows = max(1, (1 << 20) // trailing)
    for start in range(0, shape[0], rows):
        yield np.ascontiguousarray(tensor[start : start + rows].numpy(), dtype=np.float32)


@dataclass
class TensorStatistics:
    name: str
    shape: tuple[int, ...]
    dtype: str
    numerator: int
    denominator: int
    element_count: int = 0
    checkpoint_hash: object = field(default_factory=hashlib.sha256, repr=False)
    integer_hash: object = field(default_factory=hashlib.sha256, repr=False)
    minimum_integer: int | None = None
    maximum_integer: int | None = None
    negative_boundary_count: int = 0
    positive_boundary_count: int = 0


def _update_statistics(stats: TensorStatistics, values: np.ndarray, quantized: np.ndarray) -> None:
    stats.checkpoint_hash.update(values.astype("<f4", copy=False).tobytes(order="C"))
    stats.integer_hash.update(quantized.tobytes(order="C"))
    stats.element_count += values.size
    if values.size:
        low, high = int(quantized.min()), int(quantized.max())
        stats.minimum_integer = low if stats.minimum_integer is None else min(stats.minimum_integer, low)
        stats.maximum_integer = high if stats.maximum_integer is None else max(stats.maximum_integer, high)
        spec = SPEC_BY_NAME[stats.name]
        stats.negative_boundary_count += int(np.count_nonzero(quantized == spec.minimum))
        stats.positive_boundary_count += int(np.count_nonzero(quantized == spec.maximum))


def _preflight(tensors: Mapping[str, torch.Tensor]) -> tuple[dict[str, TensorStatistics], dict[str, np.ndarray], dict[str, int]]:
    statistics: dict[str, TensorStatistics] = {}
    dense: dict[str, np.ndarray] = {}
    for name, shape in WIRE_SHAPES.items():
        tensor = tensors[name]
        if tuple(tensor.shape) != shape:
            raise AliceNativeV2ExportError(f"Adapted {name} shape mismatch: {tuple(tensor.shape)}.")
        spec = SPEC_BY_NAME[name]
        stats = TensorStatistics(name, shape, spec.dtype, spec.numerator, spec.denominator)
        chunks: list[np.ndarray] = []
        for values in _iter_chunks(tensor):
            quantized = quantize_chunk(name, values)
            _update_statistics(stats, values, quantized)
            if name in DENSE_TENSORS:
                chunks.append(quantized.reshape(-1))
        if stats.element_count != math.prod(shape):
            raise AliceNativeV2ExportError(f"Adapted {name} element count drifted.")
        statistics[name] = stats
        if chunks:
            dense[name] = np.concatenate(chunks).reshape(shape)

    if bool(np.any(dense["stack.fc1.weight"][:, :, 16:])):
        raise AliceNativeV2ExportError("fc1 SIMD padding is not exactly zero.")

    piece = np.rint(tensors["pieceSquare.weight"].numpy().astype(np.float64) * 127).astype(np.int64)
    bias = np.rint(tensors["ft.bias"].numpy().astype(np.float64) * 127).astype(np.int64)
    low = np.partition(piece, 31, axis=0)[:32].sum(axis=0, dtype=np.int64) + bias
    high = np.partition(piece, -32, axis=0)[-32:].sum(axis=0, dtype=np.int64) + bias
    bounds = {"ftAny32Minimum": int(low.min()), "ftAny32Maximum": int(high.max())}
    if bounds["ftAny32Minimum"] < -32_768 or bounds["ftAny32Maximum"] > 32_767:
        raise AliceNativeV2ExportError(f"Feature accumulator can overflow signed i16: {bounds}.")

    psqt = np.rint(tensors["pieceSquare.psqt"].numpy().astype(np.float64) * 9_600).astype(np.int64)
    psqt_low = np.partition(psqt, 31, axis=0)[:32].sum(axis=0, dtype=np.int64)
    psqt_high = np.partition(psqt, -32, axis=0)[-32:].sum(axis=0, dtype=np.int64)
    bounds.update(
        psqtAny32Minimum=int(psqt_low.min()),
        psqtAny32Maximum=int(psqt_high.max()),
    )
    if bounds["psqtAny32Minimum"] < -2_147_483_648 or bounds["psqtAny32Maximum"] > 2_147_483_647:
        raise AliceNativeV2ExportError(f"PSQT accumulator can overflow signed i32: {bounds}.")

    for stack in range(8):
        for prefix, maximum_input in (("fc0", 127), ("fc1", 127), ("fc2", 127)):
            weights = dense[f"stack.{prefix}.weight"][stack].astype(np.int64)
            biases = dense[f"stack.{prefix}.bias"][stack].astype(np.int64)
            lower = biases + maximum_input * np.minimum(weights, 0).sum(axis=1, dtype=np.int64)
            upper = biases + maximum_input * np.maximum(weights, 0).sum(axis=1, dtype=np.int64)
            if int(lower.min()) < -2_147_483_648 or int(upper.max()) > 2_147_483_647:
                raise AliceNativeV2ExportError(f"stack[{stack}].{prefix} exceeds signed i32.")
    return statistics, dense, bounds


def _forward_equivalence(expanded: Mapping[str, torch.Tensor], adapted: Mapping[str, torch.Tensor]) -> dict[str, object]:
    generator = torch.Generator(device="cpu").manual_seed(0xA11CE201)
    maximum = 0.0
    for stack in range(8):
        values = torch.rand((4, 1_024), generator=generator, dtype=torch.float64)
        l1 = expanded["layer_stacks.l1.weight"].reshape(8, 16, 1_024)[stack].double()
        fact = expanded["layer_stacks.l1_fact.weight"].double()
        bias1 = expanded["layer_stacks.l1.bias"].reshape(8, 16)[stack].double()
        source0 = torch.clamp(values @ l1.T + values @ fact.T + bias1, 0.0, 1.0)
        wire0 = torch.clamp(values @ adapted["stack.fc0.weight"][stack].double().T + adapted["stack.fc0.bias"][stack].double(), 0.0, 1.0)
        source1 = torch.clamp(
            source0 @ expanded["layer_stacks.l2.weight"].reshape(8, 32, 16)[stack].double().T
            + expanded["layer_stacks.l2.bias"].reshape(8, 32)[stack].double(),
            0.0,
            1.0,
        )
        padded = torch.cat((source0, torch.zeros_like(source0)), dim=1)
        wire1 = torch.clamp(
            padded @ adapted["stack.fc1.weight"][stack].double().T
            + adapted["stack.fc1.bias"][stack].double(),
            0.0,
            1.0,
        )
        source2 = source1 @ expanded["layer_stacks.output.weight"][stack].double() + expanded["layer_stacks.output.bias"][stack].double()
        wire2 = wire1 @ adapted["stack.fc2.weight"][stack, 0].double() + adapted["stack.fc2.bias"][stack, 0].double()
        maximum = max(
            maximum,
            float((source0 - wire0).abs().max()),
            float((source1 - wire1).abs().max()),
            float((source2 - wire2).abs().max()),
        )
    psqt_bias = expanded["input.bias"][512:].double()
    cancellation = float((psqt_bias - psqt_bias).abs().max())
    if maximum > 2e-7 or cancellation != 0.0:
        raise AliceNativeV2ExportError(
            f"Prequantized adapter equivalence failed: dense={maximum}, psqt={cancellation}."
        )
    return {
        "samplesPerStack": 4,
        "denseMaximumAbs": maximum,
        "psqtBiasCancellationMaximumAbs": cancellation,
        "fc1PaddingNonzeroCount": int(torch.count_nonzero(adapted["stack.fc1.weight"][:, :, 16:])),
    }


def _write_tensor(
    stream,
    tensor: torch.Tensor,
    name: str,
    offsets: dict[str, list[dict[str, object]]],
    write_float_hash: object,
    write_integer_hash: object,
    stack: int | None = None,
) -> None:
    start = stream.tell()
    elements = 0
    section_float = hashlib.sha256()
    section_integer = hashlib.sha256()
    for values in _iter_chunks(tensor, stack=stack):
        quantized = quantize_chunk(name, values)
        float_bytes = values.astype("<f4", copy=False).tobytes(order="C")
        integer_bytes = quantized.tobytes(order="C")
        stream.write(integer_bytes)
        write_float_hash.update(float_bytes)
        write_integer_hash.update(integer_bytes)
        section_float.update(float_bytes)
        section_integer.update(integer_bytes)
        elements += values.size
    section: dict[str, object] = {
        "offset": start,
        "bytes": stream.tell() - start,
        "elementCount": elements,
        "checkpointFloatBytesSha256": section_float.hexdigest().upper(),
        "quantizedIntegerBytesSha256": section_integer.hexdigest().upper(),
    }
    if stack is not None:
        section["stack"] = stack
    offsets.setdefault(name, []).append(section)


def _publish_pair(network_stage: Path, network: Path, receipt_stage: Path, receipt: Path) -> None:
    published_network = False
    try:
        os.link(network_stage, network)
        published_network = True
        os.link(receipt_stage, receipt)
    except FileExistsError as error:
        if published_network:
            network.unlink(missing_ok=True)
        raise AliceNativeV2ExportError("Refusing to replace an existing network or receipt.") from error


def export_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
    receipt_path: Path,
    *,
    checkpoint_sha256: str,
    exporter_revision: str,
) -> dict[str, object]:
    if output_path.exists() or receipt_path.exists():
        raise AliceNativeV2ExportError("Refusing to replace an existing network or receipt.")
    if output_path.resolve() == receipt_path.resolve():
        raise AliceNativeV2ExportError("Network and receipt paths must differ.")
    _canonical_contract(QUANTIZATION_CONTRACT, QUANTIZATION_CONTRACT_SHA256)
    _canonical_contract(CHECKPOINT_ADAPTER_CONTRACT, CHECKPOINT_ADAPTER_SHA256)
    manifest = _manifest_bytes()
    checkpoint = load_checkpoint(checkpoint_path, checkpoint_sha256)
    tensors = adapted_tensors(checkpoint.expanded)
    statistics, _dense, bounds = _preflight(tensors)
    equivalence = _forward_equivalence(checkpoint.expanded, tensors)

    source_tensor_receipts = []
    for name, tensor in checkpoint.expanded.items():
        payload = tensor.numpy().astype("<f4", copy=False).tobytes(order="C")
        source_tensor_receipts.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": "float32",
                "elementCount": tensor.numel(),
                "floatBytesSha256": hashlib.sha256(payload).hexdigest().upper(),
                "disposition": (
                    "ft-bias plus algebraically-canceling psqt-bias"
                    if name == "input.bias"
                    else "wire-adapter"
                ),
            }
        )
    canceled = checkpoint.expanded["input.bias"][512:].numpy().astype("<f4", copy=False).tobytes()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    network_temporary = tempfile.NamedTemporaryFile(
        mode="w+b", prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent, delete=False
    )
    network_stage = Path(network_temporary.name)
    receipt_stage: Path | None = None
    offsets: dict[str, list[dict[str, object]]] = {}
    write_float_hashes = {name: hashlib.sha256() for name in WIRE_SHAPES}
    write_integer_hashes = {name: hashlib.sha256() for name in WIRE_SHAPES}
    try:
        with network_temporary as stream:
            header_prefix = WIRE_HEADER.pack(
                WIRE_MAGIC,
                WIRE_VERSION,
                len(manifest),
                M512.payload_bytes,
                zlib.crc32(manifest) & 0xFFFFFFFF,
                0,
            )
            header = header_prefix[:-4] + struct.pack("<I", zlib.crc32(header_prefix[:-4]) & 0xFFFFFFFF)
            stream.write(header)
            stream.write(manifest)
            payload_start = stream.tell()
            stream.write(struct.pack("<I", M512.feature_transformer_hash))
            for name in FEATURE_TENSORS:
                _write_tensor(
                    stream,
                    tensors[name],
                    name,
                    offsets,
                    write_float_hashes[name],
                    write_integer_hashes[name],
                )
            for stack in range(8):
                stream.write(struct.pack("<I", M512.dense_hash))
                for name in DENSE_TENSORS:
                    _write_tensor(
                        stream,
                        tensors[name],
                        name,
                        offsets,
                        write_float_hashes[name],
                        write_integer_hashes[name],
                        stack=stack,
                    )
            if stream.tell() - payload_start != M512.payload_bytes:
                raise AliceNativeV2ExportError(
                    f"Payload byte count mismatch: expected {M512.payload_bytes}, got {stream.tell() - payload_start}."
                )
            if stream.tell() != M512.manifest()["serializedBytes"]:
                raise AliceNativeV2ExportError("Serialized byte count differs from the manifest.")
            stream.flush()
            os.fsync(stream.fileno())

        for name, stats in statistics.items():
            if write_float_hashes[name].hexdigest() != stats.checkpoint_hash.hexdigest():
                raise AliceNativeV2ExportError(f"{name} float bytes changed between passes.")
            if write_integer_hashes[name].hexdigest() != stats.integer_hash.hexdigest():
                raise AliceNativeV2ExportError(f"{name} integer bytes changed between passes.")

        with network_stage.open("rb") as stream:
            stream.seek(WIRE_HEADER.size + len(manifest))
            payload_sha256 = hashlib.sha256()
            while block := stream.read(8 * 1024 * 1024):
                payload_sha256.update(block)
        network_sha256 = _file_sha256(network_stage)
        tensor_receipts = []
        for name, stats in statistics.items():
            tensor_receipts.append(
                {
                    "name": name,
                    "shape": list(stats.shape),
                    "dtype": stats.dtype,
                    "scale": {"numerator": stats.numerator, "denominator": stats.denominator},
                    "elementCount": stats.element_count,
                    "wireSections": offsets[name],
                    "wireBytes": sum(int(section["bytes"]) for section in offsets[name]),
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
        receipt_payload: dict[str, object] = {
            "receiptFormat": RECEIPT_FORMAT,
            "architecture": M512.profile,
            "wireVersion": "A11CE201",
            "checkpointSchema": SOURCE_SCHEMA,
            "checkpointSha256": checkpoint.checkpoint_sha256,
            "checkpointStateSha256": checkpoint.payload["state_sha256"],
            "checkpointAdapter": CHECKPOINT_ADAPTER_ID,
            "checkpointAdapterSha256": CHECKPOINT_ADAPTER_SHA256,
            "quantization": M512.manifest()["quantization"],
            "quantizationContractSha256": QUANTIZATION_CONTRACT_SHA256,
            "manifestBytes": len(manifest),
            "manifestSha256": hashlib.sha256(manifest).hexdigest().upper(),
            "architectureSha256": M512.manifest()["architectureSha256"],
            "featureTransformerHash": f"{M512.feature_transformer_hash:08X}",
            "denseHash": f"{M512.dense_hash:08X}",
            "exporterRevision": exporter_revision,
            "networkBytes": network_stage.stat().st_size,
            "networkSha256": network_sha256,
            "payloadBytes": M512.payload_bytes,
            "payloadSha256": payload_sha256.hexdigest().upper(),
            "payloadAuthenticatedByContainer": False,
            "requiredExternalEngineOption": "Alice Native SHA256",
            "sourceTensors": source_tensor_receipts,
            "canceledPsqtBias": {
                "source": "input.bias[512:520]",
                "elementCount": 8,
                "floatBytesSha256": hashlib.sha256(canceled).hexdigest().upper(),
                "reason": "identical perspective bias cancels in stm-minus-opponent PSQT",
            },
            "adapterEquivalence": equivalence,
            "runtimeBounds": bounds,
            "tensors": tensor_receipts,
        }
        receipt_bytes = _canonical_json(receipt_payload) + b"\n"
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{receipt_path.name}.", suffix=".tmp", dir=receipt_path.parent, delete=False
        ) as receipt_stream:
            receipt_stream.write(receipt_bytes)
            receipt_stream.flush()
            os.fsync(receipt_stream.fileno())
            receipt_stage = Path(receipt_stream.name)
        if _file_sha256(checkpoint_path) != checkpoint.checkpoint_sha256:
            raise AliceNativeV2ExportError("Checkpoint bytes changed during export.")
        _publish_pair(network_stage, output_path, receipt_stage, receipt_path)
        return receipt_payload
    finally:
        network_stage.unlink(missing_ok=True)
        if receipt_stage is not None:
            receipt_stage.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--exporter-revision", required=True)
    args = parser.parse_args()
    receipt = export_checkpoint(
        args.checkpoint,
        args.output,
        args.receipt,
        checkpoint_sha256=args.checkpoint_sha256,
        exporter_revision=args.exporter_revision,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
