"""Sealed compact architecture and deterministic fixture exporter for Alice v2."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import BinaryIO
import zlib

from alice_native_v1 import PIECE_SQUARE_DIMENSIONS, PIECE_SQUARE_HASH, PIECE_SQUARE_NAME


WIRE_MAGIC = b"ALNNV2\0\0"
WIRE_VERSION = 0xA11CE201
WIRE_HEADER = struct.Struct("<8sIIQII")
TENSOR_LAYOUT_ID = "alice-native-compact-tensors-v1"
QUANTIZATION_ID = "alice-native-piece-i16-psqt-i32-dense-i8-v1"
QUANTIZATION_CONTRACT_SHA256 = (
    "561B9040F0FC33A36DC05EDC700C9F40130D0B467EF78E957BAA743BB2EEC14F"
)
CHECKPOINT_ADAPTER_ID = "alice-native-checkpoint-v2-m512-expanded-v1"
CHECKPOINT_ADAPTER_SHA256 = (
    "5B925781C27B6DF05824BCC79D8CBD46685A130C1608ED3A645EC62A55A808B2"
)
RULES_ID = "alice-rules-v1"
KING_BUCKET_REVISION = "halfkav2-hm-32-v1"
ORIENTATION_REVISION = "halfkav2-hm-v1"


def _canonical_json(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().upper()


def _crc32(payload: bytes) -> int:
    return zlib.crc32(payload) & 0xFFFFFFFF


@dataclass(frozen=True)
class CompactArchitecture:
    profile: str
    transformer_width: int
    hidden1: int = 16
    hidden2: int = 32
    output: int = 1
    psqt_buckets: int = 8
    layer_stacks: int = 8

    def __post_init__(self) -> None:
        if self.profile not in ("AliceNative-v2-S256", "AliceNative-v2-M512"):
            raise ValueError(f"Unknown compact Alice profile: {self.profile}")
        expected_width = 256 if self.profile.endswith("S256") else 512
        if self.transformer_width != expected_width:
            raise ValueError("Profile name and transformer width disagree")
        if (self.hidden1, self.hidden2, self.output, self.psqt_buckets, self.layer_stacks) != (16, 32, 1, 8, 8):
            raise ValueError("The compact v2 hidden/PSQT/stack contract is sealed")

    @property
    def dense_input(self) -> int:
        return 2 * self.transformer_width

    @property
    def feature_transformer_hash(self) -> int:
        return PIECE_SQUARE_HASH ^ self.dense_input

    @property
    def dense_hash(self) -> int:
        previous = 0xEC42E90D ^ self.dense_input
        for outputs in (self.hidden1, self.hidden2, self.output):
            layer_hash = (0xCC03DAE4 + outputs) & 0xFFFFFFFF
            layer_hash ^= previous >> 1
            layer_hash ^= (previous << 31) & 0xFFFFFFFF
            if outputs != self.output:
                layer_hash = (layer_hash + 0x538D24C7) & 0xFFFFFFFF
            previous = layer_hash
        return previous

    @property
    def composite_hash(self) -> int:
        return self.feature_transformer_hash ^ self.dense_hash

    @property
    def feature_bytes(self) -> int:
        return (
            4  # feature component hash
            + 2 * self.transformer_width
            + 2 * PIECE_SQUARE_DIMENSIONS * self.transformer_width
            + 4 * PIECE_SQUARE_DIMENSIONS * self.psqt_buckets
        )

    @property
    def dense_stack_bytes(self) -> int:
        return (
            4  # dense stack component hash
            + 4 * self.hidden1
            + self.hidden1 * self.dense_input
            + 4 * self.hidden2
            + self.hidden2 * self.hidden2
            + 4 * self.output
            + self.output * self.hidden2
        )

    @property
    def dense_bytes(self) -> int:
        return self.layer_stacks * self.dense_stack_bytes

    @property
    def payload_bytes(self) -> int:
        return self.feature_bytes + self.dense_bytes

    def tensor_order(self) -> list[str]:
        width = self.transformer_width
        return [
            "feature.hash.u32[1]",
            f"ft.bias.i16[{width}]",
            f"pieceSquare.weight.i16[{PIECE_SQUARE_DIMENSIONS}][{width}]",
            f"pieceSquare.psqt.i32[{PIECE_SQUARE_DIMENSIONS}][8]",
            "stack[8].hash.u32[1]",
            "stack[8].fc0.bias.i32[16]",
            f"stack[8].fc0.weight.i8[16][{2 * width}]",
            "stack[8].fc1.bias.i32[32]",
            "stack[8].fc1.weight.i8[32][32]",
            "stack[8].fc2.bias.i32[1]",
            "stack[8].fc2.weight.i8[1][32]",
        ]

    def _semantic_manifest(self) -> dict:
        return {
            "architecture": self.profile,
            "checkpointAdapter": (
                {
                    "format": CHECKPOINT_ADAPTER_ID,
                    "sha256": CHECKPOINT_ADAPTER_SHA256,
                }
                if self.profile == "AliceNative-v2-M512"
                else None
            ),
            "componentHashes": {
                "composite": f"{self.composite_hash:08X}",
                "dense": f"{self.dense_hash:08X}",
                "featureTransformer": f"{self.feature_transformer_hash:08X}",
                "pieceSquare": f"{PIECE_SQUARE_HASH:08X}",
            },
            "dense": {
                "input": self.dense_input,
                "hidden": [self.hidden1, self.hidden2],
                "output": self.output,
                "layerStacks": self.layer_stacks,
            },
            "endianness": "little",
            "features": {
                "pieceSquare": {
                    "dimensions": PIECE_SQUARE_DIMENSIONS,
                    "hash": f"{PIECE_SQUARE_HASH:08X}",
                    "id": PIECE_SQUARE_NAME,
                    "kingBucketRevision": KING_BUCKET_REVISION,
                    "orientationRevision": ORIENTATION_REVISION,
                    "relationOrder": ["SAME", "OTHER"],
                },
                "threat": None,
                "pair": None,
            },
            "payloadBytes": self.payload_bytes,
            "profile": {
                "transformerHalfWidth": self.transformer_width,
                "psqtBuckets": self.psqt_buckets,
            },
            "quantization": QUANTIZATION_ID,
            "quantizationContractSha256": QUANTIZATION_CONTRACT_SHA256,
            "rules": RULES_ID,
            "tensorEncoding": "raw",
            "tensorLayout": TENSOR_LAYOUT_ID,
            "tensorOrder": self.tensor_order(),
            "wireVersion": WIRE_VERSION,
        }

    def manifest(self) -> dict:
        semantic = self._semantic_manifest()
        semantic["architectureSha256"] = _sha256(_canonical_json(semantic))
        manifest_bytes = 0
        serialized_bytes = 0
        for _ in range(8):
            candidate = dict(semantic)
            candidate["manifestBytes"] = manifest_bytes
            candidate["serializedBytes"] = serialized_bytes
            encoded = _canonical_json(candidate)
            new_manifest_bytes = len(encoded)
            new_serialized_bytes = WIRE_HEADER.size + new_manifest_bytes + self.payload_bytes
            if (new_manifest_bytes, new_serialized_bytes) == (manifest_bytes, serialized_bytes):
                return candidate
            manifest_bytes, serialized_bytes = new_manifest_bytes, new_serialized_bytes
        raise AssertionError("Compact manifest size did not converge")


S256 = CompactArchitecture("AliceNative-v2-S256", 256)
M512 = CompactArchitecture("AliceNative-v2-M512", 512)

if S256.payload_bytes != 24_586_564:
    raise AssertionError(f"S256 payload drift: {S256.payload_bytes}")
if M512.payload_bytes != 47_721_284:
    raise AssertionError(f"M512 payload drift: {M512.payload_bytes}")


def write_manifest(path: str | Path, architecture: CompactArchitecture) -> dict:
    manifest = architecture.manifest()
    Path(path).write_bytes(_canonical_json(manifest) + b"\n")
    return manifest


def _write_zeros(stream: BinaryIO, size: int, digest: "hashlib._Hash") -> None:
    block = bytes(1024 * 1024)
    remaining = size
    while remaining:
        chunk = block if remaining >= len(block) else block[:remaining]
        stream.write(chunk)
        digest.update(chunk)
        remaining -= len(chunk)


def export_zero_fixture(path: str | Path, architecture: CompactArchitecture) -> dict:
    manifest = architecture.manifest()
    encoded_manifest = _canonical_json(manifest)
    manifest_crc = _crc32(encoded_manifest)
    header_prefix = WIRE_HEADER.pack(
        WIRE_MAGIC,
        WIRE_VERSION,
        len(encoded_manifest),
        architecture.payload_bytes,
        manifest_crc,
        0,
    )
    header = header_prefix[:-4] + struct.pack("<I", _crc32(header_prefix[:-4]))
    payload_digest = hashlib.sha256()
    target = Path(path)
    with target.open("wb") as stream:
        stream.write(header)
        stream.write(encoded_manifest)
        feature_hash = struct.pack("<I", architecture.feature_transformer_hash)
        stream.write(feature_hash)
        payload_digest.update(feature_hash)
        _write_zeros(stream, architecture.feature_bytes - 4, payload_digest)
        dense_hash = struct.pack("<I", architecture.dense_hash)
        for _ in range(architecture.layer_stacks):
            stream.write(dense_hash)
            payload_digest.update(dense_hash)
            _write_zeros(stream, architecture.dense_stack_bytes - 4, payload_digest)
    receipt = verify_fixture(target)
    receipt["payloadSha256"] = payload_digest.hexdigest().upper()
    return receipt


def verify_fixture(path: str | Path) -> dict:
    source = Path(path)
    with source.open("rb") as stream:
        header = stream.read(WIRE_HEADER.size)
        if len(header) != WIRE_HEADER.size:
            raise ValueError("Truncated Alice v2 fixture header")
        if _crc32(header[:-4]) != struct.unpack_from("<I", header, WIRE_HEADER.size - 4)[0]:
            raise ValueError("Alice v2 fixture header CRC32 mismatch")
        magic, version, manifest_size, payload_size, manifest_crc, _header_crc = WIRE_HEADER.unpack(header)
        if magic != WIRE_MAGIC or version != WIRE_VERSION:
            raise ValueError("Unknown Alice v2 fixture wire identity")
        encoded_manifest = stream.read(manifest_size)
        if len(encoded_manifest) != manifest_size or _crc32(encoded_manifest) != manifest_crc:
            raise ValueError("Alice v2 fixture manifest mismatch")
        manifest = json.loads(encoded_manifest)
        if manifest["payloadBytes"] != payload_size:
            raise ValueError("Manifest and wire payload sizes disagree")
        profile = manifest.get("architecture")
        architecture = {
            S256.profile: S256,
            M512.profile: M512,
        }.get(profile)
        if architecture is None or architecture.payload_bytes != payload_size:
            raise ValueError("Unknown Alice v2 fixture architecture")
        payload_start = stream.tell()
        observed_feature_hash = struct.unpack(
            "<I", stream.read(4)
        )[0]
        if observed_feature_hash != architecture.feature_transformer_hash:
            raise ValueError("Alice v2 fixture feature hash mismatch")
        stream.seek(architecture.feature_bytes - 4, 1)
        for stack in range(architecture.layer_stacks):
            observed_dense_hash = struct.unpack("<I", stream.read(4))[0]
            if observed_dense_hash != architecture.dense_hash:
                raise ValueError(f"Alice v2 fixture dense hash mismatch at stack {stack}")
            stream.seek(architecture.dense_stack_bytes - 4, 1)
        stream.seek(payload_start)
        payload_digest = hashlib.sha256()
        remaining = payload_size
        while remaining:
            chunk = stream.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError("Truncated Alice v2 fixture payload")
            payload_digest.update(chunk)
            remaining -= len(chunk)
        if stream.read(1):
            raise ValueError("Trailing Alice v2 fixture bytes are forbidden")
    actual_bytes = source.stat().st_size
    if actual_bytes != manifest["serializedBytes"]:
        raise ValueError("Serialized fixture length differs from the manifest")
    semantic = dict(manifest)
    architecture_hash = semantic.pop("architectureSha256")
    semantic.pop("manifestBytes")
    semantic.pop("serializedBytes")
    if _sha256(_canonical_json(semantic)) != architecture_hash:
        raise ValueError("Architecture manifest SHA-256 mismatch")
    return {
        "architecture": manifest["architecture"],
        "architectureSha256": architecture_hash,
        "fileBytes": actual_bytes,
        "fileSha256": hashlib.sha256(source.read_bytes()).hexdigest().upper(),
        "manifestBytes": manifest_size,
        "payloadBytes": payload_size,
        "payloadSha256": payload_digest.hexdigest().upper(),
    }
