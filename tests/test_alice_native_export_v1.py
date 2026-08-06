"""End-to-end wire and publication qualification for AliceNative-v1."""

from __future__ import annotations

import ast
from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from alice_native_export_v1 import (
    AliceNativeExportError,
    EXPECTED_METADATA,
    MANIFEST_PATH,
    MANIFEST_SHA256,
    NATIVE_WIRE_BYTES,
    SafeTensorSource,
    TENSOR_SHAPES,
    _publish_staged_pair,
    _validate_dense_envelopes,
    export_source,
    validate_source,
)
from alice_native_verify_v1 import (
    AliceNativeVerificationError,
    SafeTensorVerificationSource,
    verify_source_against_wire,
)


class VirtualZeroCheckpoint:
    """Exact fixed-shape checkpoint without allocating its 660 MiB float payload."""

    def __init__(self, *, mutate_second_ft_pass: bool = False) -> None:
        self.calls: Counter[tuple[str, int | None]] = Counter()
        self.metadata_value = dict(EXPECTED_METADATA)
        self.shapes = dict(TENSOR_SHAPES)
        self.dtypes = {name: "F32" for name in TENSOR_SHAPES}
        self.mutate_second_ft_pass = mutate_second_ft_pass

    def keys(self) -> tuple[str, ...]:
        return tuple(self.shapes)

    def metadata(self) -> dict[str, str]:
        return dict(self.metadata_value)

    def shape(self, name: str) -> tuple[int, ...]:
        return self.shapes[name]

    def dtype(self, name: str) -> str:
        return self.dtypes[name]

    def iter_chunks(self, name: str, stack: int | None = None):
        self.calls[(name, stack)] += 1
        shape = self.shapes[name]
        if stack is not None:
            if not 0 <= stack < shape[0]:
                raise AssertionError(f"Invalid virtual stack {stack} for {name}.")
            yield np.zeros(shape[1:], dtype=np.float32)
            return

        trailing = math.prod(shape[1:]) if len(shape) > 1 else 1
        rows_per_chunk = max(1, (1 << 20) // trailing)
        for start in range(0, shape[0], rows_per_chunk):
            rows = min(rows_per_chunk, shape[0] - start)
            chunk = np.zeros((rows, *shape[1:]), dtype=np.float32)
            if (
                self.mutate_second_ft_pass
                and name == "ft.bias"
                and self.calls[(name, stack)] == 2
                and start == 0
            ):
                chunk.reshape(-1)[0] = np.float32(1 / 256)
            yield chunk


def _update_zeros(digest, byte_count: int) -> None:
    block = bytes(1 << 20)
    blocks, remainder = divmod(byte_count, len(block))
    for _ in range(blocks):
        digest.update(block)
    digest.update(block[:remainder])


def _expected_zero_wire_sha256(manifest: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(struct.pack("<III", 0xA11CE001, 0xEC7CCD50, len(manifest)))
    digest.update(manifest)
    digest.update(struct.pack("<I", 0x8F4FBC46))
    for byte_count in (2_048, 122_486_784, 3_827_712, 92_274_688, 1_441_792):
        _update_zeros(digest, byte_count)
    for _ in range(8):
        digest.update(struct.pack("<I", 0x63337116))
        for byte_count in (128, 32_768, 128, 2_048, 4, 128):
            _update_zeros(digest, byte_count)
    return digest.hexdigest().upper()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _zero_dense_tensors() -> dict[str, np.ndarray]:
    names = (
        "stack.fc0.bias",
        "stack.fc0.weight",
        "stack.fc1.bias",
        "stack.fc1.weight",
        "stack.fc2.bias",
        "stack.fc2.weight",
    )
    return {name: np.zeros(TENSOR_SHAPES[name], dtype=np.int64) for name in names}


class AliceNativeExportTests(unittest.TestCase):
    def test_independent_verifier_does_not_import_export_implementation(self) -> None:
        verifier_path = Path(__file__).resolve().parents[1] / "alice_native_verify_v1.py"
        tree = ast.parse(verifier_path.read_text(encoding="utf-8"))
        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules.append(node.module)
        self.assertFalse(
            any(module.startswith("alice_native_export") for module in imported_modules)
        )

    def test_manifest_identity_is_frozen(self) -> None:
        raw = MANIFEST_PATH.read_bytes()
        self.assertEqual(raw[-1:], b"\n")
        self.assertNotEqual(raw[-2:], b"\n\n")
        self.assertEqual(len(raw) - 1, 1_043)
        self.assertEqual(hashlib.sha256(raw[:-1]).hexdigest().upper(), MANIFEST_SHA256)

    def test_source_inventory_metadata_shape_and_dtype_are_strict(self) -> None:
        valid = VirtualZeroCheckpoint()
        validate_source(valid)

        wrong_metadata = VirtualZeroCheckpoint()
        wrong_metadata.metadata_value["architecture"] = "other"
        with self.assertRaisesRegex(AliceNativeExportError, "metadata mismatch"):
            validate_source(wrong_metadata)

        wrong_shape = VirtualZeroCheckpoint()
        wrong_shape.shapes["ft.bias"] = (1_023,)
        with self.assertRaisesRegex(AliceNativeExportError, "shape mismatch"):
            validate_source(wrong_shape)

        wrong_dtype = VirtualZeroCheckpoint()
        wrong_dtype.dtypes["ft.bias"] = "F16"
        with self.assertRaisesRegex(AliceNativeExportError, "Safetensors F32"):
            validate_source(wrong_dtype)

    def test_dense_affine_envelopes_require_i16_fc0_and_fc1(self) -> None:
        fc0_overflow = _zero_dense_tensors()
        fc0_overflow["stack.fc0.bias"][0, 0] = 32_768
        with self.assertRaisesRegex(AliceNativeExportError, "fc0.*signed i16"):
            _validate_dense_envelopes(fc0_overflow)

        fc1_overflow = _zero_dense_tensors()
        fc1_overflow["stack.fc1.weight"][0, 0, :] = 127
        with self.assertRaisesRegex(AliceNativeExportError, "fc1.*signed i16"):
            _validate_dense_envelopes(fc1_overflow)

    def test_hard_link_pair_publication_rolls_back_partial_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staged_network = root / "network.tmp"
            staged_receipt = root / "receipt.tmp"
            network = root / "network.nnue"
            receipt = root / "network.json"
            staged_network.write_bytes(b"network")
            staged_receipt.write_bytes(b"receipt")
            receipt.write_bytes(b"existing")

            with self.assertRaises(FileExistsError):
                _publish_staged_pair(staged_network, network, staged_receipt, receipt)
            self.assertFalse(network.exists())
            self.assertEqual(receipt.read_bytes(), b"existing")
            self.assertEqual(staged_network.read_bytes(), b"network")

            receipt.unlink()
            _publish_staged_pair(staged_network, network, staged_receipt, receipt)
            self.assertTrue(network.samefile(staged_network))
            self.assertTrue(receipt.samefile(staged_receipt))

    def test_identity_and_existing_destinations_fail_before_tensor_scans(self) -> None:
        source = VirtualZeroCheckpoint()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "existing.nnue"
            output.write_bytes(b"preserve")
            with self.assertRaisesRegex(AliceNativeExportError, "Refusing to replace"):
                export_source(
                    source,
                    output,
                    checkpoint_sha256="0" * 64,
                    exporter_revision="1" * 40,
                )
            self.assertEqual(source.calls, Counter())
            self.assertEqual(output.read_bytes(), b"preserve")

        with self.assertRaisesRegex(AliceNativeExportError, "64 hexadecimal"):
            export_source(
                source,
                Path("unused.nnue"),
                checkpoint_sha256="not-a-hash",
                exporter_revision="1" * 40,
            )
        with self.assertRaisesRegex(AliceNativeExportError, "40-character Git commit"):
            export_source(
                source,
                Path("unused.nnue"),
                checkpoint_sha256="0" * 64,
                exporter_revision="short",
            )

    def test_source_mutation_between_passes_is_never_published(self) -> None:
        source = VirtualZeroCheckpoint(mutate_second_ft_pass=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            network = root / "mutated.nnue"
            receipt = root / "mutated.json"
            with self.assertRaisesRegex(AliceNativeExportError, "changed between preflight"):
                export_source(
                    source,
                    network,
                    checkpoint_sha256="0" * 64,
                    exporter_revision="1" * 40,
                    receipt_path=receipt,
                )
            self.assertFalse(network.exists())
            self.assertFalse(receipt.exists())
            self.assertEqual(list(root.iterdir()), [])

    def test_safetensors_source_reads_float32_chunks_and_stacks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small.safetensors"
            tensor = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
            save_file({"sample": tensor}, path, metadata={"format": "fixture"})
            with SafeTensorSource(path) as source:
                self.assertEqual(source.keys(), ("sample",))
                self.assertEqual(source.metadata(), {"format": "fixture"})
                self.assertEqual(source.shape("sample"), (2, 3, 4))
                self.assertEqual(source.dtype("sample"), "F32")
                complete = np.concatenate(list(source.iter_chunks("sample")), axis=0).copy()
                stack = next(source.iter_chunks("sample", stack=1)).copy()
            with SafeTensorVerificationSource(path) as source:
                verified_complete = np.concatenate(
                    list(source.iter_chunks("sample")), axis=0
                ).copy()
                verified_stack = next(source.iter_chunks("sample", stack=1)).copy()
            self.assertTrue(np.array_equal(complete, tensor))
            self.assertTrue(np.array_equal(stack, tensor[1]))
            self.assertTrue(np.array_equal(verified_complete, tensor))
            self.assertTrue(np.array_equal(verified_stack, tensor[1]))
            del complete, stack, tensor, verified_complete, verified_stack
            gc.collect()

    def test_full_zero_export_has_canonical_bytes_and_receipt(self) -> None:
        source = VirtualZeroCheckpoint()
        manifest = MANIFEST_PATH.read_bytes()[:-1]
        expected_sha256 = _expected_zero_wire_sha256(manifest)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            network = root / "alice-zero.nnue"
            receipt_path = root / "alice-zero.receipt.json"
            receipt = export_source(
                source,
                network,
                checkpoint_sha256="A" * 64,
                exporter_revision="b" * 40,
                receipt_path=receipt_path,
            )

            self.assertEqual(network.stat().st_size, NATIVE_WIRE_BYTES)
            self.assertEqual(_file_sha256(network), expected_sha256)
            self.assertEqual(receipt["networkSha256"], expected_sha256)
            self.assertEqual(receipt["networkBytes"], NATIVE_WIRE_BYTES)
            self.assertEqual(receipt["checkpointSha256"], "A" * 64)
            self.assertEqual(receipt["exporterCommit"], "b" * 40)

            raw_receipt = receipt_path.read_bytes()
            self.assertEqual(
                raw_receipt,
                json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("ascii")
                + b"\n",
            )
            tensor_receipts = {entry["name"]: entry for entry in receipt["tensors"]}
            self.assertEqual(len(tensor_receipts["ft.bias"]["wireSections"]), 1)
            self.assertEqual(len(tensor_receipts["stack.fc0.bias"]["wireSections"]), 8)
            self.assertTrue(
                all(
                    entry["saturationCount"] == 0
                    and entry["nonFiniteCount"] == 0
                    and entry["outOfRangeCount"] == 0
                    for entry in tensor_receipts.values()
                )
            )

            verification = verify_source_against_wire(
                VirtualZeroCheckpoint(),
                network,
                receipt_path,
                checkpoint_sha256="A" * 64,
            )
            self.assertEqual(verification["networkSha256"], expected_sha256)
            self.assertEqual(verification["tensorCount"], 11)
            self.assertEqual(verification["mismatchCount"], 0)

            receipt_path.write_bytes(json.dumps(receipt, indent=2).encode("ascii"))
            with self.assertRaisesRegex(AliceNativeVerificationError, "not canonical JSON"):
                verify_source_against_wire(
                    VirtualZeroCheckpoint(),
                    network,
                    receipt_path,
                    checkpoint_sha256="A" * 64,
                )
            receipt_path.write_bytes(raw_receipt)

            with network.open("r+b") as destination:
                destination.seek(0)
                destination.write(b"\x00")
                destination.flush()
            with self.assertRaises(AliceNativeVerificationError):
                verify_source_against_wire(
                    VirtualZeroCheckpoint(),
                    network,
                    receipt_path,
                    checkpoint_sha256="A" * 64,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
