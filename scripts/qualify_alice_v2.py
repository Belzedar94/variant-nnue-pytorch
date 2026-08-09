"""Run bounded loader, export, native-parity, and CUDA smokes for Alice v2."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from alice_native_v2 import M512, S256, export_zero_fixture, write_manifest  # noqa: E402
from alice_v2_model import CompactAliceV2NNUE  # noqa: E402


DLL_DIRECTORY_HANDLES = []


def prepare_windows_dll_search(dll_path: Path) -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    candidates = [dll_path.resolve().parent]
    candidates.extend(Path(part) for part in os.environ.get("PATH", "").split(os.pathsep) if part)
    seen = set()
    for directory in candidates:
        resolved = str(directory.resolve())
        if resolved.lower() in seen or not directory.is_dir():
            continue
        seen.add(resolved.lower())
        if directory == dll_path.resolve().parent or (directory / "libwinpthread-1.dll").is_file():
            DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(resolved))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_json(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


class SparseBatch(ctypes.Structure):
    _fields_ = [
        ("num_inputs", ctypes.c_int),
        ("size", ctypes.c_int),
        ("is_white", ctypes.POINTER(ctypes.c_float)),
        ("outcome", ctypes.POINTER(ctypes.c_float)),
        ("score", ctypes.POINTER(ctypes.c_float)),
        ("num_active_white_features", ctypes.c_int),
        ("num_active_black_features", ctypes.c_int),
        ("max_active_features", ctypes.c_int),
        ("white", ctypes.POINTER(ctypes.c_int)),
        ("black", ctypes.POINTER(ctypes.c_int)),
        ("white_values", ctypes.POINTER(ctypes.c_float)),
        ("black_values", ctypes.POINTER(ctypes.c_float)),
        ("psqt_indices", ctypes.POINTER(ctypes.c_int)),
        ("layer_stack_indices", ctypes.POINTER(ctypes.c_int)),
    ]


def load_entries(path: Path) -> list[dict]:
    with path.open("r", encoding="ascii") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def qualify_loader(dll_path: Path, binary: Path, expected: list[dict]) -> dict:
    prepare_windows_dll_search(dll_path)
    library = ctypes.CDLL(str(dll_path.resolve()))
    pointer = ctypes.POINTER(SparseBatch)
    create = library.create_alice_v2_sparse_batch_stream
    create.restype = ctypes.c_void_p
    create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_bool, ctypes.c_bool, ctypes.c_int]
    fetch = library.fetch_next_alice_v2_sparse_batch
    fetch.restype = pointer
    fetch.argtypes = [ctypes.c_void_p]
    destroy_batch = library.destroy_alice_v2_sparse_batch
    destroy_batch.argtypes = [pointer]
    destroy_stream = library.destroy_alice_v2_sparse_batch_stream
    destroy_stream.argtypes = [ctypes.c_void_p]

    stream = create(b"AliceHalfKAv2_hm_Rel-v1", 1, str(binary.resolve()).encode("ascii"), 256, False, False, 0)
    if not stream:
        raise RuntimeError("C++ Alice v2 loader rejected the sealed corpus")
    row = 0
    total_white = 0
    total_black = 0
    batches = 0
    started = time.perf_counter()
    try:
        while True:
            batch_ptr = fetch(stream)
            if not batch_ptr:
                break
            batch = batch_ptr.contents
            batches += 1
            if batch.num_inputs != 45_056 or batch.max_active_features != 32:
                raise AssertionError("C++ loader dimension/capacity drift")
            white = np.ctypeslib.as_array(batch.white, shape=(batch.size, 32)).copy()
            black = np.ctypeslib.as_array(batch.black, shape=(batch.size, 32)).copy()
            values_w = np.ctypeslib.as_array(batch.white_values, shape=(batch.size, 32)).copy()
            values_b = np.ctypeslib.as_array(batch.black_values, shape=(batch.size, 32)).copy()
            for index in range(batch.size):
                wanted = expected[row]
                actual_white = white[index][white[index] >= 0].tolist()
                actual_black = black[index][black[index] >= 0].tolist()
                if actual_white != wanted["whiteFeatures"] or actual_black != wanted["blackFeatures"]:
                    raise AssertionError(f"C++/Python feature mismatch at corpus row {row}")
                if not np.all(values_w[index][: len(actual_white)] == 1.0) or not np.all(values_b[index][: len(actual_black)] == 1.0):
                    raise AssertionError(f"C++ sparse values differ from one at row {row}")
                row += 1
            total_white += batch.num_active_white_features
            total_black += batch.num_active_black_features
            destroy_batch(batch_ptr)
    finally:
        destroy_stream(stream)
    elapsed = time.perf_counter() - started
    if row != len(expected):
        raise AssertionError(f"C++ loader returned {row} rows, expected {len(expected)}")
    return {
        "rows": row,
        "batches": batches,
        "elapsedSeconds": elapsed,
        "recordsPerSecond": row / elapsed,
        "whiteActiveRows": total_white,
        "blackActiveRows": total_black,
        "parity": "exact",
    }


def qualify_legacy_collapsed(dll_path: Path, dataset: Path, custody_manifest: Path) -> dict:
    custody = json.loads(custody_manifest.read_text(encoding="utf-8"))
    expected_bytes = custody["dataset"]["bytes"]
    if dataset.stat().st_size != expected_bytes:
        raise AssertionError("Legacy auxiliary dataset size differs from its custody manifest")
    prepare_windows_dll_search(dll_path)
    library = ctypes.CDLL(str(dll_path.resolve()))
    pointer = ctypes.POINTER(SparseBatch)
    create = library.create_sparse_batch_stream
    create.restype = ctypes.c_void_p
    create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_bool, ctypes.c_bool, ctypes.c_int]
    fetch = library.fetch_next_sparse_batch
    fetch.restype = pointer
    fetch.argtypes = [ctypes.c_void_p]
    destroy_batch = library.destroy_sparse_batch
    destroy_batch.argtypes = [pointer]
    destroy_stream = library.destroy_sparse_batch_stream
    destroy_stream.argtypes = [ctypes.c_void_p]
    stream = create(
        b"AliceHalfKAv2_hm_Rel-v1@legacy-collapsed",
        1,
        str(dataset.resolve()).encode("ascii"),
        512,
        False,
        False,
        0,
    )
    if not stream:
        raise RuntimeError("C++ loader rejected the custody-sealed legacy dataset")
    rows = 0
    started = time.perf_counter()
    try:
        for _ in range(4):
            batch_ptr = fetch(stream)
            if not batch_ptr:
                break
            batch = batch_ptr.contents
            if batch.num_inputs != 45_056 or batch.max_active_features != 64:
                raise AssertionError("Legacy-collapsed loader dimension/capacity drift")
            indices = np.ctypeslib.as_array(batch.white, shape=(batch.size, 64)).copy()
            values = np.ctypeslib.as_array(batch.white_values, shape=(batch.size, 64)).copy()
            for row in range(batch.size):
                active = indices[row] >= 0
                active_indices = indices[row][active]
                active_values = values[row][active]
                if len(active_indices) % 2 or not np.all(active_values == 0.5):
                    raise AssertionError("Legacy-collapsed sparse weights are not paired 0.5 values")
                relations = {}
                for feature in active_indices.tolist():
                    bucket, local = divmod(feature, 1_408)
                    relation, within = divmod(local, 704)
                    relations.setdefault((bucket, within), set()).add(relation)
                if any(pair != {0, 1} for pair in relations.values()):
                    raise AssertionError("Legacy-collapsed SAME/OTHER rows are not paired")
            rows += batch.size
            destroy_batch(batch_ptr)
    finally:
        destroy_stream(stream)
    elapsed = time.perf_counter() - started
    if rows == 0:
        raise AssertionError("Legacy-collapsed loader returned no rows")
    return {
        "mode": "board-invariant-auxiliary-only",
        "dataset": str(dataset.resolve()),
        "datasetBytes": dataset.stat().st_size,
        "datasetSha256": custody["dataset"]["sha256"],
        "physicalRecords": custody["dataset"]["physicalRecords"],
        "eligibleRecords": custody["dataset"]["apparentNonzeroRecords"],
        "excludedTrailingZeroRecords": custody["dataset"]["trailingAllZeroRecords"],
        "smokeRows": rows,
        "elapsedSeconds": elapsed,
        "recordsPerSecond": rows / elapsed,
        "sameOtherValuePerRow": 0.5,
        "relationWeightsMustRemainTied": True,
        "nativeV2LabelsClaimed": False,
        "trainingPerformed": False,
    }


def native_engine_parity(engine: Path, entries: list[dict], count: int) -> dict:
    sample = entries[: min(count, len(entries))]
    commands: list[str] = []
    for entry in sample:
        commands.extend((f"position fen {entry['fen']}", "alice_native_trace"))
    commands.extend(("quit", ""))
    result = subprocess.run(
        [str(engine.resolve())],
        input="\n".join(commands),
        text=True,
        capture_output=True,
        encoding="ascii",
        check=False,
        timeout=180,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stdout[-2000:] + result.stderr[-2000:])
    prefix = "alice_native_trace "
    traces = [json.loads(line[len(prefix) :]) for line in result.stdout.splitlines() if line.startswith(prefix)]
    if len(traces) != len(sample):
        raise AssertionError(f"Native engine emitted {len(traces)} traces for {len(sample)} positions")
    for index, (entry, trace) in enumerate(zip(sample, traces)):
        perspectives = trace["perspectives"]
        white = [item["index"] for item in perspectives[0]["pieceFeatures"]]
        black = [item["index"] for item in perspectives[1]["pieceFeatures"]]
        if white != entry["whiteFeatures"] or black != entry["blackFeatures"]:
            raise AssertionError(f"Native engine/Python feature mismatch at sample {index}")
    return {
        "positions": len(sample),
        "parity": "exact",
        "engine": str(engine.resolve()),
        "engineBytes": engine.stat().st_size,
        "engineSha256": sha256(engine),
    }


def batch_tensors(entries: list[dict], device: torch.device):
    sample = entries[: min(128, len(entries))]
    white = torch.full((len(sample), 32), -1, dtype=torch.long, device=device)
    black = torch.full((len(sample), 32), -1, dtype=torch.long, device=device)
    white_values = torch.zeros((len(sample), 32), device=device)
    black_values = torch.zeros((len(sample), 32), device=device)
    us = torch.zeros((len(sample), 1), device=device)
    psqt = torch.empty(len(sample), dtype=torch.long, device=device)
    for row, entry in enumerate(sample):
        wf = entry["whiteFeatures"]
        bf = entry["blackFeatures"]
        white[row, : len(wf)] = torch.tensor(wf, device=device)
        black[row, : len(bf)] = torch.tensor(bf, device=device)
        white_values[row, : len(wf)] = 1.0
        black_values[row, : len(bf)] = 1.0
        us[row] = float(entry["fen"].split()[1] == "w")
        psqt[row] = entry["phaseStack"]
    return us, 1.0 - us, white, white_values, black, black_values, psqt, psqt


def cuda_smoke(entries: list[dict]) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the approved Alice v2 GPU smoke")
    device = torch.device("cuda")
    results: dict[str, dict] = {}
    inputs = batch_tensors(entries, device)
    for architecture in (S256, M512):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = CompactAliceV2NNUE(architecture).to(device).eval()
        with torch.no_grad():
            for _ in range(2):
                output = model(*inputs)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            iterations = 20
            for _ in range(iterations):
                output = model(*inputs)
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        if not torch.isfinite(output).all():
            raise AssertionError(f"{architecture.profile} produced non-finite CUDA output")
        results[architecture.profile] = {
            "batch": len(entries[:128]),
            "iterations": iterations,
            "elapsedSeconds": elapsed,
            "evaluationsPerSecond": iterations * len(entries[:128]) / elapsed,
            "peakAllocatedBytes": torch.cuda.max_memory_allocated(device),
            "finite": True,
        }
        del model, output
        torch.cuda.empty_cache()
    return {
        "cudaRuntime": torch.version.cuda,
        "device": torch.cuda.get_device_name(device),
        "profiles": results,
        "trainingPerformed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--loader", required=True, type=Path)
    parser.add_argument("--native-engine", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--legacy-dataset", required=True, type=Path)
    parser.add_argument("--legacy-custody-manifest", required=True, type=Path)
    parser.add_argument("--native-sample", type=int, default=64)
    args = parser.parse_args()

    entries = load_entries(args.corpus)
    if len(entries) < 1_000:
        raise ValueError("Qualification corpus must contain at least 1,000 positions")
    args.fixtures.mkdir(parents=True, exist_ok=True)
    exports: dict[str, dict] = {}
    for architecture, slug in ((S256, "s256"), (M512, "m512")):
        manifest_path = args.fixtures / f"alice-native-v2-{slug}-manifest.json"
        fixture_path = args.fixtures / f"alice-native-v2-{slug}-zero.nnue"
        write_manifest(manifest_path, architecture)
        exports[architecture.profile] = {
            "manifest": {
                "path": str(manifest_path.resolve()),
                "bytes": manifest_path.stat().st_size,
                "sha256": sha256(manifest_path),
            },
            "fixture": export_zero_fixture(fixture_path, architecture),
            "fixturePath": str(fixture_path.resolve()),
        }

    receipt = {
        "schema": "alice-v2-qualification-receipt-v1",
        "corpus": {
            "path": str(args.corpus.resolve()),
            "bytes": args.corpus.stat().st_size,
            "sha256": sha256(args.corpus),
            "positions": len(entries),
        },
        "recordFile": {
            "path": str(args.binary.resolve()),
            "bytes": args.binary.stat().st_size,
            "sha256": sha256(args.binary),
        },
        "loader": qualify_loader(args.loader, args.binary, entries),
        "loaderBinary": {
            "path": str(args.loader.resolve()),
            "bytes": args.loader.stat().st_size,
            "sha256": sha256(args.loader),
        },
        "legacyAuxiliaryAdapter": qualify_legacy_collapsed(
            args.loader, args.legacy_dataset, args.legacy_custody_manifest
        ),
        "nativeEngineParity": native_engine_parity(args.native_engine, entries, args.native_sample),
        "cuda": cuda_smoke(entries),
        "exports": exports,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_bytes(canonical_json(receipt) + b"\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
