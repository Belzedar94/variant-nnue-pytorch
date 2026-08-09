"""Deterministic run2rl-to-AliceNative-v2-M512 transfer bridge.

The legacy training records do not contain Alice board tags.  This bridge does
not invent them.  It transfers the trained, factorized HalfKAv2 checkpoint by
horizontal-symmetry coalescing and initializes SAME/OTHER rows identically.
Board relation can then be learned only from native v2 records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping

import torch

from alice_native_v1 import KING_BUCKETS, PIECE_SQUARE_DIMENSIONS
from alice_v2_model import CompactAliceV2NNUE
from alice_native_v2 import M512
from halfka_v2 import FactorizedFeatures, NUM_PLANES_REAL


BRIDGE_ID = "run2rl-halfkav2-to-alice-v2-m512-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def _canonical_json(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _normalize_state_dict(checkpoint: Mapping[str, object]) -> dict[str, torch.Tensor]:
    raw = checkpoint.get("state_dict", checkpoint)
    if not isinstance(raw, Mapping):
        raise ValueError("Checkpoint does not contain a state_dict mapping")
    state: dict[str, torch.Tensor] = {}
    for name, value in raw.items():
        if not isinstance(value, torch.Tensor):
            continue
        normalized = name
        for prefix in ("model.", "module."):
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]
        state[normalized] = value.detach().cpu()
    return state


def _coalesce_factorized_input(weight: torch.Tensor) -> torch.Tensor:
    feature = FactorizedFeatures()
    if tuple(weight.shape) != (feature.num_features, 520):
        raise ValueError(
            f"Expected factorized run2rl input weight {(feature.num_features, 520)}, "
            f"got {tuple(weight.shape)}"
        )
    virtual = torch.tensor(
        [feature.get_feature_factors(index)[1] for index in range(feature.num_real_features)],
        dtype=torch.long,
    )
    return weight[: feature.num_real_features] + weight[virtual]


def _remap_piece_rows(coalesced: torch.Tensor) -> torch.Tensor:
    if tuple(coalesced.shape) != (PIECE_SQUARE_DIMENSIONS, 520):
        raise ValueError("Coalesced legacy input has an unexpected shape")
    king_squares: list[list[int]] = [[] for _ in range(32)]
    for square, bucket in enumerate(KING_BUCKETS):
        king_squares[bucket].append(square)
    if any(len(squares) != 2 for squares in king_squares):
        raise AssertionError("Each horizontal king bucket must map exactly two squares")

    source_a = torch.empty((32, NUM_PLANES_REAL), dtype=torch.long)
    source_b = torch.empty((32, NUM_PLANES_REAL), dtype=torch.long)
    for bucket, squares in enumerate(king_squares):
        for canonical in range(NUM_PLANES_REAL):
            plane, oriented_square = divmod(canonical, 64)
            indices: list[int] = []
            for king_square in squares:
                mirror = 7 if king_square % 8 < 4 else 0
                raw_square = oriented_square ^ mirror
                indices.append(king_square * NUM_PLANES_REAL + plane * 64 + raw_square)
            source_a[bucket, canonical], source_b[bucket, canonical] = indices

    canonical = (coalesced[source_a] + coalesced[source_b]) * 0.5
    target = torch.empty((32, 2, NUM_PLANES_REAL, 520), dtype=coalesced.dtype)
    target[:, 0] = canonical
    target[:, 1] = canonical
    return target.reshape(PIECE_SQUARE_DIMENSIONS, 520)


def bridge_checkpoint(source: Path) -> tuple[dict[str, torch.Tensor], dict]:
    checkpoint = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    state = _normalize_state_dict(checkpoint)
    required = {
        "input.weight": (45_824, 520),
        "input.bias": (520,),
        "layer_stacks.l1.weight": (128, 1024),
        "layer_stacks.l1.bias": (128,),
        "layer_stacks.l1_fact.weight": (16, 1024),
        "layer_stacks.l2.weight": (256, 16),
        "layer_stacks.l2.bias": (256,),
        "layer_stacks.output.weight": (8, 32),
        "layer_stacks.output.bias": (8,),
    }
    for name, shape in required.items():
        if name not in state or tuple(state[name].shape) != shape:
            actual = None if name not in state else tuple(state[name].shape)
            raise ValueError(f"Legacy checkpoint tensor {name} expected {shape}, got {actual}")

    target_model = CompactAliceV2NNUE(M512)
    target = target_model.state_dict()
    target["input.weight"] = _remap_piece_rows(_coalesce_factorized_input(state["input.weight"]))
    target["input.bias"] = state["input.bias"].clone()
    for name in required:
        if name.startswith("layer_stacks."):
            target[name] = state[name].clone()
    target_model.load_state_dict(target, strict=True)

    reshaped = target["input.weight"].reshape(32, 2, NUM_PLANES_REAL, 520)
    relation_delta = torch.max(torch.abs(reshaped[:, 0] - reshaped[:, 1])).item()
    receipt = {
        "bridge": BRIDGE_ID,
        "sourceEpoch": checkpoint.get("epoch"),
        "sourceGlobalStep": checkpoint.get("global_step"),
        "sourceFeature": "HalfKAv2^",
        "sourceFeatureRows": 45_824,
        "sourceRealRows": 45_056,
        "targetArchitecture": M512.profile,
        "targetFeature": "AliceHalfKAv2_hm_Rel-v1",
        "targetFeatureRows": 45_056,
        "transformerWidth": 512,
        "sameOtherInitializationMaxAbs": relation_delta,
        "horizontalSourceSquaresPerBucket": 2,
        "boardTagsInvented": False,
        "trainingPerformed": False,
        "denseTensorsCopiedExactly": True,
    }
    if relation_delta != 0.0:
        raise AssertionError("The transfer initializer must be board-invariant")
    return dict(target), receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()

    state, receipt = bridge_checkpoint(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "alice-v2-transfer-checkpoint-v1",
            "architecture": M512.profile,
            "bridge": BRIDGE_ID,
            "state_dict": state,
        },
        args.output,
    )
    receipt.update(
        {
            "sourceCheckpoint": str(args.checkpoint.resolve()),
            "sourceCheckpointBytes": args.checkpoint.stat().st_size,
            "sourceCheckpointSha256": _sha256(args.checkpoint),
            "targetCheckpoint": str(args.output.resolve()),
            "targetCheckpointBytes": args.output.stat().st_size,
            "targetCheckpointSha256": _sha256(args.output),
        }
    )
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_bytes(_canonical_json(receipt) + b"\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
