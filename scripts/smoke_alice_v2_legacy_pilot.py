"""Run the sealed Alice V2 tied-legacy CUDA launch preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

import torch  # noqa: E402

import alice_v2_legacy_train as training  # noqa: E402


SCHEMA = "ALICE_V2_TIED_LEGACY_PREFLIGHT_V2"


def _tree_hash(prefix: str, value: object, digest: "hashlib._Hash") -> None:
    digest.update(prefix.encode("utf-8") + b"\0")
    if isinstance(value, torch.Tensor):
        training._tensor_hash(prefix, value, digest)
        return
    if isinstance(value, dict):
        digest.update(b"dict\0")
        for key in sorted(value, key=lambda item: str(item)):
            _tree_hash(f"{prefix}.{key}", value[key], digest)
        return
    if isinstance(value, (list, tuple)):
        digest.update(type(value).__name__.encode("ascii") + b"\0")
        for index, item in enumerate(value):
            _tree_hash(f"{prefix}[{index}]", item, digest)
        return
    digest.update(
        json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
        + b"\0"
    )


def _object_sha256(prefix: str, value: object) -> str:
    digest = hashlib.sha256()
    _tree_hash(prefix, value, digest)
    return digest.hexdigest().upper()


def _gradient_sha256(model: torch.nn.Module) -> str:
    gradients = {
        name: parameter.grad.detach()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    return _object_sha256("gradients", gradients)


def _one_update(args: argparse.Namespace, device: torch.device) -> dict[str, object]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    bridge = training._load_bridge(args.bridge, args.bridge_sha256)
    model = training.TiedLegacyM512(bridge).to(device)
    optimizer = training._make_optimizer(model, args.learning_rate)
    provider = training._provider(
        args.train_role,
        args.physical_batch_size,
        device,
        training.LEGACY_FEATURE,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        free_before, total_memory = torch.cuda.mem_get_info(device)
    else:
        free_before = None
        total_memory = None

    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    try:
        for _ in range(args.accumulation_steps):
            batch = next(provider)
            us, them, wi, wv, bi, bv, outcome, score, psqt, phase = batch
            output = model(us, them, wi, wv, bi, bv, psqt, phase)
            composite, _, _, _ = training.legacy_loss_terms(
                output, outcome, score, args.lambda_value
            )
            loss = composite.sum() / (
                args.physical_batch_size * args.accumulation_steps
            )
            training._require(
                bool(torch.isfinite(loss).detach().cpu()),
                "preflight loss is non-finite",
            )
            loss.backward()
            losses.append(float(loss.detach().cpu()))
    finally:
        del provider

    gradient_norms = training._gradient_norms(model)
    training._require(
        all(value > 0.0 and math.isfinite(value) for value in gradient_norms.values()),
        "preflight gradients are zero or non-finite",
    )
    gradient_sha256 = _gradient_sha256(model)
    optimizer.step()
    training._clip_dense(model)
    training._require(
        training._all_finite(model, optimizer),
        "preflight model or optimizer is non-finite",
    )
    expanded = model.input.expanded_weight().reshape(
        training.RELATION_BUCKETS,
        2,
        training.RELATION_ROWS,
        -1,
    )
    training._require(
        bool(torch.equal(expanded[:, 0], expanded[:, 1])),
        "preflight broke the exact SAME/OTHER tie",
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        free_after, _ = torch.cuda.mem_get_info(device)
        training._require(
            peak_allocated <= args.max_peak_cuda_allocated_bytes,
            "preflight peak CUDA allocation exceeded its fail-closed cap",
        )
        training._require(
            peak_reserved <= int(total_memory * args.max_peak_cuda_reserved_fraction),
            "preflight peak CUDA reservation left insufficient device headroom",
        )
    else:
        peak_allocated = None
        peak_reserved = None
        free_after = None
    return {
        "losses": losses,
        "gradient_norms": gradient_norms,
        "gradient_sha256": gradient_sha256,
        "state_sha256": training.state_sha256(model),
        "optimizer_sha256": _object_sha256("optimizer", optimizer.state_dict()),
        "rng_sha256": _object_sha256("rng", training._rng_state(device)),
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        "cuda_total_memory_bytes": int(total_memory) if total_memory is not None else None,
        "cuda_free_before_bytes": int(free_before) if free_before is not None else None,
        "cuda_free_after_bytes": int(free_after) if free_after is not None else None,
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    training._require(
        args.max_peak_cuda_allocated_bytes > 0,
        "preflight CUDA allocation cap must be positive",
    )
    training._require(
        0.0 < args.max_peak_cuda_reserved_fraction <= 1.0,
        "preflight CUDA reservation fraction must be in (0, 1]",
    )
    training._require(args.loader.is_file(), "preflight loader is missing")
    training._require(
        training._sha256_file(args.loader) == args.loader_sha256.upper(),
        "preflight loader SHA-256 mismatch",
    )
    training._require(args.train_role.is_file(), "preflight train role is missing")
    training._require(
        training._sha256_file(args.train_role) == args.train_role_sha256.upper(),
        "preflight train-role SHA-256 mismatch",
    )
    os.environ["NNUE_TRAINING_DATA_LOADER"] = str(args.loader.resolve())
    loader = training._configure_loader()

    device = torch.device(args.device)
    if device.type == "cuda":
        training._require(torch.cuda.is_available(), "CUDA is unavailable")
    torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    started = time.time()
    first = _one_update(args, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    second = _one_update(args, device)
    training._require(
        first["state_sha256"] == second["state_sha256"],
        "two deterministic preflight updates produced different states",
    )
    training._require(
        first["losses"] == second["losses"],
        "two deterministic preflight updates produced different losses",
    )
    for field in ("gradient_sha256", "optimizer_sha256", "rng_sha256"):
        training._require(
            first[field] == second[field],
            f"two deterministic preflight updates produced different {field}",
        )
    receipt = {
        "schema": SCHEMA,
        "passed": True,
        "device": str(device),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_reduction_backend": training.CUDA_REDUCTION_BACKEND,
        "physical_batch_size": args.physical_batch_size,
        "accumulation_steps": args.accumulation_steps,
        "logical_batch_size": args.physical_batch_size * args.accumulation_steps,
        "lambda": args.lambda_value,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "max_peak_cuda_allocated_bytes": args.max_peak_cuda_allocated_bytes,
        "max_peak_cuda_reserved_fraction": args.max_peak_cuda_reserved_fraction,
        "loader": loader,
        "bridge": {
            "path": str(args.bridge.resolve()),
            "sha256": args.bridge_sha256.upper(),
        },
        "train_role": {
            "path": str(args.train_role.resolve()),
            "sha256": args.train_role_sha256.upper(),
        },
        "first": first,
        "second": second,
        "elapsed_seconds": time.time() - started,
        "claims": {
            "launch_preflight_only": True,
            "strength_eligible": False,
            "native_board_labels_used": False,
        },
    }
    training._atomic_bytes(args.output, training._canonical_json(receipt))
    return receipt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loader", required=True, type=Path)
    parser.add_argument("--loader-sha256", required=True)
    parser.add_argument("--bridge", required=True, type=Path)
    parser.add_argument("--bridge-sha256", required=True)
    parser.add_argument("--train-role", required=True, type=Path)
    parser.add_argument("--train-role-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--physical-batch-size", type=int, default=4096)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--lambda", type=float, default=training.DEFAULT_LAMBDA, dest="lambda_value")
    parser.add_argument("--learning-rate", type=float, default=training.DEFAULT_LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=2_703_024_642)
    parser.add_argument("--max-peak-cuda-allocated-bytes", type=int, default=2_147_483_648)
    parser.add_argument("--max-peak-cuda-reserved-fraction", type=float, default=0.80)
    return parser.parse_args()


def main() -> int:
    receipt = run(parse_args())
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, training.TrainingError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
