"""Validate the fused compact White/Black reduction against the CPU reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

import torch  # noqa: E402

import alice_v2_legacy_train as training  # noqa: E402


SCHEMA = "ALICE_V2_TIED_PAIR_PARITY_V2"


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii") + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest().upper()


def _view_inputs(
    generator: torch.Generator,
    batch_size: int,
    active_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid_width = active_width * 3 // 4
    buckets = torch.randint(
        training.RELATION_BUCKETS,
        (batch_size, valid_width),
        generator=generator,
        dtype=torch.int32,
    )
    rows = torch.randint(
        training.RELATION_ROWS,
        (batch_size, valid_width),
        generator=generator,
        dtype=torch.int32,
    )
    relations = torch.randint(2, (batch_size, valid_width), generator=generator, dtype=torch.int32)
    indices = (
        buckets * training.EXPANDED_ROWS_PER_BUCKET
        + relations * training.RELATION_ROWS
        + rows
    )
    # The first two features deliberately alias the same tied row.
    indices[:, 1] = indices[:, 0] + torch.where(
        relations[:, 0] == 0,
        torch.full((batch_size,), training.RELATION_ROWS, dtype=torch.int32),
        torch.full((batch_size,), -training.RELATION_ROWS, dtype=torch.int32),
    )
    padding = torch.full((batch_size, active_width - valid_width), -1, dtype=torch.int32)
    indices = torch.cat((indices, padding), dim=1).contiguous()
    values = torch.rand((batch_size, active_width), generator=generator, dtype=torch.float32)
    values[:, valid_width:] = 0.0
    return indices, values.contiguous()


def _inputs(
    seed: int,
    batch_size: int,
    active_width: int,
    fixture: str,
) -> tuple[torch.Tensor, ...]:
    training._require(active_width >= 4, "active width must leave room for relation pairs")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    white_indices, white_values = _view_inputs(generator, batch_size, active_width)
    black_indices, black_values = _view_inputs(generator, batch_size, active_width)
    white_upstream = torch.randn(
        (batch_size, training.TRANSFORMER_COLUMNS),
        generator=generator,
        dtype=torch.float32,
    )
    black_upstream = torch.randn(
        (batch_size, training.TRANSFORMER_COLUMNS),
        generator=generator,
        dtype=torch.float32,
    )
    if fixture == "hot-row":
        aliases = torch.where(
            torch.arange(active_width, dtype=torch.int32) % 2 == 0,
            torch.zeros(active_width, dtype=torch.int32),
            torch.full((active_width,), training.RELATION_ROWS, dtype=torch.int32),
        )
        for indices in (white_indices, black_indices):
            valid = indices != -1
            indices.copy_(torch.where(valid, aliases.expand_as(indices), indices))
        white_upstream[1::2].neg_()
        black_upstream[::2].neg_()
    return (
        white_indices,
        white_values,
        black_indices,
        black_values,
        white_upstream.contiguous(),
        black_upstream.contiguous(),
    )


def _module(seed: int, device: torch.device) -> training.TiedSparseFeatureTransformer:
    torch.manual_seed(seed)
    module = training.TiedSparseFeatureTransformer()
    with torch.no_grad():
        module.weight.uniform_(-0.01, 0.01)
        module.bias.uniform_(-0.01, 0.01)
    return module.to(device)


def _cuda_pass(
    state: dict[str, torch.Tensor],
    white_indices: torch.Tensor,
    white_values: torch.Tensor,
    black_indices: torch.Tensor,
    black_values: torch.Tensor,
    white_upstream: torch.Tensor,
    black_upstream: torch.Tensor,
    device: torch.device,
) -> dict[str, object]:
    module = training.TiedSparseFeatureTransformer().to(device)
    module.load_state_dict(state, strict=True)
    module.zero_grad(set_to_none=True)
    white_output, black_output = module.forward_pair(
        white_indices.to(device),
        white_values.to(device),
        black_indices.to(device),
        black_values.to(device),
    )
    torch.autograd.backward(
        (white_output, black_output),
        (white_upstream.to(device), black_upstream.to(device)),
    )
    torch.cuda.synchronize(device)
    training._require(module.weight.grad is not None, "compact CUDA weight gradient is missing")
    training._require(module.bias.grad is not None, "compact CUDA bias gradient is missing")
    return {
        "white_output": white_output.detach().cpu(),
        "black_output": black_output.detach().cpu(),
        "weight_grad": module.weight.grad.detach().cpu(),
        "bias_grad": module.bias.grad.detach().cpu(),
    }


def _error(reference: torch.Tensor, actual: torch.Tensor) -> dict[str, float]:
    difference = (reference - actual).abs()
    return {
        "maximum_absolute": float(difference.max()),
        "mean_absolute": float(difference.mean()),
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    training._require(torch.cuda.is_available(), "CUDA is unavailable")
    device = torch.device("cuda")
    torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    (
        white_indices,
        white_values,
        black_indices,
        black_values,
        white_upstream,
        black_upstream,
    ) = _inputs(args.seed, args.batch_size, args.active_width, args.fixture)
    reference = _module(args.seed + 1, torch.device("cpu"))
    state = {name: value.detach().cpu().clone() for name, value in reference.state_dict().items()}
    reference.zero_grad(set_to_none=True)
    white_reference = reference.reference_forward(white_indices, white_values)
    white_reference.backward(white_upstream)
    training._require(reference.weight.grad is not None, "white reference weight gradient is missing")
    training._require(reference.bias.grad is not None, "white reference bias gradient is missing")
    white_weight_grad = reference.weight.grad.detach().clone()
    white_bias_grad = reference.bias.grad.detach().clone()
    reference.zero_grad(set_to_none=True)
    black_reference = reference.reference_forward(black_indices, black_values)
    black_reference.backward(black_upstream)
    training._require(reference.weight.grad is not None, "black reference weight gradient is missing")
    training._require(reference.bias.grad is not None, "black reference bias gradient is missing")
    reference_weight_grad = white_weight_grad + reference.weight.grad.detach()
    reference_bias_grad = white_bias_grad + reference.bias.grad.detach()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    first = _cuda_pass(
        state,
        white_indices,
        white_values,
        black_indices,
        black_values,
        white_upstream,
        black_upstream,
        device,
    )
    second = _cuda_pass(
        state,
        white_indices,
        white_values,
        black_indices,
        black_values,
        white_upstream,
        black_upstream,
        device,
    )
    non_default_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(non_default_stream):
        streamed = _cuda_pass(
            state,
            white_indices,
            white_values,
            black_indices,
            black_values,
            white_upstream,
            black_upstream,
            device,
        )
    non_default_stream.synchronize()
    elapsed = time.time() - started

    reference_tensors = {
        "white_output": white_reference.detach(),
        "black_output": black_reference.detach(),
        "weight_grad": reference_weight_grad,
        "bias_grad": reference_bias_grad,
    }
    parity = {name: _error(reference_tensors[name], first[name]) for name in reference_tensors}
    deterministic = {
        name: {
            "first_sha256": _tensor_sha256(first[name]),
            "second_sha256": _tensor_sha256(second[name]),
            "non_default_stream_sha256": _tensor_sha256(streamed[name]),
            "exact": bool(torch.equal(first[name], second[name])),
            "non_default_stream_exact": bool(torch.equal(first[name], streamed[name])),
        }
        for name in first
    }
    training._require(
        all(value["maximum_absolute"] <= args.max_absolute_error for value in parity.values()),
        "fused tied CUDA reduction exceeded the reference error gate",
    )
    training._require(
        all(value["exact"] for value in deterministic.values()),
        "two fused tied CUDA reductions were not bitwise deterministic",
    )
    training._require(
        all(value["non_default_stream_exact"] for value in deterministic.values()),
        "fused tied CUDA reduction changed on a non-default stream",
    )
    peak = int(torch.cuda.max_memory_allocated(device))
    training._require(peak <= args.max_peak_cuda_bytes, "fused tied CUDA parity exceeded its VRAM gate")
    receipt = {
        "schema": SCHEMA,
        "passed": True,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "active_width": args.active_width,
        "fixture": args.fixture,
        "views": 2,
        "columns": training.TRANSFORMER_COLUMNS,
        "cuda_reduction_backend": training.CUDA_REDUCTION_BACKEND,
        "max_absolute_error_gate": args.max_absolute_error,
        "parity": parity,
        "deterministic": deterministic,
        "peak_cuda_allocated_bytes": peak,
        "max_peak_cuda_bytes": args.max_peak_cuda_bytes,
        "elapsed_seconds": elapsed,
        "torch": torch.__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "claims": {
            "operation_parity_only": True,
            "strength_eligible": False,
            "native_board_labels_used": False,
        },
    }
    training._atomic_bytes(args.output, training._canonical_json(receipt))
    return receipt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2_703_024_642)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--active-width", type=int, default=64)
    parser.add_argument("--fixture", choices=("random", "hot-row"), default="random")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--max-absolute-error", type=float, default=1e-5)
    parser.add_argument("--max-peak-cuda-bytes", type=int, default=1_073_741_824)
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
