"""Deterministic tied-relation legacy recovery for Alice NNUE V2 M512.

This entry point intentionally trains only the board-invariant subspace of
``AliceHalfKAv2_hm_Rel-v1``.  Legacy PackedSfenValue records contain no Alice
board tag, so SAME and OTHER share one trainable tensor.  A standard 45,056-row
state is produced only for receipts/export; the optimizer never sees duplicated
relation parameters or duplicated optimizer moments.

The output is an initialization checkpoint for later native-Alice fine-tuning.
It is not a strength-eligible network.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from typing import Any, Iterable, Iterator, Mapping, Sequence

# Required for deterministic CUDA GEMM before the first cuBLAS handle exists.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import Tensor, nn

from alice_native_v1 import PIECE_SQUARE_DIMENSIONS
from alice_native_v2 import M512
from alice_v2_model import CompactLayerStacks
import ranger


SCHEMA = "ALICE_V2_TIED_LEGACY_RECOVERY_V1"
CHECKPOINT_SCHEMA = "ALICE_V2_TIED_LEGACY_CHECKPOINT_V1"
ROLE_SCHEMA = "ALICE_V2_LEGACY_PILOT_ROLES_V1"
FEATURE = "AliceHalfKAv2_hm_Rel-v1"
LEGACY_FEATURE = FEATURE + "@legacy-collapsed"
BRIDGE_FORMAT = "alice-v2-transfer-checkpoint-v1"
ARCHITECTURE = M512.profile

RELATION_BUCKETS = 32
RELATION_ROWS = 704
EXPANDED_ROWS_PER_BUCKET = 2 * RELATION_ROWS
TIED_ROWS = RELATION_BUCKETS * RELATION_ROWS
TRANSFORMER_COLUMNS = M512.transformer_width + M512.psqt_buckets
CUDA_REDUCTION_BACKEND = "ALICE_V2_TIED_DETERMINISTIC_SORT_ROW_V1"

NNUE_TO_SCORE = 600.0
SCORE_INPUT_SCALE = 410.0
SCORE_OUTPUT_SCALE = 361.0
DEFAULT_LAMBDA = 0.9
DEFAULT_LEARNING_RATE = 0.0008771917096673216


class TrainingError(RuntimeError):
    """Raised when a launch or training invariant fails closed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TrainingError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().upper()


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as target:
        target.write(payload)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def _atomic_torch_save(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as target:
        torch.save(payload, target)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def _tensor_hash(name: str, tensor: Tensor, digest: "hashlib._Hash") -> None:
    value = tensor.detach().cpu().contiguous()
    digest.update(name.encode("utf-8") + b"\0")
    digest.update(str(value.dtype).encode("ascii") + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(value.numpy().tobytes(order="C"))


def state_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        _tensor_hash(name, tensor, digest)
    return digest.hexdigest().upper()


class TiedSparseFeatureTransformer(nn.Module):
    """One trainable mean row for each unavailable SAME/OTHER pair."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(TIED_ROWS, TRANSFORMER_COLUMNS))
        self.bias = nn.Parameter(torch.empty(TRANSFORMER_COLUMNS))

    @classmethod
    def from_expanded(cls, weight: Tensor, bias: Tensor) -> "TiedSparseFeatureTransformer":
        _require(
            tuple(weight.shape) == (PIECE_SQUARE_DIMENSIONS, TRANSFORMER_COLUMNS),
            "bridge input weight shape does not match M512",
        )
        _require(tuple(bias.shape) == (TRANSFORMER_COLUMNS,), "bridge input bias shape drift")
        relation = weight.reshape(
            RELATION_BUCKETS, 2, RELATION_ROWS, TRANSFORMER_COLUMNS
        )
        _require(
            bool(torch.equal(relation[:, 0], relation[:, 1])),
            "bridge SAME/OTHER rows are not exactly tied",
        )
        module = cls()
        with torch.no_grad():
            module.weight.copy_(relation[:, 0].reshape(TIED_ROWS, TRANSFORMER_COLUMNS))
            module.bias.copy_(bias)
        return module

    def expanded_weight(self) -> Tensor:
        return (
            self.weight.reshape(RELATION_BUCKETS, 1, RELATION_ROWS, TRANSFORMER_COLUMNS)
            .expand(-1, 2, -1, -1)
            .reshape(PIECE_SQUARE_DIMENSIONS, TRANSFORMER_COLUMNS)
            .clone()
        )

    @staticmethod
    def canonical_indices(indices: Tensor) -> Tensor:
        """Map expanded SAME/OTHER rows to the single tied parameter row."""
        _require(indices.ndim == 2, "legacy sparse indices must be a 2D tensor")
        _require(
            indices.dtype in (torch.int32, torch.int64),
            "legacy sparse indices must be int32 or int64",
        )
        valid = indices != -1
        padding_seen = torch.cumsum((~valid).to(torch.int32), dim=1) > 0
        index_contract = (
            ((indices == -1) | ((indices >= 0) & (indices < PIECE_SQUARE_DIMENSIONS))).all()
            & (~(valid & padding_seen)).all()
        )
        _require(
            bool(index_contract.detach().cpu()),
            "legacy sparse indices are out of range or padding is not suffix-only",
        )
        safe = torch.where(valid, indices, torch.zeros_like(indices))
        bucket = torch.div(safe, EXPANDED_ROWS_PER_BUCKET, rounding_mode="floor")
        canonical = torch.remainder(safe, RELATION_ROWS)
        tied = bucket * RELATION_ROWS + canonical
        return torch.where(valid, tied, torch.full_like(tied, -1))

    def _validate_view(self, indices: Tensor, values: Tensor, label: str) -> None:
        _require(
            indices.ndim == 2 and values.shape == indices.shape,
            f"{label} sparse indices and values must be equal 2D tensors",
        )
        _require(indices.device == values.device, f"{label} sparse tensors changed device")
        _require(indices.device == self.weight.device, f"{label} sparse inputs changed device")
        _require(values.dtype == torch.float32, f"{label} sparse values must be float32")
        _require(indices.is_contiguous(), f"{label} sparse indices must be contiguous")
        _require(values.is_contiguous(), f"{label} sparse values must be contiguous")
        _require(
            bool(torch.isfinite(values).all().detach().cpu()),
            f"{label} sparse values are non-finite",
        )

    def reference_forward(self, indices: Tensor, values: Tensor) -> Tensor:
        """Small-batch reference used by CPU tests and CUDA parity checks."""
        self._validate_view(indices, values, "legacy")
        tied = self.canonical_indices(indices)
        valid = tied >= 0
        safe = tied.clamp(min=0).long()
        weighted = self.weight[safe] * values.unsqueeze(-1)
        weighted = weighted * valid.unsqueeze(-1)
        return weighted.sum(dim=1) + self.bias

    def reference_forward_pair(
        self,
        white_indices: Tensor,
        white_values: Tensor,
        black_indices: Tensor,
        black_values: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """CPU oracle for the fused production White/Black contract."""

        self._validate_view(white_indices, white_values, "white")
        self._validate_view(black_indices, black_values, "black")
        _require(white_indices.shape == black_indices.shape, "sparse view shapes differ")
        return (
            self.reference_forward(white_indices, white_values),
            self.reference_forward(black_indices, black_values),
        )

    def forward_pair(
        self,
        white_indices: Tensor,
        white_values: Tensor,
        black_indices: Tensor,
        black_values: Tensor,
    ) -> tuple[Tensor, Tensor]:
        self._validate_view(white_indices, white_values, "white")
        self._validate_view(black_indices, black_values, "black")
        _require(white_indices.shape == black_indices.shape, "sparse view shapes differ")
        if not white_indices.is_cuda:
            return self.reference_forward_pair(
                white_indices,
                white_values,
                black_indices,
                black_values,
            )

        from alice_v2_tied_feature_transformer_cuda import BACKEND_ID, tied_pair_transform

        _require(BACKEND_ID == CUDA_REDUCTION_BACKEND, "Alice CUDA backend identity drift")
        white_tied = self.canonical_indices(white_indices).to(dtype=torch.int32).contiguous()
        black_tied = self.canonical_indices(black_indices).to(dtype=torch.int32).contiguous()
        return tied_pair_transform(
            white_tied,
            white_values,
            black_tied,
            black_values,
            self.weight,
            self.bias,
        )

    def forward(self, indices: Tensor, values: Tensor) -> Tensor:
        self._validate_view(indices, values, "legacy")
        if not indices.is_cuda:
            return self.reference_forward(indices, values)

        from alice_v2_tied_feature_transformer_cuda import BACKEND_ID, tied_pair_transform

        _require(BACKEND_ID == CUDA_REDUCTION_BACKEND, "Alice CUDA backend identity drift")
        tied = self.canonical_indices(indices).to(dtype=torch.int32).contiguous()
        padding = torch.full_like(tied, -1)
        zero_values = torch.zeros_like(values)
        output, _ = tied_pair_transform(
            tied,
            values,
            padding,
            zero_values,
            self.weight,
            self.bias,
        )
        return output


class TiedLegacyM512(nn.Module):
    """M512 evaluated in the exact board-invariant tied subspace."""

    def __init__(self, bridge_state: Mapping[str, Tensor]) -> None:
        super().__init__()
        self.input = TiedSparseFeatureTransformer.from_expanded(
            bridge_state["input.weight"], bridge_state["input.bias"]
        )
        self.layer_stacks = CompactLayerStacks(M512)
        dense = {
            name.removeprefix("layer_stacks."): value
            for name, value in bridge_state.items()
            if name.startswith("layer_stacks.")
        }
        self.layer_stacks.load_state_dict(dense, strict=True)

    def expanded_state_dict(self) -> dict[str, Tensor]:
        state = {
            "input.weight": self.input.expanded_weight().detach().cpu(),
            "input.bias": self.input.bias.detach().cpu().clone(),
        }
        for name, value in self.layer_stacks.state_dict().items():
            state["layer_stacks." + name] = value.detach().cpu().clone()
        return state

    def forward(
        self,
        us: Tensor,
        them: Tensor,
        white_indices: Tensor,
        white_values: Tensor,
        black_indices: Tensor,
        black_values: Tensor,
        psqt_indices: Tensor,
        layer_stack_indices: Tensor,
    ) -> Tensor:
        white, black = self.input.forward_pair(
            white_indices,
            white_values,
            black_indices,
            black_values,
        )
        width = M512.transformer_width
        white_ft, white_psqt = torch.split(white, [width, M512.psqt_buckets], dim=1)
        black_ft, black_psqt = torch.split(black, [width, M512.psqt_buckets], dim=1)
        dense = us * torch.cat((white_ft, black_ft), dim=1)
        dense += them * torch.cat((black_ft, white_ft), dim=1)
        dense = torch.clamp(dense, 0.0, 1.0)
        psqt = psqt_indices.flatten().long()
        stack = layer_stack_indices.flatten().long()
        white_term = white_psqt.gather(1, psqt[:, None])
        black_term = black_psqt.gather(1, psqt[:, None])
        return self.layer_stacks(dense, stack) + (white_term - black_term) * (us - 0.5)


def legacy_loss_terms(output: Tensor, outcome: Tensor, score: Tensor, lambda_value: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Authenticated historical run2rl scalar loss and transforms."""

    prediction = torch.sigmoid(output * NNUE_TO_SCORE / SCORE_OUTPUT_SCALE)
    teacher = torch.sigmoid(score / SCORE_INPUT_SCALE)
    score_error = (teacher - prediction).square()
    result_error = (prediction - outcome).square()
    composite = lambda_value * score_error + (1.0 - lambda_value) * result_error
    return composite, score_error, result_error, prediction


@dataclass
class Metrics:
    samples: int = 0
    composite_sum: float = 0.0
    score_sum: float = 0.0
    result_sum: float = 0.0
    prediction_sum: float = 0.0
    prediction_square_sum: float = 0.0
    stm_samples: list[int] = field(default_factory=lambda: [0, 0])
    stm_prediction_sum: list[float] = field(default_factory=lambda: [0.0, 0.0])
    phase_samples: list[int] = field(default_factory=lambda: [0] * 8)
    phase_prediction_sum: list[float] = field(default_factory=lambda: [0.0] * 8)

    def update(
        self,
        composite: Tensor,
        score_error: Tensor,
        result_error: Tensor,
        prediction: Tensor,
        us: Tensor,
        phase: Tensor,
    ) -> None:
        count = int(composite.numel())
        self.samples += count
        self.composite_sum += float(composite.sum(dtype=torch.float64).detach().cpu())
        self.score_sum += float(score_error.sum(dtype=torch.float64).detach().cpu())
        self.result_sum += float(result_error.sum(dtype=torch.float64).detach().cpu())
        self.prediction_sum += float(prediction.sum(dtype=torch.float64).detach().cpu())
        self.prediction_square_sum += float(
            prediction.square().sum(dtype=torch.float64).detach().cpu()
        )
        stm = us.flatten().long()
        flat_prediction = prediction.flatten()
        flat_phase = phase.flatten().long()
        for index in (0, 1):
            mask = stm == index
            amount = int(mask.sum().detach().cpu())
            self.stm_samples[index] += amount
            if amount:
                self.stm_prediction_sum[index] += float(
                    flat_prediction[mask].sum(dtype=torch.float64).detach().cpu()
                )
        for index in range(8):
            mask = flat_phase == index
            amount = int(mask.sum().detach().cpu())
            self.phase_samples[index] += amount
            if amount:
                self.phase_prediction_sum[index] += float(
                    flat_prediction[mask].sum(dtype=torch.float64).detach().cpu()
                )

    def receipt(self) -> dict[str, object]:
        _require(self.samples > 0, "metric accumulator is empty")
        mean = self.prediction_sum / self.samples
        variance = max(0.0, self.prediction_square_sum / self.samples - mean * mean)
        return {
            "samples": self.samples,
            "composite_loss": self.composite_sum / self.samples,
            "score_mse": self.score_sum / self.samples,
            "result_mse": self.result_sum / self.samples,
            "prediction_mean": mean,
            "prediction_stddev": math.sqrt(variance),
            "stm_prediction_mean": [
                self.stm_prediction_sum[index] / self.stm_samples[index]
                if self.stm_samples[index]
                else None
                for index in (0, 1)
            ],
            "phase_prediction_mean": [
                self.phase_prediction_sum[index] / self.phase_samples[index]
                if self.phase_samples[index]
                else None
                for index in range(8)
            ],
            "phase_samples": list(self.phase_samples),
        }


def _configure_loader() -> dict[str, object]:
    root = Path(__file__).resolve().parent
    configured = os.environ.get("NNUE_TRAINING_DATA_LOADER")
    candidates = [Path(configured)] if configured else []
    candidates.extend(
        (
            root / ".scratch" / "alice-v2" / "training_data_loader.dll",
            root / "training_data_loader.dll",
            root / "build" / "training_data_loader.dll",
        )
    )
    loader = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
    _require(loader is not None, "Alice v2 training_data_loader.dll was not found")
    os.environ["NNUE_TRAINING_DATA_LOADER"] = str(loader)

    runtime: Path | None = None
    runtime_hash: str | None = None
    if os.name == "nt":
        configured_runtime = os.environ.get("ALICE_V2_MINGW_RUNTIME")
        runtime_candidates = [Path(configured_runtime)] if configured_runtime else []
        runtime_candidates.extend((Path(r"C:\msys64\mingw64\bin"), Path(r"C:\tools\msys64\mingw64\bin")))
        runtime_candidates.extend(
            Path(part) for part in os.environ.get("PATH", "").split(os.pathsep) if part
        )
        for candidate in runtime_candidates:
            dependency = candidate / "libwinpthread-1.dll"
            if dependency.is_file():
                runtime = candidate.resolve()
                runtime_hash = _sha256_file(dependency)
                break
        _require(runtime is not None, "libwinpthread-1.dll for the Alice v2 loader was not found")
        current_path = os.environ.get("PATH", "")
        path_parts = [part for part in current_path.split(os.pathsep) if part]
        if str(runtime).lower() not in {str(Path(part).resolve()).lower() for part in path_parts}:
            os.environ["PATH"] = str(runtime) + os.pathsep + current_path
        os.environ["ALICE_V2_MINGW_RUNTIME"] = str(runtime)

    return {
        "path": str(loader),
        "bytes": loader.stat().st_size,
        "sha256": _sha256_file(loader),
        "runtime_directory": str(runtime) if runtime is not None else None,
        "libwinpthread_sha256": runtime_hash,
    }


def _provider(
    path: Path,
    batch_size: int,
    device: torch.device,
    feature: str = LEGACY_FEATURE,
    *,
    cyclic: bool = False,
):
    _configure_loader()
    import nnue_dataset

    return nnue_dataset.SparseBatchProvider(
        feature,
        str(path),
        batch_size,
        cyclic=cyclic,
        num_workers=1,
        filtered=False,
        random_fen_skipping=0,
        device=str(device),
    )


def _training_provider(
    path: Path, batch_size: int, device: torch.device, feature: str = LEGACY_FEATURE
):
    # The sealed loop consumes exactly the role budget.  Keeping the native
    # prefetch stream cyclic prevents its worker from entering the parallel
    # reader's EOF teardown while Python still owns the stream.  No repeated
    # record reaches the model because the loop count is fixed independently.
    return _provider(path, batch_size, device, feature, cyclic=True)


def _slice_batch(batch: tuple[Tensor, ...], count: int) -> tuple[Tensor, ...]:
    return tuple(value[:count] for value in batch)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    path: Path,
    feature: str,
    batch_size: int,
    device: torch.device,
    lambda_value: float,
    max_records: int | None = None,
) -> dict[str, object]:
    model.eval()
    metrics = Metrics()
    provider = _provider(path, batch_size, device, feature)
    try:
        while max_records is None or metrics.samples < max_records:
            try:
                batch = next(provider)
            except StopIteration:
                break
            if max_records is not None:
                remaining = max_records - metrics.samples
                if remaining < batch[0].shape[0]:
                    batch = _slice_batch(batch, remaining)
            us, them, wi, wv, bi, bv, outcome, score, psqt, phase = batch
            output = model(us, them, wi, wv, bi, bv, psqt, phase)
            composite, score_error, result_error, prediction = legacy_loss_terms(
                output, outcome, score, lambda_value
            )
            _require(bool(torch.isfinite(composite).all().detach().cpu()), "evaluation is non-finite")
            metrics.update(composite, score_error, result_error, prediction, us, phase)
    finally:
        del provider
    return metrics.receipt()


def _load_plain_checkpoint(path: Path, expected_sha256: str) -> Mapping[str, object]:
    _require(path.is_file(), f"checkpoint does not exist: {path}")
    actual = _sha256_file(path)
    _require(actual == expected_sha256.upper(), f"checkpoint SHA-256 mismatch: {path}")
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    _require(isinstance(payload, Mapping), "checkpoint is not a mapping")
    return payload


def _load_bridge(path: Path, expected_sha256: str) -> Mapping[str, Tensor]:
    payload = _load_plain_checkpoint(path, expected_sha256)
    _require(payload.get("format") == BRIDGE_FORMAT, "unexpected bridge checkpoint format")
    _require(payload.get("architecture") == ARCHITECTURE, "bridge architecture mismatch")
    state = payload.get("state_dict")
    _require(isinstance(state, Mapping), "bridge state_dict is missing")
    _require(
        set(state) == {
            "input.weight",
            "input.bias",
            "layer_stacks.l1.weight",
            "layer_stacks.l1.bias",
            "layer_stacks.l1_fact.weight",
            "layer_stacks.l2.weight",
            "layer_stacks.l2.bias",
            "layer_stacks.output.weight",
            "layer_stacks.output.bias",
        },
        "bridge tensor set is incomplete",
    )
    return {str(name): value.detach().cpu() for name, value in state.items()}


def _legacy_source_model(
    path: Path, expected_sha256: str, lambda_value: float, device: torch.device
) -> nn.Module:
    payload = _load_plain_checkpoint(path, expected_sha256)
    state = payload.get("state_dict")
    _require(isinstance(state, Mapping), "source checkpoint state_dict is missing")
    import features
    import model as legacy_model

    feature_set = features.get_feature_set_from_name("HalfKAv2^")
    model = legacy_model.NNUE(feature_set=feature_set, lambda_=lambda_value)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _make_optimizer(model: TiedLegacyM512, learning_rate: float):
    base = learning_rate
    groups = [
        {"params": list(model.input.parameters()), "lr": base, "gc_dim": 0},
        {"params": [model.layer_stacks.l1_fact.weight], "lr": base},
        {"params": [model.layer_stacks.l1.weight], "lr": base},
        {"params": [model.layer_stacks.l1.bias], "lr": base},
        {"params": [model.layer_stacks.l2.weight], "lr": base},
        {"params": [model.layer_stacks.l2.bias], "lr": base},
        {"params": [model.layer_stacks.output.weight], "lr": base / 10.0},
        {"params": [model.layer_stacks.output.bias], "lr": base / 10.0},
    ]
    return ranger.Ranger(
        groups,
        betas=(0.9, 0.999),
        eps=1.0e-7,
        gc_loc=False,
        use_gc=False,
    )


@torch.no_grad()
def _clip_dense(model: TiedLegacyM512) -> None:
    limit = 127.0 / 64.0
    factor = model.layer_stacks.l1_fact.weight.repeat(model.layer_stacks.count, 1)
    l1 = model.layer_stacks.l1.weight
    l1.copy_(torch.maximum(l1, torch.full_like(l1, -limit) - factor))
    l1.copy_(torch.minimum(l1, torch.full_like(l1, limit) - factor))
    model.layer_stacks.l2.weight.clamp_(-limit, limit)
    output_limit = 127.0 * 127.0 / 9600.0
    model.layer_stacks.output.weight.clamp_(-output_limit, output_limit)


def _all_finite(model: nn.Module, optimizer: torch.optim.Optimizer) -> bool:
    for value in model.state_dict().values():
        if not bool(torch.isfinite(value).all().detach().cpu()):
            return False
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, Tensor) and not bool(torch.isfinite(value).all().detach().cpu()):
                return False
    return True


def _gradient_norms(model: nn.Module) -> dict[str, float]:
    result: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            result[name] = float(parameter.grad.detach().norm().cpu())
    return result


def _cpu_tree(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in tuple(state.items()):
            if isinstance(value, Tensor):
                state[key] = value.to(device)


def _rng_state(device: torch.device) -> dict[str, object]:
    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng_state(state: Mapping[str, object], device: torch.device) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        cuda_state = state.get("torch_cuda")
        _require(isinstance(cuda_state, Tensor), "CUDA RNG state is missing")
        torch.cuda.set_rng_state(cuda_state, device)


def _git_identity(root: Path) -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    return {"commit": commit, "dirty_paths": status}


def _environment(device: torch.device) -> dict[str, object]:
    payload: dict[str, object] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        payload["gpu"] = {
            "name": properties.name,
            "total_memory": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
        }
        try:
            payload["driver"] = torch._C._cuda_getDriverVersion()
        except AttributeError:
            payload["driver"] = None
    return payload


def _role_receipt(path: Path, entry: Mapping[str, object]) -> dict[str, object]:
    expected_bytes = int(entry["bytes"])
    expected_sha = str(entry["sha256"]).upper()
    _require(path.stat().st_size == expected_bytes, f"role byte size mismatch: {path}")
    actual_sha = _sha256_file(path)
    _require(actual_sha == expected_sha, f"role SHA-256 mismatch: {path}")
    return {
        "path": str(path.resolve()),
        "bytes": expected_bytes,
        "records": int(entry["records"]),
        "sha256": actual_sha,
        "source_start_record": int(entry["source_start_record"]),
    }


def _configuration(args: argparse.Namespace, roles: Mapping[str, object]) -> dict[str, object]:
    return {
        "schema": SCHEMA,
        "architecture": ARCHITECTURE,
        "feature": FEATURE,
        "legacy_feature": LEGACY_FEATURE,
        "relation_constraint": "one trainable mean row expanded to SAME/OTHER",
        "cuda_reduction_backend": CUDA_REDUCTION_BACKEND,
        "lambda": args.lambda_value,
        "network_to_score": NNUE_TO_SCORE,
        "score_input_scale": SCORE_INPUT_SCALE,
        "score_output_scale": SCORE_OUTPUT_SCALE,
        "physical_batch_size": args.physical_batch_size,
        "accumulation_steps": args.accumulation_steps,
        "logical_batch_size": args.physical_batch_size * args.accumulation_steps,
        "pilot_updates": args.pilot_updates,
        "pilot_positions": args.pilot_updates
        * args.physical_batch_size
        * args.accumulation_steps,
        "health_every_updates": args.health_every_updates,
        "health_records": args.health_records,
        "learning_rate": args.learning_rate,
        "optimizer": "Ranger source implementation; fresh state",
        "precision": "float32",
        "roles_sha256": str(roles["manifest_sha256"]),
        "seed": args.seed,
    }


def _checkpoint_payload(
    model: TiedLegacyM512,
    optimizer: torch.optim.Optimizer,
    configuration: Mapping[str, object],
    source: Mapping[str, object],
    environment: Mapping[str, object],
    progress: Mapping[str, object],
    device: torch.device,
) -> dict[str, object]:
    return {
        "schema": CHECKPOINT_SCHEMA,
        "configuration": dict(configuration),
        "source": dict(source),
        "environment": dict(environment),
        "model_state": _cpu_tree(model.state_dict()),
        "expanded_state": model.expanded_state_dict(),
        "optimizer_state": _cpu_tree(optimizer.state_dict()),
        "rng_state": _cpu_tree(_rng_state(device)),
        "progress": dict(progress),
        "state_sha256": state_sha256(model),
    }


def train(args: argparse.Namespace) -> dict[str, object]:
    root = Path(__file__).resolve().parent
    _require(args.loader.is_file(), "training-data loader is missing")
    loader_sha256 = _sha256_file(args.loader)
    _require(
        loader_sha256 == args.loader_sha256.upper(),
        "training-data loader SHA-256 mismatch",
    )
    os.environ["NNUE_TRAINING_DATA_LOADER"] = str(args.loader.resolve())
    loader_receipt = _configure_loader()
    _require(args.roles_manifest.is_file(), "roles manifest is missing")
    roles_payload = json.loads(args.roles_manifest.read_text(encoding="utf-8"))
    _require(roles_payload.get("schema") == ROLE_SCHEMA, "roles manifest schema mismatch")
    manifest_sha = _sha256_file(args.roles_manifest)
    roles_payload["manifest_sha256"] = manifest_sha
    role_entries = roles_payload.get("roles")
    _require(isinstance(role_entries, Mapping), "roles manifest has no roles")
    roles = {
        name: _role_receipt(getattr(args, name), role_entries[name])
        for name in ("train_role", "dev_role", "audit_role")
    }

    logical_batch = args.physical_batch_size * args.accumulation_steps
    _require(logical_batch == 8192, "the sealed pilot logical batch must be 8192")
    expected_positions = args.pilot_updates * logical_batch
    _require(
        int(roles["train_role"]["records"]) == expected_positions,
        "train role record count does not equal the sealed pilot budget",
    )
    _require(0.0 <= args.lambda_value <= 1.0, "lambda must be in 0..1")
    _require(args.seed > 0, "seed must be positive")

    device = torch.device(args.device)
    if device.type == "cuda":
        _require(torch.cuda.is_available(), "CUDA was requested but is unavailable")
    torch.set_num_threads(args.cpu_threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    git = _git_identity(root)
    _require(not git["dirty_paths"] or args.allow_dirty, "trainer worktree is dirty")
    bridge_state = _load_bridge(args.bridge, args.bridge_sha256)
    model = TiedLegacyM512(bridge_state).to(device)
    optimizer = _make_optimizer(model, args.learning_rate)
    source = {
        "bridge": {
            "path": str(args.bridge.resolve()),
            "sha256": args.bridge_sha256.upper(),
        },
        "run2rl_checkpoint": {
            "path": str(args.source_checkpoint.resolve()),
            "sha256": args.source_checkpoint_sha256.upper(),
        },
        "roles": roles,
        "trainer": git,
    }
    environment = _environment(device)
    environment["training_data_loader"] = loader_receipt
    configuration = _configuration(args, roles_payload)

    args.output.mkdir(parents=True, exist_ok=True)
    existing = [path for path in args.output.iterdir() if path.name not in {"last.pt"}]
    _require(not existing or args.resume is not None, "output directory is not empty")

    source_model = _legacy_source_model(
        args.source_checkpoint,
        args.source_checkpoint_sha256,
        args.lambda_value,
        device,
    )
    source_dev = evaluate(
        source_model,
        args.dev_role,
        "HalfKAv2^",
        args.physical_batch_size,
        device,
        args.lambda_value,
    )
    del source_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    bridge_dev = evaluate(
        model,
        args.dev_role,
        LEGACY_FEATURE,
        args.physical_batch_size,
        device,
        args.lambda_value,
    )
    bridge_audit = evaluate(
        model,
        args.audit_role,
        LEGACY_FEATURE,
        args.physical_batch_size,
        device,
        args.lambda_value,
    )
    baseline = {
        "source_run2rl_dev": source_dev,
        "tied_bridge_dev": bridge_dev,
        "tied_bridge_audit": bridge_audit,
        "bridge_vs_source_dev_relative": (
            float(bridge_dev["composite_loss"]) / float(source_dev["composite_loss"]) - 1.0
        ),
    }

    start_update = 0
    consumed_microbatches = 0
    health_history: list[dict[str, object]] = []
    resume_history: list[dict[str, object]] = []
    first_gradient_norms: dict[str, float] | None = None
    consecutive_bad_health = 0
    if args.resume is not None:
        resume_sha = _sha256_file(args.resume)
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        _require(checkpoint.get("schema") == CHECKPOINT_SCHEMA, "resume schema mismatch")
        _require(checkpoint.get("configuration") == configuration, "resume configuration mismatch")
        _require(checkpoint.get("source") == source, "resume source mismatch")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        _optimizer_to_device(optimizer, device)
        _restore_rng_state(checkpoint["rng_state"], device)
        progress = checkpoint["progress"]
        start_update = int(progress["next_update"])
        consumed_microbatches = int(progress["consumed_microbatches"])
        health_history = list(progress["health_history"])
        resume_history = list(progress.get("resume_history", []))
        first_gradient_norms = progress["first_gradient_norms"]
        consecutive_bad_health = int(progress["consecutive_bad_health"])
        _require(
            state_sha256(model) == checkpoint["state_sha256"],
            "resume canonical model state hash mismatch",
        )
        # Resume lineage is operational metadata, not part of the immutable
        # source identity.  Keeping ``source`` stable permits more than one
        # deterministic interruption/resume cycle.
        resume_history.append(
            {
                "path": str(args.resume.resolve()),
                "sha256": resume_sha,
                "from_update": start_update,
            }
        )

    stop_update = args.stop_after_updates or args.pilot_updates
    _require(start_update < stop_update <= args.pilot_updates, "invalid stop update")
    provider = _training_provider(
        args.train_role, args.physical_batch_size, device, LEGACY_FEATURE
    )
    for _ in range(consumed_microbatches):
        try:
            next(provider)
        except StopIteration as error:
            raise TrainingError("resume cursor exceeds train role") from error

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    train_metrics = Metrics()
    model.train()
    for update in range(start_update, stop_update):
        optimizer.zero_grad(set_to_none=True)
        for _micro in range(args.accumulation_steps):
            try:
                batch = next(provider)
            except StopIteration as error:
                raise TrainingError("train role ended before the sealed pilot budget") from error
            us, them, wi, wv, bi, bv, outcome, score, psqt, phase = batch
            output = model(us, them, wi, wv, bi, bv, psqt, phase)
            composite, score_error, result_error, prediction = legacy_loss_terms(
                output, outcome, score, args.lambda_value
            )
            loss = composite.sum() / logical_batch
            _require(bool(torch.isfinite(loss).detach().cpu()), "training loss is non-finite")
            loss.backward()
            train_metrics.update(
                composite.detach(),
                score_error.detach(),
                result_error.detach(),
                prediction.detach(),
                us,
                phase,
            )
            consumed_microbatches += 1
        if first_gradient_norms is None:
            first_gradient_norms = _gradient_norms(model)
            _require(
                all(value > 0.0 and math.isfinite(value) for value in first_gradient_norms.values()),
                "first-step gradients are zero or non-finite",
            )
        optimizer.step()
        _clip_dense(model)
        _require(_all_finite(model, optimizer), "model or optimizer became non-finite")

        completed = update + 1
        if completed % args.health_every_updates == 0 or completed == stop_update:
            health = evaluate(
                model,
                args.dev_role,
                LEGACY_FEATURE,
                args.physical_batch_size,
                device,
                args.lambda_value,
                max_records=args.health_records,
            )
            relative = (
                float(health["composite_loss"])
                / float(bridge_dev["composite_loss"])
                - 1.0
            )
            consecutive_bad_health = consecutive_bad_health + 1 if relative > 0.01 else 0
            health_history.append(
                {"update": completed, "relative_to_bridge": relative, "dev": health}
            )
            progress = {
                "next_update": completed,
                "consumed_microbatches": consumed_microbatches,
                "positions_consumed": consumed_microbatches * args.physical_batch_size,
                "elapsed_seconds": time.time() - started,
                "health_history": health_history,
                "resume_history": resume_history,
                "first_gradient_norms": first_gradient_norms,
                "consecutive_bad_health": consecutive_bad_health,
                "training_metrics": train_metrics.receipt(),
            }
            checkpoint = _checkpoint_payload(
                model, optimizer, configuration, source, environment, progress, device
            )
            _atomic_torch_save(args.output / "last.pt", checkpoint)
            _atomic_bytes(
                args.output / "progress.json",
                _canonical_json(
                    {
                        "schema": SCHEMA,
                        "progress": progress,
                        "state_sha256": checkpoint["state_sha256"],
                        "checkpoint_sha256": _sha256_file(args.output / "last.pt"),
                    }
                ),
            )
            _require(
                consecutive_bad_health < 2,
                "health dev loss worsened by more than 1% twice consecutively",
            )
            model.train()

    del provider
    final_dev = evaluate(
        model,
        args.dev_role,
        LEGACY_FEATURE,
        args.physical_batch_size,
        device,
        args.lambda_value,
    )
    final_audit = evaluate(
        model,
        args.audit_role,
        LEGACY_FEATURE,
        args.physical_batch_size,
        device,
        args.lambda_value,
    )
    complete = stop_update == args.pilot_updates
    dev_relative = float(final_dev["composite_loss"]) / float(bridge_dev["composite_loss"]) - 1.0
    gate_pass = complete and dev_relative <= -0.001
    final_progress = {
        "next_update": stop_update,
        "consumed_microbatches": consumed_microbatches,
        "positions_consumed": consumed_microbatches * args.physical_batch_size,
        "elapsed_seconds": time.time() - started,
        "health_history": health_history,
        "resume_history": resume_history,
        "first_gradient_norms": first_gradient_norms,
        "consecutive_bad_health": consecutive_bad_health,
        "training_metrics": train_metrics.receipt(),
    }
    final_checkpoint = _checkpoint_payload(
        model, optimizer, configuration, source, environment, final_progress, device
    )
    final_name = "pilot-final.pt" if complete else f"stopped-u{stop_update:04d}.pt"
    _atomic_torch_save(args.output / final_name, final_checkpoint)
    receipt = {
        "schema": SCHEMA,
        "configuration": configuration,
        "source": source,
        "environment": environment,
        "baseline": baseline,
        "run": {
            **final_progress,
            "complete": complete,
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            ),
            "final_state_sha256": state_sha256(model),
            "final_dev": final_dev,
            "final_audit": final_audit,
            "dev_relative_to_bridge": dev_relative,
            "pilot_continuation_gate": {
                "threshold_relative": -0.001,
                "passed": gate_pass,
            },
        },
        "artifacts": {
            final_name: {
                "sha256": _sha256_file(args.output / final_name),
                "bytes": (args.output / final_name).stat().st_size,
            }
        },
        "claims": {
            "purpose": "tied legacy recovery pilot",
            "native_board_labels_used": False,
            "same_other_learned": False,
            "strength_eligible": False,
            "release_candidate": False,
            "requires_native_alice_fine_tune": True,
            "requires_engine_nps_and_equal_time_tests": True,
        },
    }
    _atomic_bytes(args.output / "receipt.json", _canonical_json(receipt))
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles-manifest", required=True, type=Path)
    parser.add_argument("--train-role", required=True, type=Path)
    parser.add_argument("--dev-role", required=True, type=Path)
    parser.add_argument("--audit-role", required=True, type=Path)
    parser.add_argument("--bridge", required=True, type=Path)
    parser.add_argument("--bridge-sha256", required=True)
    parser.add_argument("--source-checkpoint", required=True, type=Path)
    parser.add_argument("--source-checkpoint-sha256", required=True)
    parser.add_argument("--loader", required=True, type=Path)
    parser.add_argument("--loader-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--physical-batch-size", type=int, default=4096)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--pilot-updates", type=int, default=2048)
    parser.add_argument("--health-every-updates", type=int, default=256)
    parser.add_argument("--health-records", type=int, default=65_536)
    parser.add_argument("--lambda", type=float, default=DEFAULT_LAMBDA, dest="lambda_value")
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=2_703_024_642)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    receipt = train(args)
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError, TrainingError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
