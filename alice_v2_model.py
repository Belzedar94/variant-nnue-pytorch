"""Parametric compact NNUE modules for the sealed AliceNative-v2 profiles.

This path is deliberately independent from ``model.NNUE`` so the historical
run2rl trainer remains byte- and shape-compatible.  Both compact profiles use
the same 45,056 board-aware sparse feature space and differ only in feature
transformer width.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from alice_native_v1 import PIECE_SQUARE_DIMENSIONS
from alice_native_v2 import CompactArchitecture, M512, S256


class SparseFeatureTransformer(nn.Module):
    def __init__(self, dimensions: int, width: int, psqt_buckets: int) -> None:
        super().__init__()
        self.dimensions = dimensions
        self.width = width
        self.psqt_buckets = psqt_buckets
        self.weight = nn.Parameter(torch.empty(dimensions, width + psqt_buckets))
        self.bias = nn.Parameter(torch.empty(width + psqt_buckets))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.dimensions)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.zeros_(self.bias)

    def forward(self, indices: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        if indices.ndim != 2 or values.shape != indices.shape:
            raise ValueError("Sparse Alice indices and values must be equal 2D tensors")
        valid = indices >= 0
        safe = indices.clamp(min=0)
        weighted = self.weight[safe] * values.unsqueeze(-1)
        weighted = weighted * valid.unsqueeze(-1)
        return weighted.sum(dim=1) + self.bias


class CompactLayerStacks(nn.Module):
    def __init__(self, architecture: CompactArchitecture) -> None:
        super().__init__()
        width = architecture.transformer_width
        stacks = architecture.layer_stacks
        self.count = stacks
        self.hidden1 = architecture.hidden1
        self.hidden2 = architecture.hidden2
        self.l1 = nn.Linear(2 * width, self.hidden1 * stacks)
        self.l1_fact = nn.Linear(2 * width, self.hidden1, bias=False)
        self.l2 = nn.Linear(self.hidden1, self.hidden2 * stacks)
        self.output = nn.Linear(self.hidden2, stacks)
        nn.init.zeros_(self.l1_fact.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _select(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        batch = torch.arange(values.shape[0], device=values.device)
        return values[batch, indices]

    def forward(self, values: torch.Tensor, stack_indices: torch.Tensor) -> torch.Tensor:
        indices = stack_indices.flatten().long()
        if torch.any(indices < 0) or torch.any(indices >= self.count):
            raise ValueError("Alice layer-stack index is outside 0..7")
        l1 = self.l1(values).view(-1, self.count, self.hidden1)
        x = torch.clamp(self._select(l1, indices) + self.l1_fact(values), 0.0, 1.0)
        l2 = self.l2(x).view(-1, self.count, self.hidden2)
        x = torch.clamp(self._select(l2, indices), 0.0, 1.0)
        output = self.output(x).view(-1, self.count, 1)
        return self._select(output, indices)


class CompactAliceV2NNUE(nn.Module):
    def __init__(self, architecture: CompactArchitecture) -> None:
        super().__init__()
        self.architecture = architecture
        self.input = SparseFeatureTransformer(
            PIECE_SQUARE_DIMENSIONS,
            architecture.transformer_width,
            architecture.psqt_buckets,
        )
        self.layer_stacks = CompactLayerStacks(architecture)

    @torch.no_grad()
    def symmetrize_legacy_relations_(self) -> None:
        """Retie SAME/OTHER rows after an auxiliary legacy optimizer step."""
        rows = self.input.weight.view(32, 2, 704, -1)
        mean = 0.5 * (rows[:, 0] + rows[:, 1])
        rows[:, 0].copy_(mean)
        rows[:, 1].copy_(mean)

    def forward(
        self,
        us: torch.Tensor,
        them: torch.Tensor,
        white_indices: torch.Tensor,
        white_values: torch.Tensor,
        black_indices: torch.Tensor,
        black_values: torch.Tensor,
        psqt_indices: torch.Tensor,
        layer_stack_indices: torch.Tensor,
    ) -> torch.Tensor:
        white = self.input(white_indices.long(), white_values)
        black = self.input(black_indices.long(), black_values)
        width = self.architecture.transformer_width
        white_ft, white_psqt = torch.split(
            white, [width, self.architecture.psqt_buckets], dim=1
        )
        black_ft, black_psqt = torch.split(
            black, [width, self.architecture.psqt_buckets], dim=1
        )
        dense = us * torch.cat((white_ft, black_ft), dim=1)
        dense += them * torch.cat((black_ft, white_ft), dim=1)
        dense = torch.clamp(dense, 0.0, 1.0)
        stack = layer_stack_indices.flatten().long()
        psqt = psqt_indices.flatten().long()
        white_term = white_psqt.gather(1, psqt[:, None])
        black_term = black_psqt.gather(1, psqt[:, None])
        return self.layer_stacks(dense, stack) + (white_term - black_term) * (us - 0.5)


def architecture_from_profile(profile: str) -> CompactArchitecture:
    profiles = {S256.profile: S256, M512.profile: M512}
    try:
        return profiles[profile]
    except KeyError as error:
        raise ValueError(f"Unknown Alice v2 profile: {profile}") from error
