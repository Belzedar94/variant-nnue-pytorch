"""Shape, forward, and legacy-transfer qualification for compact Alice v2."""

from __future__ import annotations

import unittest

import torch

from alice_native_v2 import M512, S256
from alice_v2_legacy_bridge import _remap_piece_rows
from alice_v2_model import CompactAliceV2NNUE


class AliceV2ModelTests(unittest.TestCase):
    def test_profiles_have_finite_cpu_forward(self) -> None:
        indices = torch.tensor([[0, 1, -1], [100, 200, 300]])
        values = (indices >= 0).float()
        us = torch.tensor([[1.0], [0.0]])
        for architecture in (S256, M512):
            with self.subTest(profile=architecture.profile):
                model = CompactAliceV2NNUE(architecture)
                result = model(
                    us,
                    1.0 - us,
                    indices,
                    values,
                    indices,
                    values,
                    torch.tensor([0, 7]),
                    torch.tensor([0, 7]),
                )
                self.assertEqual(tuple(result.shape), (2, 1))
                self.assertTrue(torch.isfinite(result).all())

    def test_legacy_mapping_initializes_same_and_other_equally(self) -> None:
        old = torch.arange(45_056, dtype=torch.float32)[:, None].repeat(1, 520)
        remapped = _remap_piece_rows(old).reshape(32, 2, 704, 520)
        self.assertTrue(torch.equal(remapped[:, 0], remapped[:, 1]))

    def test_auxiliary_legacy_relation_rows_can_be_retied(self) -> None:
        model = CompactAliceV2NNUE(S256)
        rows = model.input.weight.view(32, 2, 704, -1)
        with torch.no_grad():
            rows[:, 0].add_(1.0)
            rows[:, 1].sub_(1.0)
        model.symmetrize_legacy_relations_()
        self.assertTrue(torch.equal(rows[:, 0], rows[:, 1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
