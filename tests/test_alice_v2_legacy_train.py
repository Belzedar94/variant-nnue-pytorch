from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alice_native_v2 import M512
from alice_v2_model import CompactAliceV2NNUE
from alice_v2_legacy_train import (
    DEFAULT_LAMBDA,
    TiedLegacyM512,
    legacy_loss_terms,
)


def _role_module():
    path = ROOT / "scripts" / "prepare_alice_v2_legacy_pilot.py"
    spec = importlib.util.spec_from_file_location("alice_role_prep", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AliceV2LegacyTrainTests(unittest.TestCase):
    def _bridge_state(self) -> dict[str, torch.Tensor]:
        model = CompactAliceV2NNUE(M512)
        with torch.no_grad():
            rows = model.input.weight.reshape(32, 2, 704, 520)
            rows[:, 1].copy_(rows[:, 0])
        return dict(model.state_dict())

    def test_tied_model_matches_expanded_model_for_collapsed_inputs(self) -> None:
        state = self._bridge_state()
        expanded = CompactAliceV2NNUE(M512)
        expanded.load_state_dict(state, strict=True)
        tied = TiedLegacyM512(state)

        # Each board-blind row is represented by SAME/OTHER with 0.5 each.
        indices = torch.tensor(
            [
                [0, 704, 1408 + 3, 1408 + 704 + 3, -1, -1],
                [9, 713, 31 * 1408 + 12, 31 * 1408 + 716, -1, -1],
            ],
            dtype=torch.long,
        )
        values = torch.tensor(
            [[0.5, 0.5, 0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5, 0.0, 0.0]]
        )
        us = torch.tensor([[1.0], [0.0]])
        psqt = torch.tensor([0, 7])
        phase = torch.tensor([0, 7])
        expected = expanded(
            us,
            1.0 - us,
            indices,
            values,
            indices,
            values,
            psqt,
            phase,
        )
        actual = tied(
            us,
            1.0 - us,
            indices,
            values,
            indices,
            values,
            psqt,
            phase,
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_expansion_keeps_relation_rows_exactly_equal(self) -> None:
        tied = TiedLegacyM512(self._bridge_state())
        with torch.no_grad():
            tied.input.weight.add_(0.25)
        expanded = tied.expanded_state_dict()["input.weight"].reshape(32, 2, 704, 520)
        self.assertTrue(torch.equal(expanded[:, 0], expanded[:, 1]))

    def test_legacy_loss_matches_historical_formula(self) -> None:
        output = torch.tensor([[0.25], [-0.75]])
        score = torch.tensor([[120.0], [-350.0]])
        outcome = torch.tensor([[1.0], [0.0]])
        composite, score_error, result_error, prediction = legacy_loss_terms(
            output, outcome, score, DEFAULT_LAMBDA
        )
        expected_prediction = torch.sigmoid(output * 600.0 / 361.0)
        expected_teacher = torch.sigmoid(score / 410.0)
        self.assertTrue(torch.equal(prediction, expected_prediction))
        self.assertTrue(torch.equal(score_error, (expected_teacher - expected_prediction).square()))
        self.assertTrue(torch.equal(result_error, (expected_prediction - outcome).square()))
        self.assertTrue(
            torch.equal(
                composite,
                0.9 * score_error + 0.1 * result_error,
            )
        )

    def test_role_layout_is_disjoint_and_excludes_zero_tail(self) -> None:
        module = _role_module()
        layout = module.role_layout(438_255_000, 16_777_216, 262_144, 262_144)
        ordered = [layout[name] for name in ("train_role", "guard_before_dev", "dev_role", "guard_before_audit", "audit_role")]
        for left, right in zip(ordered, ordered[1:]):
            self.assertLessEqual(left[1], right[0])
        self.assertEqual(layout["audit_role"][1], 438_255_000)


if __name__ == "__main__":
    unittest.main()
