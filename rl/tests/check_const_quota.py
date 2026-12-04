"""`CONST-QUOTA` (SPEC_03 RL-33): AT-CQ-1 to AT-CQ-3 and the replay guard.

Classification tests use test-range traces and resets (Section 4.4). AT-CQ-1 runs the
validation suite, which is what RL-33 pins.
"""
from __future__ import annotations

import ast

from rl import evaluate
from rl.const_quota import (REFERENCE_NAME, ConstQuotaReference, ReferenceTrajectories, check_checkpoint_on_validation,
                            check_entries, frozen_total_reward, reference_on_validation, replay_episode)
from rl.controllers import RLController
from rl.settings import GRID_BY_ID
from rl.tests.helpers import module_tree, smoke_resets, smoke_traces
from rl.train import train
from sim.baselines import StaticBaseline

GATE_2B_SCORE = -0.2631164871082077  # RL-32 (c): 33 Gate 2B checkpoints, bit for bit
ENTRIES = list(zip(smoke_traces(3), smoke_resets(3)))


class AbsorbedProposals(ConstQuotaReference):
    """Proposes +2 everywhere once the quota binds: different proposals, the same approved deltas."""

    @property
    def name(self) -> str:
        return "absorbed_proposals"

    def propose(self, observation, config, step_index):
        return (2, 2, 2, 2) if step_index >= 10 else super().propose(observation, config, step_index)


def test_at_cq_1_reference_reproduces_the_gate_2b_score_and_the_frozen_totals():
    result = reference_on_validation()
    assert result["controller"] == REFERENCE_NAME
    assert result["validation_score"] == GATE_2B_SCORE and float.hex(result["validation_score"]) == \
        "-0x1.0d6e688cac318p-2"
    assert result["episodes"] == result["valid_episodes"] == result["matching_episodes"] == 21
    assert all(row["replay_total_reward"] == row["frozen_total_reward"] for row in result["rows"])


def test_at_cq_2_classification_uses_approved_deltas_not_proposals():
    reference = ReferenceTrajectories()
    itself = check_entries(ConstQuotaReference(), ENTRIES, reference=reference)
    assert itself["matches_on_every_episode"] and itself["matching_episodes"] == len(ENTRIES)

    absorbed = AbsorbedProposals()
    result = check_entries(absorbed, ENTRIES, reference=reference)
    assert result["matches_on_every_episode"] and result["valid_episodes"] == len(ENTRIES)
    # It really proposed differently: +2 at step 10 and later, where the reference proposes +1.
    assert absorbed.propose({}, None, 10) != ConstQuotaReference().propose({}, None, 10)

    holding = check_entries(StaticBaseline(), ENTRIES, reference=reference)
    assert holding["valid_episodes"] == len(ENTRIES) and holding["matching_episodes"] == 0
    assert all(row["first_mismatch_step"] == 1 for row in holding["rows"])


def test_replay_guard_reports_an_episode_invalid_when_totals_differ():
    totals = [frozen_total_reward(ConstQuotaReference(), trace, reset) for trace, reset in ENTRIES]
    honest = check_entries(ConstQuotaReference(), ENTRIES, totals)
    assert honest["valid_episodes"] == len(ENTRIES)
    tampered = check_entries(ConstQuotaReference(), ENTRIES, [total + 1.0 for total in totals])
    assert tampered["valid_episodes"] == 0 and tampered["matching_episodes"] == 0
    assert not tampered["matches_on_every_episode"] and len(tampered["invalid_episodes"]) == len(ENTRIES)


def test_at_cq_3_the_check_does_not_change_validation_scores(tmp_path):
    result = train("m1_mlp_w1", 12_000, GRID_BY_ID["H7"], 0, tmp_path)  # iteration 0, validated
    weights = result["checkpoints"][0]["weights"]
    controller = RLController.from_checkpoint(weights)
    before = evaluate.validate(controller, ENTRIES)
    check_entries(controller, ENTRIES)
    after = evaluate.validate(controller, ENTRIES)
    fresh = evaluate.validate(RLController.from_checkpoint(weights), ENTRIES)
    assert float.hex(before["score"]) == float.hex(after["score"]) == float.hex(fresh["score"])
    assert [r["total_reward"] for r in before["traces"]] == [r["total_reward"] for r in after["traces"]]
    # The saved-checkpoint path refuses a score that differs from the run's record, and reports the check.
    checked = check_checkpoint_on_validation(weights)
    assert checked["validation_score"] == checked["recorded_validation_score"] == result["checkpoints"][0][
        "validation_score"]
    assert checked["episodes"] == checked["valid_episodes"] == 21


def test_replay_uses_only_public_interfaces_of_the_frozen_code():
    tree = module_tree("rl/const_quota.py")
    private = [node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr.startswith("_")
               and node.attr not in ("__init__",)]
    assert private == []
    approved, total = replay_episode(ConstQuotaReference(), *ENTRIES[0])
    assert approved[0] == (0, 0, 0, 0) and len(approved) == 360 and total < 0
