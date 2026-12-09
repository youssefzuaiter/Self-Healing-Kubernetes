"""The Gate 3A diagnostics on small inputs (SPEC_04 Section 7)."""
from __future__ import annotations

import numpy as np
import pytest

from rl3 import diagnostics, workloads
from rl3.tests.helpers import range_trace
from sim.baselines import SimHPABaseline, StaticBaseline
from sim.runner import run_episode


def test_uniform_policies_hold_at_step_0_and_never_leave_their_choices():
    for choices, allowed in ((4, {-1, 0, 1, 2}), (3, {-1, 0, 1})):
        policy = diagnostics.UniformRandomPolicy(choices, np.random.default_rng(0))
        outcome = diagnostics.episode(policy, range_trace(0), 0)
        assert outcome["fallbacks"] == 0
        policy = diagnostics.UniformRandomPolicy(choices, np.random.default_rng(0))
        proposals = [policy.propose({}, diagnostics.SimulatorConfig(), k) for k in range(500)]
        assert proposals[0] == (0, 0, 0, 0)
        assert {value for p in proposals[1:] for value in p} == allowed
    with pytest.raises(ValueError):
        diagnostics.UniformRandomPolicy(2, np.random.default_rng(0))


@pytest.mark.parametrize("controller", [StaticBaseline, SimHPABaseline])
def test_the_diagnostic_episode_counts_like_the_frozen_runner(controller):
    trace = range_trace(4)
    ours = diagnostics.episode(controller(), trace, 710_500_004)
    frozen = run_episode(controller(), trace, seed=710_500_004)["metrics"]
    assert ours["total_reward"] == frozen["total_reward"]
    assert ours["overrides"] == frozen["shield_arbitration_override_count"]
    assert ours["fallbacks"] == frozen["shield_fallback_count"]
    assert len(ours["occupancy"]) == 360


def test_d1_is_deterministic_and_reports_every_field():
    first = diagnostics.d1(trace_count=2, action_seeds=(15_000,))
    assert first == diagnostics.d1(trace_count=2, action_seeds=(15_000,))
    for name in ("uniform4", "uniform3"):
        assert first[name]["episodes"] == 2 and len(first[name]["mean_occupancy_per_step"]) == 360
        assert 0.0 <= first[name]["fraction_of_steps_at_quota_mean"] <= 1.0


def test_d2_static_scaled_reward_is_minus_one_per_step():
    report = diagnostics.d2(trace_count=2)
    for regime, row in report["per_regime"].items():
        assert row["static"]["mean_reward_scaled"] == pytest.approx(-1.0, abs=1e-12), regime


def test_d4_reads_the_recorded_stage2_selections_without_loading_checkpoints():
    scores = diagnostics.stage2_selected_scores()
    assert {model: len(values) for model, values in scores.items()} == {"m4_gatv2_gru": 10,
                                                                         "m3_gatv2_w8_selfloop": 10}
    assert min(scores["m4_gatv2_gru"]) == pytest.approx(-0.3288, abs=1e-4)
    assert max(scores["m4_gatv2_gru"]) == pytest.approx(-0.2663, abs=1e-4)


def test_diagnostics_refuse_sealed_and_heldout_traces(monkeypatch):
    def sentinel(*args, **kwargs):
        raise AssertionError("a closed trace reached the environment")

    monkeypatch.setattr(diagnostics, "MicroserviceMeshEnv", sentinel)  # a broken guard still runs nothing
    for trace in (workloads.sealed_traces()[0], workloads.heldout_traces()[0]):
        with pytest.raises(ValueError):
            diagnostics.episode(StaticBaseline(), trace, 0)
