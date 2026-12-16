"""Tests for the headroom check. Run from the repository root:

    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B -m pytest -q -p no:cacheprovider \
        -o python_files='check_*.py' headroom
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from headroom import fast
from rl import evaluate
from rl.const_quota import ConstQuotaReference
from sim.baselines import SimHPABaseline, StaticBaseline, TunedReactiveThresholdController
from sim.env import MicroserviceMeshEnv
from sim import workloads

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = evaluate.validation_entries()
NAMES = [f"{i:02d}-{trace.name}" for i, (trace, _) in enumerate(ENTRIES)]


def frozen_replay(values, proposals):
    """Step the frozen simulator through raw proposals. Returns cost, approved deltas and ready pods."""
    env = MicroserviceMeshEnv(np.array(values))
    env.reset(seed=0)
    cost, approved, ready, queues = 0.0, [], [], []
    for proposal in proposals:
        _, reward, _, _, info = env.step(env.shield.approve(tuple(int(v) for v in proposal)))
        cost -= reward
        approved.append(info["approved_delta"])
        ready.append(env.ready)
        queues.append(env.queue.sum(axis=1))
    return cost, np.array(approved), np.array(ready), np.array(queues)


@pytest.mark.parametrize("index", range(21), ids=NAMES)
def test_fast_simulator_matches_frozen_one_on_random_actions(index):
    values = ENTRIES[index][0].values
    rng = np.random.default_rng(index)
    drift = [(0.25, 0.25, 0.25, 0.25), (0.45, 0.35, 0.15, 0.05), (0.1, 0.8, 0.1, 0.0)][index % 3]
    proposals = rng.choice([-1, 0, 1, 2], size=(360, 4), p=drift)
    cost, approved, ready, queues = frozen_replay(values, proposals)
    result = fast.replay(values, proposals)
    assert np.array_equal(result.approved, approved)
    assert np.array_equal(result.ready, ready)
    np.testing.assert_allclose(result.queue, queues, rtol=1e-9, atol=1e-7)
    assert result.cost == pytest.approx(cost, rel=1e-10)


def test_rules_reproduce_the_frozen_runner_on_every_validation_trace():
    static = evaluate.static_costs(ENTRIES)
    pairs = [
        (StaticBaseline(), lambda v: fast.hold(v).cost),
        (SimHPABaseline(), lambda v: fast.hpa(v).cost),
        (SimHPABaseline(0.9, 0.0), lambda v: fast.hpa(v, 0.9, 0.0).cost),
        (TunedReactiveThresholdController(), lambda v: fast.threshold(v).cost),
        (ConstQuotaReference(), lambda v: fast.const_quota(v).cost),
    ]
    for controller, quick in pairs:
        rows = evaluate.validate(controller, ENTRIES, static)["traces"]
        for (trace, _), row in zip(ENTRIES, rows, strict=True):
            assert quick(trace.values) == pytest.approx(row["cost"], rel=1e-10), (controller.name, trace.name)


def test_rule_scores_match_the_recorded_gate_3a_scores():
    recorded = json.loads((ROOT / "results/stage3/gate3a/d4.json").read_text())
    traces = [trace.values for trace, _ in ENTRIES]
    static = [fast.hold(v).cost for v in traces]

    def score(rule):
        return float(np.mean([math.log(rule(v).cost / s) for v, s in zip(traces, static, strict=True)]))

    assert score(fast.hpa) == pytest.approx(recorded["baseline_scores"]["sim_hpa"], abs=1e-9)
    assert score(fast.threshold) == pytest.approx(recorded["baseline_scores"]["tuned_reactive_threshold"], abs=1e-9)
    assert score(fast.const_quota) == pytest.approx(recorded["const_quota_reference_score"], abs=1e-9)


def test_per_service_targets_are_used_per_service():
    values = ENTRIES[3][0].values
    assert fast.hpa(values, (0.7, 0.7, 0.7, 0.7)).cost == fast.hpa(values, 0.7).cost
    for node in range(4):
        targets = [0.7] * 4
        targets[node] = 0.35
        changed = fast.hpa(values, targets)
        assert changed.ready[:, node].sum() > fast.hpa(values).ready[:, node].sum()


def test_any_trajectory_is_representable_as_a_target_schedule():
    for trace, _ in ENTRIES[::4]:
        run = fast.hpa(trace.values)
        again = fast.follow(trace.values, run.targets)
        assert np.array_equal(again.approved, run.approved)
        assert again.cost == run.cost


def test_search_never_loses_to_its_start_and_reports_a_cost_the_frozen_simulator_confirms():
    trace = ENTRIES[8][0]
    start = fast.hpa(trace.values)
    found = fast.search(trace.values, start.targets, iterations=20_000, seed=1)
    assert found.cost < start.cost
    assert not found.approved[0].any()  # step 0 always holds, as for every other controller
    cost, approved, _, _ = frozen_replay(trace.values, found.approved)
    assert np.array_equal(approved, found.approved)
    assert found.cost == pytest.approx(cost, rel=1e-10)


def test_search_is_deterministic_in_its_seed():
    trace = ENTRIES[5][0]
    start = fast.hpa(trace.values).targets
    runs = [fast.search(trace.values, start, iterations=5_000, seed=s) for s in (4, 4, 5)]
    assert np.array_equal(runs[0].approved, runs[1].approved)
    assert not np.array_equal(runs[0].approved, runs[2].approved)


@pytest.mark.parametrize("node", range(4))
def test_search_finds_the_exact_optimum_of_a_small_problem(node):
    """Nine control steps, one free service: 4**8 sequences, so the optimum is known."""
    steps = 9
    values = np.full(45, 330.0)
    proposals = np.zeros((4 ** (steps - 1), steps, 4), dtype=np.int32)
    proposals[:, 1:, node] = list(itertools.product((-1, 0, 1, 2), repeat=steps - 1))
    optimum = min(fast.replay(values, p).cost for p in proposals)
    hold = fast.hold(values)
    found = fast.search(values, hold.targets, iterations=60_000, seed=0, free_nodes=(node,))
    assert found.cost == pytest.approx(optimum, rel=1e-12)
    others = [n for n in range(4) if n != node]
    assert not found.approved[:, others].any()


def test_search_beats_every_constant_allocation():
    """10**4 fixed pod counts, reached from the start as fast as the shield allows."""
    trace = ENTRIES[0][0]
    best = min(fast.follow(trace.values, np.tile(np.array(level, dtype=np.int32), (360, 1))).cost
               for level in itertools.product(range(1, 11), repeat=4))
    found = fast.search(trace.values, fast.hpa(trace.values).targets, iterations=200_000, seed=0)
    assert found.cost <= best + 1e-9


def test_planner_without_the_future_cannot_see_the_future():
    """Changing traffic after step 100 must not change any earlier decision, or step 100's."""
    values = np.array(workloads.flash_crowd(start_time=500).values)
    other = values.copy()
    other[500:] = 50.0
    a, b = fast.planner(values, know_future=False), fast.planner(other, know_future=False)
    assert np.array_equal(a.approved[:101], b.approved[:101])
    assert not np.array_equal(a.approved, b.approved)
    c, d = fast.planner(values, know_future=True), fast.planner(other, know_future=True)
    assert not np.array_equal(c.approved[:101], d.approved[:101])


def test_planner_cost_is_confirmed_by_the_frozen_simulator():
    trace = ENTRIES[12][0]
    run = fast.planner(trace.values, know_future=False)
    cost, approved, _, _ = frozen_replay(trace.values, run.approved)
    assert np.array_equal(approved, run.approved)
    assert run.cost == pytest.approx(cost, rel=1e-10)
