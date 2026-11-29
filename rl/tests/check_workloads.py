"""AT-WRK-1..4: training, validation and held-out traces and the seed ranges (SPEC_03 Section 4)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from rl import seeds, workloads
from rl.settings import ALL_MODELS, GRID_BY_ID
from rl.tests.helpers import SETTINGS2
from rl.train import train
from sim import workloads as frozen
from sim.workloads import WorkloadTrace

TEST_WORKLOAD = seeds.RANGES["workload_test"][0]


def test_at_wrk_1_traces_are_valid_reproducible_and_attempts_derive_distinct_streams():
    for offset, regime in itertools.product(range(3), workloads.REGIMES):
        workload_seed = TEST_WORKLOAD + 1_000 + offset
        for attempt in range(3):
            trace, generator_seed = workloads.draw_trace(workload_seed, attempt, regime)
            assert isinstance(trace, WorkloadTrace) and trace.name == regime
            values = trace.values
            assert values.shape == (1800,) and np.all(np.isfinite(values)) and np.all(values >= 0)
            assert type(generator_seed) is int and 0 <= generator_seed < 2 ** 32
            frozen.seeded_bursty_poisson(seed=generator_seed, horizon=10)  # accepted by the frozen generator
            if regime == "seeded_bursty_poisson":
                assert trace.params["seed"] == generator_seed
            # (a) the same (workload_seed, attempt) pair reproduces the seed and a byte-identical trace
            again, again_seed = workloads.draw_trace(workload_seed, attempt, regime)
            assert again_seed == generator_seed and again.values.tobytes() == values.tobytes()
            assert again.sha256 == trace.sha256
    # (b) different attempts derive distinct SeedSequence streams, and fixtures give distinct Poisson traces
    fixture = TEST_WORKLOAD + 2_000
    states = [tuple(ss.generate_state(4).tolist()) for a in range(5) for ss in workloads.derive_streams(fixture, a)]
    assert len(set(states)) == 10
    poisson = [workloads.draw_trace(fixture, a, "seeded_bursty_poisson")[0].sha256 for a in range(5)]
    assert len(set(poisson)) == 5
    # (c) across retries the recorded workload_seed stays the allocated identity
    first, _ = workloads.draw_trace(fixture, 0, "constant")
    reference = workloads.Reference(frozenset({first.sha256}))
    trace, record = workloads.guarded_draw(fixture, "constant", reference)
    assert record.workload_seed == fixture and record.attempt == 1 and trace.sha256 != first.sha256
    assert record.rejections[0]["attempt"] == 0 and record.rejections[0]["sha256"] == first.sha256
    assert record.generator_seed == workloads.generator_seed_for(fixture, 1)


def test_at_wrk_2_seed_ranges_are_disjoint_and_offsets_stay_in_range():
    ranges = list(seeds.RANGES.items())
    for (name_a, (low_a, high_a)), (name_b, (low_b, high_b)) in itertools.combinations(ranges, 2):
        assert high_a < low_b or high_b < low_a, (name_a, name_b)
    assert seeds.RANGES["workload_heldout_canonical"] == (42, 42)
    cases = {"final": ((10_000, 10_999), 10_000, "workload_training", "reset_training"),
             "tuning": ((11_000, 11_999), 10_000, "workload_training", "reset_training"),
             "test": ((12_000, 12_999), 500, "workload_test", "reset_test")}
    offsets = set()
    for kind, ((low, high), episodes, workload_range, reset_range) in cases.items():
        for s, e in itertools.product((low, low + 1, high), (0, 1, episodes - 1)):
            assert seeds.run_kind(s) == kind
            assert seeds.in_range(workload_range, seeds.training_workload_seed(s, e))
            assert seeds.in_range(reset_range, seeds.training_reset_seed(s, e))
            offsets.add((kind, seeds.episode_offset(s, e)))
        with pytest.raises(ValueError):
            seeds.episode_offset(low, episodes)
        with pytest.raises(ValueError):
            seeds.episode_offset(low, -1)
    assert seeds.episode_offset(10_999, 9_999) == 9_999_999 < seeds.episode_offset(11_000, 0) == 10_000_000
    assert seeds.training_workload_seed(11_999, 9_999) == 119_999_999
    for bad in (9_999, 13_000, 42, True):
        with pytest.raises(ValueError):
            seeds.run_kind(bad)
    for i in range(21):
        assert seeds.in_range("workload_validation", seeds.validation_workload_seed(i))
        assert seeds.in_range("reset_validation", seeds.validation_reset_seed(i))
    with pytest.raises(ValueError):
        seeds.validation_workload_seed(21)


def test_at_wrk_3_hashes_are_disjoint_and_the_leakage_guard_redraws_a_planted_near_duplicate(tmp_path):
    heldout = [trace for _, trace in workloads.heldout_suite()]
    assert len(heldout) == 25
    test_hashes = {trace.sha256 for trace in heldout}
    validation = workloads.validation_suite()
    validation_hashes = {trace.sha256 for trace, _ in validation}
    assert len(validation_hashes) == 21 and not validation_hashes & test_hashes
    for (trace, record), i in zip(validation, range(21)):
        assert record.workload_seed == 200_000_000 + i and trace.name == workloads.REGIMES[i % 7]
    training_hashes = set()
    for training_seed, episodes in ((10_000, 2_880), (11_000, 960), (11_001, 960)):
        for e in range(episodes):
            trace, record = workloads.training_episode(training_seed, e)
            assert record.workload_seed == seeds.training_workload_seed(training_seed, e)
            training_hashes.add(trace.sha256)
    assert not training_hashes & (validation_hashes | test_hashes)
    # Same-generator held-out near-duplicates are never drawn for training.
    for trace in heldout:
        assert workloads.rejection_reason(trace, workloads.training_reference()) is not None

    # Plant a near-duplicate (3 req/s away) of training episode 0 of seed 11_000 as a held-out trace.
    original, record = workloads.training_episode(11_000, 0)
    planted = WorkloadTrace(original.name, {"planted": True}, original.values + 3.0)
    reference = workloads.reference_from(tuple(heldout) + tuple(t for t, _ in validation), tuple(heldout) + (planted,))
    trace, redrawn = workloads.training_episode(11_000, 0, reference)
    assert redrawn.workload_seed == record.workload_seed and redrawn.attempt == record.attempt + 1
    assert trace.sha256 != original.sha256 and len(redrawn.rejections) == record.attempt + 1
    rejection = redrawn.rejections[-1]
    assert rejection["attempt"] == record.attempt and rejection["sha256"] == original.sha256
    assert "mean absolute difference 3.000" in rejection["reason"]
    logged = redrawn.as_dict()
    assert {"workload_seed", "attempt", "generator_seed"} <= set(logged)

    # The run log records all three seed fields for every episode.
    result = train("m1_mlp_w1", 12_000, GRID_BY_ID["H1"], 1, tmp_path, settings=SETTINGS2, validate=False)
    assert len(result["trace_log"]) == 2
    for row in result["trace_log"]:
        assert {"workload_seed", "attempt", "generator_seed", "sha256", "reset_seed"} <= set(row)
        assert type(row["generator_seed"]) is int


def test_at_wrk_4_one_training_seed_gives_identical_trace_sequences_for_all_models(tmp_path):
    sequences = {}
    for model_id in ALL_MODELS:
        result = train(model_id, 12_001, GRID_BY_ID["H1"], 2, tmp_path / model_id, settings=SETTINGS2, validate=False)
        sequences[model_id] = [(row["episode"], row["sha256"], row["reset_seed"]) for row in result["trace_log"]]
    expected = [(e, workloads.training_episode(12_001, e)[0].sha256, seeds.training_reset_seed(12_001, e))
                for e in range(4)]
    assert all(sequence == expected for sequence in sequences.values())
    other = [workloads.training_episode(12_002, e)[0].sha256 for e in range(4)]
    assert other != [sha for _, sha, _ in expected]
