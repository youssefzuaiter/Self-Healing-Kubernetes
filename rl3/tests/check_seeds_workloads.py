"""AT3-SEED-1, AT3-WRK-1, AT3-WRK-2: Stage 3 seed ranges, the sealed suite and the leakage reference."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from rl import seeds as seeds2
from rl import workloads as workloads2
from rl3 import seeds, workloads
from sim.workloads import WorkloadTrace

# SHA-256 of the 28 sealed trace SHA-256 values joined by newlines, recorded when the suite
# was first built (SPEC_04 Section 4.3). The sealed suite must never change.
SEALED_SUITE_DIGEST = "11fbb40d3af888e6d660c2c7c63a8c9d6a685255b3f6c36aab300e91f999a22e"


def test_at3_seed_1_stage3_scheme_offsets_match_section_4_1():
    s3 = workloads.STAGE3
    assert s3.workload_seed(13_001, 5) == 130_010_005  # screening: 10_000_000 + 1 * 10_000 + 5
    assert s3.reset_seed(13_001, 5) == 430_010_005
    assert s3.workload_seed(14_002, 7) == 120_020_007  # final: 2 * 10_000 + 7
    assert s3.reset_seed(14_002, 7) == 420_020_007
    assert s3.workload_seed(15_003, 4) == 710_001_504  # test: 3 * 500 + 4
    assert s3.reset_seed(15_003, 4) == 710_501_504
    for bad_seed in (10_000, 11_000, 12_000, 16_000, 12_999):
        with pytest.raises(ValueError):
            s3.workload_seed(bad_seed, 0)
    with pytest.raises(ValueError):
        s3.workload_seed(14_000, 10_000)
    with pytest.raises(ValueError):
        s3.workload_seed(15_000, 500)


def test_at3_seed_1_ranges_are_disjoint_from_each_other_and_from_stage2():
    named = [("rl3." + k, v) for k, v in seeds.RANGES.items()] + [("rl." + k, v) for k, v in seeds2.RANGES.items()]
    for i, (name_a, (low_a, high_a)) in enumerate(named):
        for name_b, (low_b, high_b) in named[i + 1:]:
            if name_a.startswith("rl.") and name_b.startswith("rl."):
                continue  # Stage 2's own ranges are SPEC_03's business
            assert high_a < low_b or high_b < low_a, f"{name_a} overlaps {name_b}"


def test_at3_seed_1_stage2_scheme_reproduces_spec03_and_accepts_only_test_seeds():
    s2 = workloads.STAGE2
    assert s2.workload_seed(12_000, 3) == 700_000_003
    assert s2.reset_seed(12_000, 3) == 700_500_003
    trace, record = s2.training_episode(12_000, 3)
    expected, expected_record = workloads2.training_episode(12_000, 3)
    assert trace.sha256 == expected.sha256 and record == expected_record
    for bad_seed in (10_000, 11_000, 13_000, 14_000, 15_000):
        with pytest.raises(ValueError):
            s2.workload_seed(bad_seed, 0)


def test_at3_seed_1_training_paths_refuse_sealed_workload_seeds():
    for i in (0, 13, 27):
        with pytest.raises(ValueError):
            workloads.draw_training_trace(800_000_000 + i, "constant")
    with pytest.raises(ValueError):
        seeds.require_not_sealed(800_000_999)
    seeds.require_not_sealed(130_000_000)  # a training seed passes


def test_at3_wrk_1_sealed_suite_has_28_traces_in_family_order_with_a_fixed_digest():
    suite = workloads.sealed_suite()
    assert [trace_id for trace_id, _, _ in suite] == [f"SEAL-{i:02d}" for i in range(28)]
    regimes = ("constant", "step_jump", "gradual_ramp", "flash_crowd", "burst_and_drop", "db_bottleneck",
               "seeded_bursty_poisson")
    for i, (_, trace, record) in enumerate(suite):
        assert record.regime == regimes[i % 7] and trace.name == regimes[i % 7]
        assert record.workload_seed == 800_000_000 + i
        assert trace.values.shape == (1800,)
    digest = hashlib.sha256("\n".join(trace.sha256 for _, trace, _ in suite).encode()).hexdigest()
    assert digest == SEALED_SUITE_DIGEST


def test_at3_wrk_1_sealed_traces_avoid_validation_and_stage2_heldout_traces():
    others = [trace for trace, _ in workloads2.validation_suite()] + [t for _, t in workloads2.heldout_suite()]
    for _, trace, _ in workloads.sealed_suite():
        for other in others:
            assert trace.sha256 != other.sha256
            if other.name == trace.name:
                assert float(np.mean(np.abs(trace.values - other.values))) >= 10.0


def _shifted(trace: WorkloadTrace, shift: float) -> WorkloadTrace:
    return WorkloadTrace(trace.name, {"shifted": shift}, np.asarray(trace.values) + shift)


def test_at3_wrk_2_training_reference_rejects_sealed_heldout_and_validation_copies():
    reference = workloads.training_reference()
    sealed_constant = workloads.sealed_suite()[0][1]
    validation_trace = workloads2.validation_suite()[0][0]
    heldout_trace = dict(workloads2.heldout_suite())["CANON-constant"]
    for exact in (sealed_constant, validation_trace, heldout_trace):
        assert workloads2.rejection_reason(exact, reference) is not None
    # Near-duplicates (mean absolute difference 5 req/s) of sealed and held-out traces are rejected ...
    assert workloads2.rejection_reason(_shifted(sealed_constant, 5.0), reference) is not None
    assert workloads2.rejection_reason(_shifted(heldout_trace, 5.0), reference) is not None
    # ... but a near-duplicate of a validation trace is not: validation counts for exact matches only.
    assert workloads2.rejection_reason(_shifted(validation_trace, 5.0), reference) is None
    # 15 req/s away from the sealed ramp, and at least 10 req/s from every other reference ramp, is
    # no longer a near-duplicate.
    sealed_ramp = workloads.sealed_suite()[2][1]
    far = _shifted(sealed_ramp, 15.0)
    ramps = [t for t in workloads.sealed_traces() + workloads.heldout_traces() if t.name == "gradual_ramp"]
    assert min(float(np.mean(np.abs(far.values - t.values))) for t in ramps) >= 10.0  # fixture precondition
    assert workloads2.rejection_reason(far, reference) is None
