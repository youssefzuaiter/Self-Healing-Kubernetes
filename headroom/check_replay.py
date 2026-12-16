"""The replay's two ways of describing a controller must agree on every column."""
import numpy as np
import pytest

from headroom import fast, replay, retrain


@pytest.mark.parametrize("index", range(7))  # one trace of each type
def test_the_same_rule_reads_the_same_either_way(index):
    trace = retrain.traces("dev")[index]
    frozen = replay.from_controller(replay.SimHPABaseline(), trace)
    schedule = replay.from_schedule(fast.hpa(trace.values), trace)
    assert len(frozen) == len(replay.COLUMNS)
    np.testing.assert_allclose(schedule, frozen, rtol=1e-12)


def test_the_parts_add_up_to_the_cost():
    cost, *parts = replay.from_controller(replay.ConstQuotaReference(), retrain.traces("dev")[1])[1:5]
    assert cost == pytest.approx(sum(parts), rel=1e-12)


def test_the_ppo_networks_are_the_ten_final_ones():
    assert [r["config_id"] for r in replay.ppo_runs()] == ["H1"] * 10
