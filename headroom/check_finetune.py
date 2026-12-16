"""Tests for the PPO fine-tuning step. Run with the other check files (same command)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from headroom import fast, finetune, pilot
from rl.models import build_agent

SMALL = dataclasses.replace(finetune.Settings(), iterations=3, warmup=2, episodes=4, checkpoint_every=1)


@pytest.fixture(scope="module")
def start():
    return build_agent("m4_gatv2_gru", torch.Generator().manual_seed(0))


def actor_bytes(agent):
    return pilot.parameters_sha256(agent)


def test_training_traces_are_new_for_every_run():
    used = [finetune.episode_seed(run, i) for run in (0, 1, 2) for i in range(finetune.Settings().total_episodes)]
    copied = {pilot.train_seed(run, e) for run in range(20)
              for e in range(pilot.Settings().rounds * pilot.Settings().episodes_per_round)}
    assert len(set(used)) == len(used)
    assert not copied & set(used)
    assert all(seed in pilot.TRAIN_SEEDS for seed in used)


def test_rewards_count_each_trace_in_proportion_to_its_own_cost(start):
    buffer, traces = finetune.collect(start, SMALL, run=0, iteration=0, generator=torch.Generator().manual_seed(1))
    assert len({trace.name for trace in traces}) == 4
    for column, trace in enumerate(traces):
        cost = fast.replay(trace.values, buffer.a_raw[:, column].astype(np.int32)).cost
        assert -buffer.reward[:, column].sum() / 360 == pytest.approx(cost / fast.hpa(trace.values, 0.75).cost, rel=1e-9)


def test_warmup_trains_the_critic_and_leaves_the_policy_alone(start, tmp_path):
    settings = dataclasses.replace(SMALL, iterations=0, warmup=3)
    agent, history = finetune.train(start, settings, run=0, path=tmp_path / "a.pt")
    assert actor_bytes(agent) == actor_bytes(start)
    assert history[-1]["value_loss"] < history[0]["value_loss"]


def test_fine_tuning_changes_the_policy_but_not_the_network_it_started_from(start, tmp_path):
    before = actor_bytes(start)
    agent, history = finetune.train(start, SMALL, run=0, path=tmp_path / "a.pt")
    assert actor_bytes(start) == before != actor_bytes(agent)
    assert len(history) == SMALL.warmup + SMALL.iterations


def test_an_interrupted_run_continues_to_the_same_network(start, tmp_path):
    whole, _ = finetune.train(start, SMALL, run=1, path=tmp_path / "whole.pt")

    class Interrupted(Exception):
        pass

    def stop(entry):
        if entry["iteration"] == 3:
            raise Interrupted

    with pytest.raises(Interrupted):
        finetune.train(start, SMALL, run=1, path=tmp_path / "cut.pt", log=stop)
    resumed, history = finetune.train(start, SMALL, run=1, path=tmp_path / "cut.pt")
    assert [entry["iteration"] for entry in history] == [0, 1, 2, 3, 4]
    for (name, a), b in zip(whole.state_dict().items(), resumed.state_dict().values(), strict=True):
        assert torch.equal(a, b), name


def test_a_checkpoint_from_other_settings_is_refused(start, tmp_path):
    finetune.train(start, SMALL, run=1, path=tmp_path / "a.pt")
    with pytest.raises(ValueError, match="different"):
        finetune.train(start, dataclasses.replace(SMALL, learning_rate=9e-4), run=1, path=tmp_path / "a.pt")
