"""Tests for the imitation pilot. Run with check_headroom.py (same command)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from headroom import fast, pilot
from rl import evaluate, seeds as seeds2
from rl.models import FrameWindows, build_agent
from rl3 import seeds as seeds3
from rl3 import workloads as workloads3
from sim.baselines import SimHPABaseline
from sim.config import SimulatorConfig
from sim.env import MicroserviceMeshEnv

TEACHER = pilot.Teacher(lookahead=24, target=0.8, know_future=False)
VALUES = pilot.trace_for(pilot.TEST_SEEDS.start + 3, "flash_crowd").values


def agent_for(model_id, seed=0):
    return build_agent(model_id, torch.Generator().manual_seed(seed))


def test_following_the_teacher_is_the_planner():
    for future in (False, True):
        teacher = dataclasses.replace(TEACHER, know_future=future)
        run = fast.planner(VALUES, future, teacher.lookahead, teacher.target)
        best, regret = pilot.teach(VALUES, run.approved, teacher)
        assert np.array_equal(best, run.approved)
        assert (regret >= 0).all()
        steps, services = np.indices(best.shape)
        assert not regret[steps[1:], services[1:], best[1:] + 1].any()


@pytest.mark.parametrize("know_future", [False, True])
def test_regret_is_the_cost_difference_in_the_frozen_simulator(know_future):
    """Replay to a decision, take the action, then let the frozen HPA rule finish the lookahead."""
    teacher = dataclasses.replace(TEACHER, know_future=know_future)
    rng = np.random.default_rng(0)
    proposals = rng.choice([-1, 0, 1, 2], size=(360, 4), p=(0.3, 0.4, 0.2, 0.1)).astype(np.int32)
    best, regret = pilot.teach(VALUES, proposals, teacher)

    def rollout(step, action):
        values = np.array(VALUES)
        if not know_future:
            values[step * 5:] = values[(step - 1) * 5: step * 5].mean()
        env, rule, total = MicroserviceMeshEnv(values), SimHPABaseline(teacher.target), 0.0
        observation, _ = env.reset(seed=0)
        for k in range(min(step + teacher.lookahead, 360)):
            move = proposals[k] if k < step else action if k == step else rule.propose(observation, SimulatorConfig(), k)
            observation, reward, *_ = env.step(env.shield.approve(tuple(int(v) for v in move)))
            total -= reward if k >= step else 0.0
        return total

    checked = 0
    for step in (40, 137, 250):
        lowest = rollout(step, best[step])
        for service in range(4):
            for choice in range(4):
                action = best[step].copy()
                action[service] = choice - 1
                assert regret[step, service, choice] == pytest.approx(rollout(step, action) - lowest, abs=1e-8)
                checked += regret[step, service, choice] > 1e-6
    assert checked > 10


def test_teacher_without_the_future_cannot_see_the_future():
    changed = np.array(VALUES)
    changed[1000:] += 137.0
    proposals = np.zeros((360, 4), np.int32)
    (a, p), (b, q) = (pilot.teach(v, proposals, TEACHER) for v in (VALUES, changed))
    assert np.array_equal(a[:201], b[:201]) and np.array_equal(p[:201], q[:201])
    assert not np.array_equal(p, q)


def test_pilot_seeds_are_new_and_its_traces_touch_no_evaluation_trace():
    ranges = [pilot.DEV_SEEDS, pilot.TRAIN_SEEDS, pilot.TEST_SEEDS]
    taken = [(low, high) for table in (seeds2.RANGES, seeds3.RANGES) for low, high in table.values()]
    for block in ranges:
        assert all(block.stop <= low or block.start > high for low, high in taken)
        assert all(block is other or block.stop <= other.start or other.stop <= block.start for other in ranges)
    used = [pilot.train_seed(run, episode) for run in (0, 1, 2) for episode in (0, pilot.EPISODES_PER_RUN - 1)]
    assert len(set(used)) == 6 and all(seed in pilot.TRAIN_SEEDS for seed in used)
    closed = workloads3.closed_sha256() | {trace.sha256 for trace, _ in evaluate.validation_entries()}
    drawn = [trace.sha256 for trace in pilot.dev_traces()]
    assert len(set(drawn)) == len(drawn) and not closed & set(drawn)


@pytest.mark.parametrize("model_id", ["m2_mlp_w8", "m4_gatv2_gru"])
def test_rollout_matches_the_project_evaluation_path(model_id):
    """The states the network is trained on are the ones it meets under the frozen runner."""
    agent = agent_for(model_id, seed=3)
    trace = pilot.trace_for(pilot.TEST_SEEDS.start + 1, "step_jump")
    episode = pilot.roll(agent, trace.values)
    cost, metrics = evaluate.episode_cost(pilot.controller(agent, 3), trace, 0)
    assert episode.cost == pytest.approx(cost, rel=1e-12)
    assert metrics["total_scaling_events"] > 0
    with torch.no_grad():
        logits = pilot.forward(agent, episode.obs[None])[0]
    assert np.array_equal(logits[1:].argmax(-1).numpy() - 1, episode.proposals[1:])
    assert not episode.proposals[0].any()


def test_hpa_mixture_rolls_out_the_rule():
    agent = agent_for("m2_mlp_w8")
    episode = pilot.roll(agent, VALUES, rule_share=1.0, rule_target=0.75)
    assert episode.cost == pytest.approx(fast.hpa(VALUES, 0.75).cost, rel=1e-10)


@pytest.mark.parametrize("model_id", ["m2_mlp_w8", "m3_gatv2_w8", "m4_gatv2_gru"])
def test_training_learns_the_labels_and_is_deterministic(model_id):
    settings = dataclasses.replace(pilot.Settings(), model_id=model_id, learning_rate=1e-3)

    def fit():
        agent = agent_for(model_id)
        data = pilot.Dataset()
        episode = pilot.roll(agent, VALUES, rule_share=1.0)
        _, regret = pilot.teach(VALUES, episode.proposals, TEACHER)
        data.add(episode.obs, regret, weight=1.0)
        optimizer = torch.optim.Adam(agent.actor.parameters(), lr=settings.learning_rate)
        rng = np.random.default_rng(0)
        losses = [pilot.train_epoch(agent, optimizer, data, settings, rng) for _ in range(60)]
        return losses, pilot.parameters_sha256(agent)

    (first, digest), (_, again) = fit(), fit()
    assert first[-1] < 0.5 * first[0]
    assert digest == again


def test_copying_loss_ignores_ties_and_keeps_its_gradient_when_the_network_is_sure_and_wrong():
    settings = dataclasses.replace(pilot.Settings(), copy_share=1.0, tolerance=1e-4)
    regret = torch.tensor([[[0.0, 0.0, 0.01, 0.02]]]).expand(1, 4, 4)

    def loss(*logits):
        z = torch.tensor([[list(logits)]]).expand(1, 4, 4).clone().requires_grad_()
        value = pilot.loss_of(z, regret, settings)
        value.backward()
        return value.item(), z.grad.abs().max().item()

    assert loss(30.0, 0.0, 0.0, 0.0)[0] == pytest.approx(0.0, abs=1e-6)
    assert loss(0.0, 30.0, 0.0, 0.0)[0] == pytest.approx(0.0, abs=1e-6)
    wrong, gradient = loss(0.0, 0.0, 0.0, 30.0)
    assert wrong > 10 and gradient > 0.1


def test_training_windows_are_the_ones_the_network_sees_when_it_acts():
    data = pilot.Dataset()
    rng = np.random.default_rng(0)
    for _ in range(3):
        data.add(rng.random((360, 5, 9), np.float32), np.zeros((360, 4, 4)), 1.0)
    episodes, steps = np.array([0, 2, 1, 2]), np.array([1, 5, 100, 359])
    batch = pilot.windows_at(data.padded(8), episodes, steps, 8)
    for row, episode, step in zip(batch, episodes, steps):
        live = FrameWindows(1, 8)
        for k in range(step + 1):
            seen = live.push(data.obs[episode][k][None])
        assert np.array_equal(row, seen[0])


def test_validation_waits_for_every_run_and_happens_once(tmp_path):
    with pytest.raises(FileNotFoundError):
        pilot.validate(tmp_path)
    assert not (tmp_path / "validation.json").exists()
    (tmp_path / "validation.json").write_text("{}")
    with pytest.raises(FileExistsError):
        pilot.validate(tmp_path)
