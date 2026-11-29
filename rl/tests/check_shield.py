"""AT-SHD-1..5: shield-in-the-loop semantics (SPEC_03 Section 3.1)."""
from __future__ import annotations

import ast
import copy
import dataclasses
from collections import Counter

import numpy as np
import torch

import rl.collector
import rl.ppo
from rl.controllers import RLController
from rl.policy import joint_log_prob
from rl.ppo import ppo_update, prepare_rollout, make_optimizer
from rl.settings import GRID_BY_ID, PPOSettings, model_spec
from rl.tests.helpers import (HP, SETTINGS2, assert_same_losses_and_grads, epoch_losses_and_grads, make_agent,
                              module_tree, rollout, smoke_traces)
from rl.train import adapter_params
from sim.config import SimulatorConfig
from sim.env import MicroserviceMeshEnv
from sim.runner import run_episode
from sim.shield import SafetyShield

CFG = SimulatorConfig()


def forced_agent(choice=None):
    """Model 1 whose actor puts all mass on ``choice[i]`` for head ``i``; ``None`` gives a uniform policy."""
    agent = make_agent("m1_mlp_w1")
    with torch.no_grad():
        agent.actor.output.weight.zero_()
        bias = torch.zeros(4, 4)
        if choice is not None:
            bias.fill_(-20.0)
            for head, index in enumerate(choice):
                bias[head, index] = 20.0
        agent.actor.output.bias.copy_(bias.reshape(-1))
    return agent


def recording_factory(log):
    def factory(values, config):
        env = MicroserviceMeshEnv(traffic_trace=values, config=config)
        original = env.shield.approve

        def approve(raw):
            before = (env.desired, env.cooldown, env.cluster_occupancy, tuple(raw))
            token = original(raw)
            log.append((before, token.deltas))
            return token

        env.shield.approve = approve
        return env
    return factory


def test_at_shd_1_forced_overrides_store_log_prob_of_a_raw_and_record_the_difference():
    kinds = Counter()
    choices = [None, (3, 3, 3, 3), (0, 0, 0, 0), (3, 0, 3, 0)]
    for start, choice in enumerate(choices):
        agent, log = forced_agent(choice), []
        buffer = rollout(agent, start=3 + start, env_factory=recording_factory(log))
        assert np.array_equal(buffer.a_raw, buffer.action_index + CFG.action_min)
        assert np.array_equal(buffer.override_mask, buffer.a_raw != buffer.a_approved)
        for (desired, cooldown, _, raw), approved in log:
            for i in range(4):
                if raw[i] == approved[i]:
                    continue
                if raw[i] < 0 and cooldown[i] > 0:
                    kinds["cooldown"] += 1
                elif raw[i] < 0 and desired[i] <= CFG.min_replicas[i]:
                    kinds["bounds"] += 1
                elif raw[i] > 0 and desired[i] + approved[i] >= CFG.max_replicas[i]:
                    kinds["bounds"] += 1
                elif raw[i] > 0:
                    kinds["quota"] += 1
        prepared = prepare_rollout(buffer, agent, SETTINGS2)
        keep = prepared.train_mask.reshape(-1)
        with torch.no_grad():
            logits = agent.actor(prepared.windows[keep])
            raw_lp = joint_log_prob(logits, prepared.action_index.reshape(-1, 4)[keep])
            approved_lp = joint_log_prob(logits, torch.from_numpy(buffer.a_approved - CFG.action_min).reshape(-1, 4)[keep])
        stored = prepared.old_log_prob.reshape(-1)[keep]
        torch.testing.assert_close(stored, raw_lp, rtol=0, atol=1e-5)
        overridden = torch.from_numpy(buffer.override_mask.any(axis=-1).reshape(-1))[keep]
        assert int(overridden.sum()) > 100
        if choice is not None:  # under a forced policy the approved action is far less likely than a_raw
            assert bool((raw_lp[overridden] - approved_lp[overridden] > 10.0).all())
    assert kinds["bounds"] > 0 and kinds["cooldown"] > 0 and kinds["quota"] > 0, kinds


def test_at_shd_2_diagnostic_fields_never_change_losses_or_gradients():
    rng = np.random.default_rng(22)
    for model_id in ("m1_mlp_w1", "m4_gatv2_gru"):
        agent = make_agent(model_id)
        buffer = rollout(agent)
        expected = epoch_losses_and_grads(agent, prepare_rollout(buffer, agent, SETTINGS2))
        changed = copy.deepcopy(buffer)
        changed.a_approved = rng.integers(-50, 50, size=buffer.a_approved.shape)
        changed.override_mask = rng.random(buffer.override_mask.shape) < 0.5
        changed.fallback_count = np.full(buffer.fallback_count.shape, 10 ** 9)
        assert_same_losses_and_grads(expected, epoch_losses_and_grads(agent, prepare_rollout(changed, agent, SETTINGS2)))


def class_spies(monkeypatch):
    calls = []
    original_approve, original_step = SafetyShield.approve, MicroserviceMeshEnv.step

    def approve(self, raw):
        calls.append(("approve", id(self), raw))
        return original_approve(self, raw)

    def step(self, token):
        calls.append(("step", id(self.shield), None))
        return original_step(self, token)

    monkeypatch.setattr(SafetyShield, "approve", approve)
    monkeypatch.setattr(MicroserviceMeshEnv, "step", step)
    return calls


def check_alternation(calls, episodes):
    per_shield = {}
    for kind, shield, _ in calls:
        per_shield.setdefault(shield, []).append(kind)
    assert len(per_shield) == episodes
    for kinds in per_shield.values():
        assert kinds == ["approve", "step"] * CFG.control_horizon


def adapter(model_id):
    params = adapter_params(model_spec(model_id), GRID_BY_ID["H1"], PPOSettings(), 12_000, 0, "0" * 64, "0" * 64, "x")
    return RLController(make_agent(model_id), params)


def test_at_shd_3_exactly_one_approve_per_step_in_the_collector_and_through_run_episode(monkeypatch):
    calls = class_spies(monkeypatch)
    rollout(make_agent("m3_gatv2_w8"))
    check_alternation(calls, 2)
    calls.clear()
    for model_id in ("m1_mlp_w1", "m4_gatv2_gru"):
        run_episode(adapter(model_id), smoke_traces(1, start=4)[0], seed=0)
    check_alternation(calls, 2)


def test_at_shd_4_proposals_are_four_plain_ints_and_fallbacks_stay_zero(monkeypatch):
    calls = class_spies(monkeypatch)
    buffer = rollout(forced_agent(None))
    manifest = run_episode(adapter("m2_mlp_w8"), smoke_traces(1, start=5)[0], seed=0)
    proposals = [raw for kind, _, raw in calls if kind == "approve"]
    assert len(proposals) == 3 * CFG.control_horizon
    for raw in proposals:
        assert type(raw) is tuple and len(raw) == 4 and all(type(x) is int for x in raw)
        assert all(CFG.action_min <= x <= CFG.action_max for x in raw)
    assert not buffer.fallback_count.any()
    assert manifest["metrics"]["shield_fallback_count"] == 0


class Poison:
    """A diagnostic field that fails on any use."""

    def __getattr__(self, name):
        raise AssertionError(f"the loss path read a diagnostic field ({name})")

    def __getitem__(self, key):
        raise AssertionError("the loss path indexed a diagnostic field")

    def __array__(self, *args, **kwargs):
        raise AssertionError("the loss path converted a diagnostic field")

    def __iter__(self):
        raise AssertionError("the loss path iterated a diagnostic field")

    def __bool__(self):
        raise AssertionError("the loss path tested a diagnostic field")


def test_at_shd_5_the_loss_code_never_evaluates_a_log_prob_of_an_approved_action(monkeypatch):
    # Static: the loss modules never name an approved action; the collector scores only sampled indices.
    for module in ("rl/ppo.py", "rl/policy.py"):
        for node in ast.walk(module_tree(module)):
            text = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
            assert "approved" not in text.lower() and "override" not in text.lower(), (module, text)
    for node in ast.walk(module_tree("rl/collector.py")):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "joint_log_prob":
            assert ast.unparse(node.args[1]) == "sampled"

    # Dynamic: every action given to joint_log_prob is a sampled index, never an approved one.
    recorded = {"collector": [], "ppo": []}
    for module, key in ((rl.collector, "collector"), (rl.ppo, "ppo")):
        def spy(logits, action_index, key=key):
            recorded[key].append(action_index.detach().clone())
            return joint_log_prob(logits, action_index)
        monkeypatch.setattr(module, "joint_log_prob", spy)
    for model_id, choice in (("m1_mlp_w1", (3, 3, 3, 3)), ("m4_gatv2_gru", None)):
        recorded["collector"].clear()
        recorded["ppo"].clear()
        agent = forced_agent(choice) if model_id == "m1_mlp_w1" else make_agent(model_id)
        buffer = rollout(agent)
        collected = torch.stack(recorded["collector"])  # one call per step k >= 1
        assert torch.equal(collected, torch.from_numpy(buffer.action_index[1:]))
        approved_index = torch.from_numpy(buffer.a_approved[1:] - CFG.action_min)
        overridden = torch.from_numpy(buffer.override_mask[1:])
        assert bool(overridden.any()) and not torch.equal(collected[overridden], approved_index[overridden])

        # The update runs with every diagnostic field poisoned, and scores only stored sampled actions.
        poisoned = dataclasses.replace(buffer, a_approved=Poison(), override_mask=Poison(), fallback_count=Poison())
        prepared = prepare_rollout(poisoned, agent, SETTINGS2)
        settings = PPOSettings(n_envs=2, epochs=1)
        ppo_update(agent, make_optimizer(agent, HP, settings), prepared, HP, settings, np.random.default_rng(0))
        used = Counter(tuple(row) for batch in recorded["ppo"] for row in batch.reshape(-1, 4).tolist())
        stored = Counter(tuple(row) for row in buffer.action_index[buffer.train_mask].tolist())
        assert used == stored
