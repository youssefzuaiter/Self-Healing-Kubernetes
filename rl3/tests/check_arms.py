"""AT3-ARM-1..6 and AT3-FRZ-4 for agents and controllers: the training arms of SPEC_04 Section 3."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from rl import checkpoint as checkpoint2
from rl import evaluate, ppo
from rl.controllers import RLController
from rl.models import build_agent
from rl.policy import greedy, joint_entropy, sample
from rl.settings import GRID_BY_ID, HOLD_INDEX, PPOSettings
from rl3 import arms, reward, settings
from rl3.controllers import RL3Controller, adapter_params
from rl3.tests.helpers import TEST_SEED, generator, policy_logits, rollout, range_trace
from sim.baselines import StaticBaseline
from sim.config import SimulatorConfig
from sim.runner import run_episode

MODELS = ("m4_gatv2_gru", "m3_gatv2_w8_selfloop")
FLOAT32_LN_14_OVER_3 = 1.5404450893402100  # float32(ln(14 / 3)), hand-checked


def head(agent):
    return agent.actor.head.output


@pytest.mark.parametrize("model_id", MODELS)
def test_at3_arm_1_f1_never_samples_or_selects_plus_two_even_when_its_raw_logit_is_largest(model_id):
    agent = arms.build_agent3(model_id, "F1", generator())
    with torch.no_grad():
        head(agent).bias[3] = 50.0  # the raw +2 logit now dominates every head
    logits = policy_logits(agent, rollout(agent, count=2))[1:].reshape(-1, 4, 4)
    assert logits.shape[0] >= 700
    draws = sample(logits.repeat(4, 1, 1)[: 2_500], torch.Generator().manual_seed(7))  # 2,500 x 4 heads
    assert draws.numel() == 10_000 and int((draws == 3).sum()) == 0
    assert int((greedy(logits) == 3).sum()) == 0
    assert float(torch.softmax(logits, -1)[..., 3].max()) == 0.0
    entropy = joint_entropy(logits)
    assert bool(torch.isfinite(entropy).all()) and float(entropy.max()) <= 4 * math.log(3) + 1e-6


@pytest.mark.parametrize("model_id", MODELS)
def test_at3_arm_1_f1_ppo_update_leaves_the_plus_two_output_row_bit_identical(model_id):
    agent = arms.build_agent3(model_id, "F1", generator())
    weight_before, bias_before = head(agent).weight[3].detach().clone(), head(agent).bias[3].detach().clone()
    others_before = head(agent).weight[:3].detach().clone()
    settings2 = PPOSettings(n_envs=2)
    prepared = ppo.prepare_rollout(rollout(agent, count=2), agent, settings2)
    hp = GRID_BY_ID[settings.MODELS[model_id]]
    ppo.ppo_update(agent, ppo.make_optimizer(agent, hp, settings2), prepared, hp, settings2,
                   np.random.default_rng(0))
    assert torch.equal(head(agent).weight[3], weight_before) and torch.equal(head(agent).bias[3], bias_before)
    assert not torch.equal(head(agent).weight[:3], others_before)  # the other rows did learn


@pytest.mark.parametrize("model_id", MODELS)
@pytest.mark.parametrize("arm_id", ("F0", "F2"))
def test_at3_arm_2_unmasked_arms_equal_the_stage2_agent(model_id, arm_id):
    stage3 = arms.build_agent3(model_id, arm_id, generator())
    stage2 = build_agent(model_id, generator())
    buffer = rollout(stage2, count=2)
    assert torch.equal(policy_logits(stage3, buffer), policy_logits(stage2, buffer))
    assert checkpoint2.parameters_sha256(stage3) == checkpoint2.parameters_sha256(stage2)


@pytest.mark.parametrize("model_id", MODELS)
def test_at3_arm_2_f1_changes_only_the_plus_two_logit(model_id):
    masked = arms.build_agent3(model_id, "F1", generator())
    plain = build_agent(model_id, generator())
    buffer = rollout(plain, count=2)
    a, b = policy_logits(masked, buffer), policy_logits(plain, buffer)
    assert torch.equal(a[..., :3], b[..., :3])
    assert float(a[..., 3].max()) < -1e8


@pytest.mark.parametrize("model_id", MODELS)
def test_at3_arm_3_f3_sets_only_the_hold_bias_and_starts_near_seventy_percent_hold(model_id):
    f3 = arms.build_agent3(model_id, "F123", generator())
    f1 = arms.build_agent3(model_id, "F1", generator())
    bias = head(f3).bias.detach()
    assert float(bias[HOLD_INDEX]) == FLOAT32_LN_14_OVER_3
    assert [float(bias[j]) for j in (0, 2, 3)] == [0.0, 0.0, 0.0]
    p3, p1 = dict(f3.named_parameters()), dict(f1.named_parameters())
    for name in p3:
        if name != "actor.head.output.bias":
            assert torch.equal(p3[name], p1[name]), name
    logits = policy_logits(f3, rollout(f3, count=21))[1:]
    p_hold = float(torch.softmax(logits, -1)[..., HOLD_INDEX].mean())
    assert 0.65 <= p_hold <= 0.75


def test_at3_arm_4_f2_divides_each_column_by_its_static_cost_per_step(tmp_path):
    agent = arms.build_agent3("m3_gatv2_w8_selfloop", "F2", generator())
    traces = [range_trace(i) for i in range(2)]
    buffer = rollout(agent, count=2)
    fresh = [-run_episode(StaticBaseline(), trace, seed=0)["metrics"]["total_reward"] for trace in traces]
    cache = reward.StaticCostCache(tmp_path / "static_costs.json")
    costs = cache.costs(traces)
    assert costs == fresh
    scaled = reward.scale_rewards(buffer, costs)
    for e in range(2):
        assert np.array_equal(scaled.reward[:, e], buffer.reward[:, e] / (fresh[e] / 360.0))
    assert np.array_equal(scaled.obs, buffer.obs) and np.array_equal(scaled.action_index, buffer.action_index)
    cache.save()
    reloaded = reward.StaticCostCache(tmp_path / "static_costs.json")
    assert reloaded.costs(traces) == fresh and reloaded.computed == 0  # served from the file


def test_at3_arm_4_static_cache_never_trusts_an_entry_under_another_sha(tmp_path):
    trace = range_trace(0)
    path = tmp_path / "static_costs.json"
    path.write_text(json.dumps({"entries": {"0" * 64: 1.0, trace.sha256: 123.0}}))
    assert reward.StaticCostCache(path).costs([trace]) == [123.0]  # keyed by trace SHA-256 only
    other = range_trace(1)
    cache = reward.StaticCostCache(path)
    assert cache.costs([other]) == [-run_episode(StaticBaseline(), other, seed=0)["metrics"]["total_reward"]]
    assert cache.computed == 1


def test_at3_arm_4_validation_of_an_f2_agent_uses_the_frozen_reward():
    agent = arms.build_agent3("m3_gatv2_w8_selfloop", "F2", generator())
    entries = evaluate.validation_entries()[:2]
    hp = GRID_BY_ID["H4"]
    params3 = adapter_params(agent, "F2", hp, PPOSettings(), TEST_SEED, 0, "a" * 64, "b" * 64, "c" * 40)
    params2 = {key: params3[key] for key in params3 if key not in ("arm", "reward_scaling")}
    params2.update(adapter_schema="1.0.0", spec_version="1.0.5")
    stage3 = evaluate.validate(RL3Controller(agent, params3), entries)
    stage2 = evaluate.validate(RLController(build_agent("m3_gatv2_w8_selfloop", generator()), params2), entries)
    assert stage3["score"] == stage2["score"] and stage3["mean_total_reward"] == stage2["mean_total_reward"]


def test_at3_arm_5_the_arm_set_is_exactly_the_five_arms():
    assert [a.arm_id for a in settings.ARMS] == ["F0", "F1", "F2", "F12", "F123"]
    for bad in ("F3", "F13", "f1", "", "F0 "):
        with pytest.raises(ValueError):
            settings.arm(bad)
        with pytest.raises(ValueError):
            arms.build_agent3("m4_gatv2_gru", bad, generator())
    with pytest.raises(ValueError):
        arms.build_agent3("m1_mlp_w1", "F1", generator())  # S3-01: two models only


def test_at3_arm_6_f1_checkpoint_loads_in_stage2_and_the_stage3_controller_reapplies_the_mask(tmp_path):
    agent = arms.build_agent3("m4_gatv2_gru", "F1", generator())
    with torch.no_grad():
        head(agent).bias[3] = 50.0
    weights, sha = checkpoint2.save_weights(tmp_path, "m4_f1_it0000", agent)
    params = adapter_params(agent, "F1", GRID_BY_ID["H1"], PPOSettings(), TEST_SEED, 0, sha,
                            checkpoint2.parameters_sha256(agent), "c" * 40)
    checkpoint2.write_json_new(checkpoint2.sidecar_path(weights), {"params": params})
    plain, _ = checkpoint2.load_checkpoint(weights)  # the Stage 2 loader accepts it, without the mask
    trace = range_trace(3)
    plain_proposals = [p for p in _proposals(RLControllerLike(plain), trace)]
    assert any(2 in p for p in plain_proposals)  # unmasked, the dominant +2 logit wins
    controller = RL3Controller.from_checkpoint(weights)
    assert controller.name == f"rl3_m4_gatv2_gru_F1_s{TEST_SEED}"
    assert all(2 not in p for p in _proposals(controller, trace))
    unmasked, sidecar = checkpoint2.load_checkpoint(weights)  # the controller itself must apply the mask
    assert all(2 not in p for p in _proposals(RL3Controller(unmasked, sidecar["params"]), trace))


class RLControllerLike(RL3Controller):
    """An unmasked view of a Stage 2 agent for the ARM-6 contrast."""

    def __init__(self, agent):
        params = adapter_params(agent, "F0", GRID_BY_ID["H1"], PPOSettings(), TEST_SEED, 0, "a" * 64,
                                checkpoint2.parameters_sha256(agent), "c" * 40)
        super().__init__(agent, params)


def _proposals(controller, trace):
    """Every raw proposal of one episode, stepping the frozen environment by its public API."""
    from sim.env import MicroserviceMeshEnv
    env = MicroserviceMeshEnv(traffic_trace=trace.values, config=SimulatorConfig())
    observation, _ = env.reset(seed=0)
    controller.reset()
    proposals = []
    for k in range(360):
        proposal = controller.propose(observation, env.config, k)
        proposals.append(proposal)
        observation, *_ = env.step(env.shield.approve(proposal))
    return proposals


def test_at3_frz_4_agents_and_controllers_refuse_a_non_default_config():
    other = SimulatorConfig(cluster_quota=30)
    with pytest.raises(ValueError):
        arms.build_agent3("m4_gatv2_gru", "F1", generator(), config=other)
    agent = arms.build_agent3("m4_gatv2_gru", "F1", generator())
    params = adapter_params(agent, "F1", GRID_BY_ID["H1"], PPOSettings(), TEST_SEED, 0, "a" * 64, "b" * 64, "c" * 40)
    with pytest.raises(ValueError):
        RL3Controller(agent, params, config=other)
