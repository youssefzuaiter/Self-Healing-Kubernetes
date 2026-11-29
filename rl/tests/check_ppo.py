"""AT-PPO-1..8: PPO mathematics (SPEC_03 Sections 3.2 and 3.3)."""
from __future__ import annotations

import ast
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.optim.optimizer import register_optimizer_step_post_hook

from rl.ppo import (clip_gradients, compute_gae, horizon_flags, loss_terms, prepare_rollout, recurrent_batch)
from rl.policy import joint_entropy, joint_log_prob
from rl.settings import ALL_MODELS, FINAL, TUNING, HyperParams, PPOSettings
from rl.tests.helpers import (SETTINGS2, assert_same_losses_and_grads, epoch_losses_and_grads, make_agent,
                              module_tree, rollout)
from rl.train import smoke
from sim.env import MicroserviceMeshEnv


def new_log_probs(agent, prepared):
    """Log-probs of the stored actions on every trainable slot, recomputed by the training forward."""
    with torch.no_grad():
        if prepared.recurrent:
            batch = recurrent_batch(prepared, range(len(prepared.chunks)))
            logits, _ = agent.actor.sequence(torch.where(batch.valid[..., None, None], batch.obs, 0.0), batch.h_actor0)
            selected = batch.valid & batch.train_mask
            return joint_log_prob(logits[selected], batch.action_index[selected]), batch.old_log_prob[selected]
        keep = prepared.train_mask.reshape(-1)
        logits = agent.actor(prepared.windows[keep])
        return (joint_log_prob(logits, prepared.action_index.reshape(-1, 4)[keep]),
                prepared.old_log_prob.reshape(-1)[keep])


def test_at_ppo_1_ratio_is_one_before_the_first_gradient_step():
    for model_id in ALL_MODELS:
        agent = make_agent(model_id)
        prepared = prepare_rollout(rollout(agent), agent, SETTINGS2)
        new, old = new_log_probs(agent, prepared)
        assert new.numel() == 2 * 359
        assert float((torch.exp(new - old) - 1.0).abs().max()) <= 1e-5, model_id


def test_at_ppo_2_joint_log_prob_and_entropy_are_sums_over_the_four_heads():
    generator = torch.Generator().manual_seed(2)
    for scale in (1.0, 50.0):
        logits = torch.randn(64, 4, 4, generator=generator) * scale
        actions = torch.randint(0, 4, (64, 4), generator=generator)
        heads = [torch.distributions.Categorical(logits=logits[:, i]) for i in range(4)]
        expected_lp = sum(head.log_prob(actions[:, i]) for i, head in enumerate(heads))
        expected_h = sum(head.entropy() for head in heads)
        torch.testing.assert_close(joint_log_prob(logits, actions), expected_lp, rtol=1e-6, atol=1e-5)
        torch.testing.assert_close(joint_entropy(logits), expected_h, rtol=1e-6, atol=1e-5)
    uniform = joint_entropy(torch.zeros(1, 4, 4))
    assert float(uniform) == pytest.approx(4 * math.log(4)) and 4 * math.log(4) == pytest.approx(5.545, abs=1e-3)


def test_at_ppo_3_gae_and_returns_against_hand_computed_values():
    gamma, lam = 0.9, 0.8
    # Four columns over the same rewards and values: terminal at the end; truncated at the end with
    # V(o_4) = 2; terminated at t = 1 and at the end; truncated at t = 2 and terminated at the end.
    reward = np.array([[-50.0] * 4, [1.0] * 4, [2.0] * 4, [3.0] * 4])  # slot 0 is step 0 and gets no target
    value = np.array([[77.0] * 4, [0.5] * 4, [1.0] * 4, [1.5] * 4])
    terminated = np.array([[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 1, 1]], dtype=bool)
    truncated = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]], dtype=bool)
    mask = np.array([[False] * 4] + [[True] * 4] * 3)
    advantages, returns = compute_gae(reward, value, terminated, truncated, mask, gamma, lam,
                                      bootstrap_value=np.array([np.nan, 2.0, np.nan, np.nan]))
    # Terminal: A3 = 3 - 1.5; A2 = (2 + 0.9*1.5 - 1) + 0.72*A3; A1 = (1 + 0.9*1 - 0.5) + 0.72*A2.
    a3 = 1.5
    a2 = 2.35 + 0.72 * a3
    a1 = 1.4 + 0.72 * a2
    # Truncated with V(o_4) = 2: A3 = 3 + 0.9*2 - 1.5, then the same recursion.
    b3 = 3.3
    b2 = 2.35 + 0.72 * b3
    b1 = 1.4 + 0.72 * b2
    # Terminated at t = 1: no bootstrap and no carry there, A1 = 1 - 0.5.
    c1 = 0.5
    # Truncated at t = 2: bootstrap from V(o_3) = 1.5, A2 = 2 + 0.9*1.5 - 1, and no carry from A3.
    d2 = 2.35
    d1 = 1.4 + 0.72 * d2
    np.testing.assert_allclose(advantages[:, 0], [0.0, a1, a2, a3], rtol=0, atol=1e-12)
    np.testing.assert_allclose(advantages[:, 1], [0.0, b1, b2, b3], rtol=0, atol=1e-12)
    np.testing.assert_allclose(advantages[:, 2], [0.0, c1, a2, a3], rtol=0, atol=1e-12)
    np.testing.assert_allclose(advantages[:, 3], [0.0, d1, d2, a3], rtol=0, atol=1e-12)
    np.testing.assert_allclose(returns[:, 0], [0.0, a1 + 0.5, a2 + 1.0, a3 + 1.5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(returns[:, 1], [0.0, b1 + 0.5, b2 + 1.0, b3 + 1.5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(returns[:, 3], [0.0, d1 + 0.5, d2 + 1.0, a3 + 1.5], rtol=0, atol=1e-12)
    assert advantages.dtype == returns.dtype == np.float64
    # "Neither" transitions (t = 1, 2 of column 0) bootstrap from the next value and carry the recursion.
    assert a2 == pytest.approx((2.0 + gamma * 1.5 - 1.0) + gamma * lam * a3)
    with pytest.raises(ValueError):  # a rollout may not end mid-episode
        compute_gae(reward, value, np.zeros_like(terminated), np.zeros_like(truncated), mask, gamma, lam)
    with pytest.raises(ValueError):  # a truncated end needs its bootstrap value
        compute_gae(reward, value, terminated, truncated, mask, gamma, lam)

    # Advantages are normalized once per rollout over the trainable slots only.
    agent = make_agent("m1_mlp_w1")
    prepared = prepare_rollout(rollout(agent), agent, SETTINGS2)
    trainable = prepared.train_mask.numpy()
    raw = prepared.raw_advantages
    assert int(trainable.sum()) == 2 * 359 and 8 * 359 == 2_872
    assert prepared.advantage_mean == pytest.approx(float(raw[trainable].mean()), rel=0, abs=1e-12)
    assert prepared.advantage_std == pytest.approx(float(raw[trainable].std()), rel=0, abs=1e-12)
    normalized = prepared.advantages.numpy().astype(np.float64)
    assert abs(normalized[trainable].mean()) < 1e-6 and abs(normalized[trainable].std() - 1.0) < 1e-5
    assert not normalized[~trainable].any()


def test_at_ppo_4_terminal_horizon_gives_no_bootstrap_and_the_truncation_variant_does():
    rng = np.random.default_rng(4)
    steps, envs = 360, 3
    buffer = SimpleNamespace(
        reward=-rng.random((steps, envs)) * 10, old_value=(-rng.random((steps, envs)) * 300).astype(np.float32),
        terminated=np.zeros((steps, envs), bool), truncated=np.zeros((steps, envs), bool),
        train_mask=np.ones((steps, envs), bool), bootstrap_value=(-rng.random(envs) * 300).astype(np.float32))
    buffer.terminated[-1] = True
    buffer.train_mask[0] = False
    gamma, lam = 0.99, 0.95
    primary, trunc = PPOSettings(), PPOSettings(horizon_mode="trunc_boot")
    term, tr, boot = horizon_flags(buffer, primary)
    assert boot is None
    adv, _ = compute_gae(buffer.reward, buffer.old_value, term, tr, buffer.train_mask, gamma, lam, boot)
    v = buffer.old_value.astype(np.float64)
    np.testing.assert_allclose(adv[359], buffer.reward[359] - v[359], rtol=0, atol=1e-9)
    term, tr, boot = horizon_flags(buffer, trunc)
    assert not term[-1].any() and tr[-1].all()
    adv_t, _ = compute_gae(buffer.reward, buffer.old_value, term, tr, buffer.train_mask, gamma, lam, boot)
    expected = buffer.reward[359] + gamma * buffer.bootstrap_value.astype(np.float64) - v[359]
    np.testing.assert_allclose(adv_t[359], expected, rtol=0, atol=1e-9)
    delta_358 = buffer.reward[358] + gamma * v[359] - v[358]
    np.testing.assert_allclose(adv_t[358], delta_358 + gamma * lam * adv_t[359], rtol=0, atol=1e-9)
    assert not np.allclose(adv[358], adv_t[358])

    # The collector stores V_old(o_360) only for TRUNC-BOOT, following Section 3.3 per model kind.
    for model_id in ("m1_mlp_w1", "m3_gatv2_w8", "m4_gatv2_gru"):
        agent = make_agent(model_id)
        assert rollout(agent).bootstrap_value is None
        stored = rollout(agent, compute_bootstrap=True)
        with torch.no_grad():
            if agent.recurrent:
                frames = torch.from_numpy(stored.obs)  # o_0 .. o_359, then o_360 fed once from the state after o_359
                _, states = agent.critic.sequence(frames, agent.zero_state(2))
                value, _ = agent.critic.step(torch.from_numpy(stored.final_obs), states[-1])
            else:
                history = np.concatenate([stored.obs, stored.final_obs[None]], axis=0)[-agent.window:]
                value = agent.critic(torch.from_numpy(np.ascontiguousarray(history.transpose(1, 0, 2, 3))))
        np.testing.assert_allclose(stored.bootstrap_value, (100.0 * value).numpy(), rtol=1e-5, atol=1e-3)
        prepared = prepare_rollout(stored, agent, trunc)
        assert not np.allclose(prepared.raw_advantages[359], (stored.reward[359] - stored.old_value[359]))


def test_at_ppo_5_clipped_objective_value_loss_entropy_sign_and_gradient_clipping():
    hp = HyperParams("T", 3e-4, 0.01, 0.2)
    logits = torch.zeros(3, 4, 4, requires_grad=True)
    actions = torch.zeros(3, 4, dtype=torch.int64)
    new = 4 * math.log(0.25)
    old = torch.tensor([new - math.log(1.5), new - math.log(0.5), new - math.log(1.1)])  # ratios 1.5, 0.5, 1.1
    advantages = torch.tensor([1.0, -2.0, 3.0])
    v_hat = torch.tensor([0.1, -0.2, 0.0], requires_grad=True)
    returns = torch.tensor([20.0, -30.0, 0.0])
    terms = loss_terms(logits, v_hat, actions, old, advantages, returns, hp, PPOSettings())
    # min(1.5 * 1, 1.2 * 1) = 1.2; min(0.5 * -2, 0.8 * -2) = -1.6; 1.1 is inside the clip range: 1.1 * 3 = 3.3.
    # L_clip = -(1.2 - 1.6 + 3.3) / 3
    assert terms.policy.item() == pytest.approx(-2.9 / 3, abs=1e-6)
    # 0.5 * mean((0.1 - 0.2)^2, (-0.2 + 0.3)^2, 0) = 0.01 / 3
    assert terms.value.item() == pytest.approx(0.01 / 3, abs=1e-8)
    # L_H = -c_H * 4 ln 4 < 0: minimizing the loss raises entropy
    assert terms.entropy_loss.item() == pytest.approx(-0.01 * 4 * math.log(4), abs=1e-7)
    assert terms.total.item() == pytest.approx(-2.9 / 3 + 0.01 / 3 - 0.01 * 4 * math.log(4), abs=1e-6)
    assert terms.clip_fraction == pytest.approx(2 / 3)
    terms.total.backward()
    torch.testing.assert_close(v_hat.grad, torch.tensor([-0.1 / 3, 0.1 / 3, 0.0]), rtol=0, atol=1e-6)
    # Only the unclipped slot moves the policy: d(-1.1 * 3 / 3)/dz for head 0, index 0 is -1.1 * (1 - 1/4).
    policy_grad = torch.autograd.grad(
        loss_terms(logits, v_hat, actions, old, advantages, returns, HyperParams("T", 3e-4, 0.0, 0.2),
                   PPOSettings()).policy, logits)[0]
    assert not policy_grad[:2].any()
    assert policy_grad[2, 0, 0].item() == pytest.approx(-1.1 * 0.75, abs=1e-6)

    actor, critic = nn.Linear(2, 1, bias=False), nn.Linear(2, 1, bias=False)
    actor.weight.grad = torch.tensor([[3.0, 4.0]])
    critic.weight.grad = torch.tensor([[0.06, 0.08]])
    norms = clip_gradients(SimpleNamespace(actor=actor, critic=critic), 0.5)
    assert norms == pytest.approx((5.0, 0.1))
    torch.testing.assert_close(actor.weight.grad, torch.tensor([[0.3, 0.4]]), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(critic.weight.grad, torch.tensor([[0.06, 0.08]]), rtol=0, atol=0)  # clipped separately


def test_at_ppo_6_step_zero_fields_change_nothing_and_nan_there_is_harmless():
    for model_id in ("m1_mlp_w1", "m3_gatv2_w8", "m4_gatv2_gru"):
        agent = make_agent(model_id)
        buffer = rollout(agent)
        reference = prepare_rollout(buffer, agent, SETTINGS2)
        expected = epoch_losses_and_grads(agent, reference)

        changed = copy.deepcopy(buffer)
        changed.action_index[0] = 3
        changed.a_raw[0] = 2
        changed.old_log_prob[0] = 7.0
        changed.old_value[0] = -555.0
        changed.reward[0] = -99.0
        other = prepare_rollout(changed, agent, SETTINGS2)
        for field in ("raw_advantages", "raw_returns"):
            assert np.array_equal(getattr(other, field), getattr(reference, field))
        assert (other.advantage_mean, other.advantage_std) == (reference.advantage_mean, reference.advantage_std)
        assert other.explained_variance == reference.explained_variance
        assert torch.equal(other.advantages, reference.advantages) and torch.equal(other.returns, reference.returns)
        assert_same_losses_and_grads(expected, epoch_losses_and_grads(agent, other))

        poisoned_buffer = copy.deepcopy(buffer)
        poisoned_buffer.old_value[0] = np.nan
        poisoned_buffer.old_log_prob[0] = np.nan
        poisoned = prepare_rollout(poisoned_buffer, agent, SETTINGS2)
        poisoned.old_log_prob[0] = float("nan")
        poisoned.advantages[0] = float("nan")
        poisoned.returns[0] = float("nan")
        assert np.array_equal(poisoned.raw_advantages[1:], reference.raw_advantages[1:])
        assert_same_losses_and_grads(expected, epoch_losses_and_grads(agent, poisoned))

    # Static check: no multiplication by a mask in any loss or logged mean.
    mask_words = ("mask", "valid", "selected", "keep", "train", "pad", "done", "term", "trunc")

    def names(node):
        if isinstance(node, ast.Name):
            return [node.id]
        if isinstance(node, ast.Attribute):
            return [node.attr] + names(node.value)
        if isinstance(node, ast.Subscript):
            return names(node.value)
        if isinstance(node, ast.Call):
            return names(node.func)
        return []

    for module in ("rl/ppo.py", "rl/policy.py"):
        for node in ast.walk(module_tree(module)):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                for operand in (node.left, node.right):
                    for name in names(operand):
                        assert not any(word in name.lower() for word in mask_words), (module, node.lineno, name)


def test_at_ppo_7_buffer_rewards_equal_env_step_rewards_exactly():
    seen = []

    def recording_factory(values, config):
        env = MicroserviceMeshEnv(traffic_trace=values, config=config)
        original = env.step

        def step(token):
            result = original(token)
            seen.append((len(seen) % 2, result[1]))
            return result

        env.step = step
        return env

    buffer = rollout(make_agent("m2_mlp_w8"), env_factory=recording_factory)
    assert len(seen) == 720 and buffer.reward.dtype == np.float64
    rewards = [reward for _, reward in seen]  # environments are stepped in order 0, 1 at every k
    assert all(type(r) is float for r in rewards)
    assert np.array_equal(buffer.reward.reshape(-1), np.array(rewards))
    assert np.all(buffer.reward < 0) and np.all(buffer.reward >= -15.7)


def test_at_ppo_8_every_model_performs_exactly_the_specified_number_of_updates(tmp_path):
    settings = PPOSettings()
    assert settings.updates_per_iteration == 20
    assert FINAL.adam_updates(settings) == 7_200 and TUNING.adam_updates(settings) == 2_400
    assert FINAL.env_steps(settings) == 1_036_800 and TUNING.env_steps(settings) == 345_600
    assert FINAL.evaluations() == 19 and TUNING.evaluations() == 7
    steps = []
    handle = register_optimizer_step_post_hook(lambda *args, **kwargs: steps.append(1))
    try:
        results = smoke(tmp_path, ALL_MODELS, iterations=2, n_envs=2)
    finally:
        handle.remove()
    assert len(steps) == len(ALL_MODELS) * 2 * 20
    assert [r["adam_updates"] for r in results] == [40] * len(ALL_MODELS)
    assert all(r["env_steps"] == 2 * 2 * 360 for r in results)
