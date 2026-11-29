"""AT-REC-1..7: Model 4 recurrent mechanics (SPEC_03 Section 3.4)."""
from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from rl.collector import RolloutBuffer
from rl.controllers import RLController
from rl.ppo import (compute_gae, make_chunks, minibatch_groups, normalize_advantages, prepare_rollout,
                    recurrent_batch, recurrent_terms)
from rl.policy import joint_entropy, joint_log_prob
from rl.settings import GRID_BY_ID, PPOSettings, model_spec
from rl.tests.helpers import HP, SETTINGS2, bitwise_equal, make_agent, rollout, smoke_traces
from rl.train import adapter_params
from sim.env import MicroserviceMeshEnv

MODEL = "m4_gatv2_gru"
TOLERANCE = dict(rtol=1e-5, atol=1e-6)  # stored (batch 2, one step) vs recomputed (whole sequence) forwards


def test_at_rec_1_hidden_state_is_zero_at_episode_start_and_changes_after_one_step():
    agent = make_agent(MODEL)
    for start in (0, 2):
        buffer = rollout(agent, start=start)
        assert buffer.h_actor.shape == buffer.h_critic.shape == (360, 2, 5, 48)
        assert not buffer.h_actor[0].any() and not buffer.h_critic[0].any()
        assert buffer.h_actor[1].any() and buffer.h_critic[1].any()
        assert not np.array_equal(buffer.h_actor[1], buffer.h_actor[2])
    params = adapter_params(model_spec(MODEL), GRID_BY_ID["H1"], PPOSettings(), 12_000, 0, "0" * 64, "0" * 64, "x")
    controller = RLController(agent, params)
    env = MicroserviceMeshEnv(traffic_trace=smoke_traces(1)[0].values)
    observation, _ = env.reset(seed=0)
    assert not controller.hidden.any()
    controller.propose(observation, env.config, 0)  # step 0 still runs the GRU on o_0
    assert controller.hidden.any()
    controller.reset()
    assert not controller.hidden.any() and controller.expected_step == 0


def test_at_rec_2_stored_states_equal_recomputed_and_chunked_forward_equals_full_episode():
    agent = make_agent(MODEL)
    buffer = rollout(agent)
    frames = torch.from_numpy(buffer.obs)
    with torch.no_grad():
        full_logits, actor_states = agent.actor.sequence(frames, agent.zero_state(2))
        full_values, critic_states = agent.critic.sequence(frames, agent.zero_state(2))
        # Stored state before step k is the state after step k - 1.
        torch.testing.assert_close(torch.from_numpy(buffer.h_actor[1:]), actor_states[:-1], **TOLERANCE)
        torch.testing.assert_close(torch.from_numpy(buffer.h_critic[1:]), critic_states[:-1], **TOLERANCE)
        prepared = prepare_rollout(buffer, agent, SETTINGS2)
        batch = recurrent_batch(prepared, range(len(prepared.chunks)))
        chunk_logits, _ = agent.actor.sequence(batch.obs, batch.h_actor0)
        chunk_values, _ = agent.critic.sequence(batch.obs, batch.h_critic0)
    for column in range(batch.obs.shape[1]):
        steps, env = batch.time_index[:, column], int(batch.env_index[column])
        torch.testing.assert_close(chunk_logits[:, column], full_logits[steps, env], **TOLERANCE)
        torch.testing.assert_close(chunk_values[:, column], full_values[steps, env], **TOLERANCE)
        # The first chunk of an episode starts from zeros.
        if int(steps[0]) == 0:
            assert not batch.h_actor0[column].any() and not batch.h_critic0[column].any()


def test_at_rec_3_chunks_never_cross_an_episode_and_keep_temporal_order():
    chunks = make_chunks(360, 8, 36)
    assert len(chunks) == 80 and all(c.length == 36 and c.start % 36 == 0 for c in chunks)
    covered = {(c.env, t) for c in chunks for t in range(c.start, c.start + c.length)}
    assert covered == {(e, t) for e in range(8) for t in range(360)}
    agent = make_agent(MODEL)
    prepared = prepare_rollout(rollout(agent), agent, SETTINGS2)
    for seed in range(3):
        for group in minibatch_groups(len(prepared.chunks), 4, np.random.default_rng(seed)):
            batch = recurrent_batch(prepared, group)
            assert batch.obs.shape[:2] == (36, 5)
            for column, chunk_id in enumerate(group):
                chunk = prepared.chunks[chunk_id]
                assert int(batch.env_index[column]) == chunk.env
                assert batch.time_index[:, column].tolist() == list(range(chunk.start, chunk.start + 36))
                assert torch.equal(batch.obs[:, column], prepared.obs[chunk.start:chunk.start + 36, chunk.env])


def states(rng, shape):
    values = rng.normal(size=shape + (5, 48)).astype(np.float32)
    values[0] = 0.0  # every episode starts from a zero state
    return values


def synthetic_buffer(steps=40, envs=2, seed=0) -> RolloutBuffer:
    """A Model 4 rollout whose episode length (40) is not a multiple of L = 36."""
    rng = np.random.default_rng(seed)
    shape = (steps, envs)
    terminated = np.zeros(shape, bool)
    terminated[-1] = True
    train_mask = np.ones(shape, bool)
    train_mask[0] = False
    action_index = rng.integers(0, 4, size=shape + (4,))
    action_index[0] = 1
    return RolloutBuffer(
        obs=rng.random(shape + (5, 9)).astype(np.float32), final_obs=np.zeros((envs, 5, 9), np.float32),
        action_index=action_index, a_raw=action_index - 1,
        old_log_prob=np.where(train_mask, -rng.random(shape) * 5, 0).astype(np.float32),
        old_value=np.where(train_mask, -rng.random(shape) * 200, 0).astype(np.float32), reward=-rng.random(shape) * 5,
        terminated=terminated, truncated=np.zeros(shape, bool), train_mask=train_mask,
        a_approved=action_index - 1, override_mask=np.zeros(shape + (4,), bool), fallback_count=np.zeros(shape, int),
        h_actor=states(rng, shape), h_critic=states(rng, shape), bootstrap_value=None,
        episode_id=tuple(range(envs)), trace_sha256=("x",) * envs, reset_seed=(0,) * envs)


def batch_loss_and_grads(agent, batch):
    agent.zero_grad(set_to_none=True)
    terms = recurrent_terms(agent, batch, HP, SETTINGS2)
    terms.total.backward()
    grads = {n: p.grad.detach().clone() for n, p in agent.named_parameters() if p.grad is not None}
    agent.zero_grad(set_to_none=True)
    return terms, grads


def test_at_rec_4_padding_changes_nothing_and_means_use_unpadded_counts():
    agent = make_agent(MODEL)
    prepared = prepare_rollout(synthetic_buffer(), agent, SETTINGS2)
    assert [(c.env, c.start, c.length) for c in prepared.chunks] == [(0, 0, 36), (0, 36, 4), (1, 0, 36), (1, 36, 4)]
    batch = recurrent_batch(prepared, range(4))
    padded = ~batch.valid
    assert int(padded.sum()) == 2 * 32
    terms, grads = batch_loss_and_grads(agent, batch)
    assert terms.count == 2 * 40 - 2  # valid and trainable slots only

    # Means are sums over the valid trainable slots divided by their count, not by all L x B slots.
    selected = batch.valid & batch.train_mask
    with torch.no_grad():
        obs = torch.where(batch.valid[..., None, None], batch.obs, 0.0)
        chunk_logits, _ = agent.actor.sequence(obs, batch.h_actor0)
        chunk_values, _ = agent.critic.sequence(obs, batch.h_critic0)
    count = int(selected.sum())
    value_manual = 0.5 * ((chunk_values[selected] - batch.returns[selected] / 100.0) ** 2).sum() / count
    entropy_manual = -HP.entropy_coef * joint_entropy(chunk_logits[selected]).sum() / count
    torch.testing.assert_close(terms.value.detach(), value_manual, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(terms.entropy_loss.detach(), entropy_manual, rtol=1e-6, atol=1e-8)
    assert count < batch.valid.numel()

    for fill in (float("nan"), 123.0, -5.0):
        changed = recurrent_batch(prepared, range(4))
        changed.obs[padded] = fill
        changed.old_log_prob[padded] = fill
        changed.advantages[padded] = fill
        changed.returns[padded] = fill
        changed.action_index[padded] = 3
        other, other_grads = batch_loss_and_grads(agent, changed)
        for a, b in ((terms.total, other.total), (terms.policy, other.policy), (terms.value, other.value),
                     (terms.entropy_loss, other.entropy_loss)):
            assert bool(torch.isfinite(b)) and bitwise_equal(a.detach(), b.detach())
        assert grads.keys() == other_grads.keys()
        for name in grads:
            assert bool(torch.isfinite(other_grads[name]).all()) and bitwise_equal(grads[name], other_grads[name])


def test_at_rec_5_gae_before_splitting_equals_full_rollout_gae_and_splitting_first_differs():
    buffer = synthetic_buffer(steps=72, seed=5)
    agent = make_agent(MODEL)
    prepared = prepare_rollout(buffer, agent, SETTINGS2)
    full_adv, full_ret = compute_gae(buffer.reward, buffer.old_value, buffer.terminated, buffer.truncated,
                                     buffer.train_mask, 0.99, 0.95)
    normalized, _, _ = normalize_advantages(full_adv, buffer.train_mask, 1e-8)
    batch = recurrent_batch(prepared, range(len(prepared.chunks)))
    for column in range(batch.obs.shape[1]):
        steps, env = batch.time_index[:, column].numpy(), int(batch.env_index[column])
        np.testing.assert_array_equal(batch.advantages[:, column].numpy(), normalized[steps, env].astype(np.float32))
        np.testing.assert_array_equal(batch.returns[:, column].numpy(), full_ret[steps, env].astype(np.float32))
    # Splitting first: GAE inside each 36-step chunk, as if every chunk ended an episode.
    split = np.zeros_like(full_adv)
    for start in (0, 36):
        span = slice(start, start + 36)
        terminated = np.zeros((36, 2), bool)
        terminated[-1] = True
        split[span], _ = compute_gae(buffer.reward[span], buffer.old_value[span], terminated, np.zeros((36, 2), bool),
                                     buffer.train_mask[span], 0.99, 0.95)
    assert not np.allclose(split, full_adv)
    assert np.allclose(split[36:], full_adv[36:])  # the last chunk really ends the episode


def test_at_rec_6_the_recurrent_batcher_cannot_emit_non_contiguous_timesteps():
    assert list(inspect.signature(recurrent_batch).parameters) == ["prepared", "chunk_ids"]
    agent = make_agent(MODEL)
    prepared = prepare_rollout(rollout(agent), agent, SETTINGS2)
    for bad in ([0, 0], [], [-1], [len(prepared.chunks)], [0, 1, 1]):
        with pytest.raises(ValueError):
            recurrent_batch(prepared, bad)
    rng = np.random.default_rng(6)
    for _ in range(25):
        ids = rng.permutation(len(prepared.chunks))[: rng.integers(1, len(prepared.chunks) + 1)]
        batch = recurrent_batch(prepared, ids)
        times = batch.time_index
        valid = times >= 0
        assert torch.equal(valid, batch.valid)
        steps = torch.diff(times, dim=0)
        assert bool(((steps == 1) | ~valid[1:]).all())  # +1 per step, padding only at the end
        assert bool((valid[:-1] | ~valid[1:]).all())


def test_at_rec_7_bptt_reaches_the_first_step_of_a_chunk():
    agent = make_agent(MODEL)
    prepared = prepare_rollout(rollout(agent), agent, SETTINGS2)
    batch = recurrent_batch(prepared, [3, 7])
    obs = batch.obs.clone().requires_grad_(True)
    values, _ = agent.critic.sequence(obs, batch.h_critic0)
    ((values[-1] - batch.returns[-1] / 100.0) ** 2).sum().backward()
    assert bool(obs.grad[0].abs().sum() > 0)
    obs.grad = None
    logits, _ = agent.actor.sequence(obs, batch.h_actor0)
    joint_log_prob(logits[-1], batch.action_index[-1]).sum().backward()
    assert bool(obs.grad[0].abs().sum() > 0)
