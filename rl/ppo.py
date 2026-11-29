"""GAE, the PPO loss and the feedforward and recurrent minibatches (SPEC_03 Sections 3.2-3.4).

NaN-safe masking (Section 3.2): a slot is masked if ``train_mask = 0`` (step 0) or if it is
padding. Masked slots are removed by indexing before any arithmetic with a gradient path,
and padded observations are replaced with ``torch.where`` before the forward pass. No loss
or logged mean multiplies by a mask. The loss reads only the sampled ``action_index``:
approved actions, override masks and fallback counts never reach this module.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from rl.collector import RolloutBuffer
from rl.models import Agent, build_windows
from rl.policy import joint_entropy, joint_log_prob
from rl.settings import HOLD_INDEX, NUM_FEATURES, NUM_NODES, NUM_SERVICES, HyperParams, PPOSettings


class NumericalFailure(RuntimeError):
    """A non-finite loss, gradient or parameter (Section 5.5)."""


# ---------------------------------------------------------------------------------- GAE
def compute_gae(reward: np.ndarray, value: np.ndarray, terminated: np.ndarray, truncated: np.ndarray,
                train_mask: np.ndarray, gamma: float, lam: float,
                bootstrap_value: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """Section 3.3 in float64. Returns advantages and returns ``[T, E]``; masked slots hold 0.

    ``delta_t = r_t + gamma (1 - term_t) V(o'_t) - V(o_t)`` and
    ``A_t = delta_t + gamma lambda (1 - term_t)(1 - trunc_t) A_{t+1}``, ``R_t = A_t + V_old(o_t)``.
    ``V(o'_t)`` is ``value[t + 1]``, or ``bootstrap_value`` after the last step. Selections
    use ``np.where``, so a non-finite value in an unused branch never propagates.
    """
    steps, envs = reward.shape
    for name, array in (("value", value), ("terminated", terminated), ("truncated", truncated),
                        ("train_mask", train_mask)):
        if array.shape != (steps, envs):
            raise ValueError(f"{name} must have shape {(steps, envs)}, got {array.shape}")
    last_done = terminated[-1] | truncated[-1]
    if not np.all(last_done):
        raise ValueError("every episode must end at the last step: no rollout-boundary bootstrap exists")
    if np.any(truncated[-1] & ~terminated[-1]) and bootstrap_value is None:
        raise ValueError("a truncated final step needs bootstrap_value")
    values = value.astype(np.float64)
    final = np.zeros(envs) if bootstrap_value is None else np.asarray(bootstrap_value, dtype=np.float64)
    advantages = np.zeros((steps, envs))
    returns = np.zeros((steps, envs))
    next_advantage = np.zeros(envs)
    for t in range(steps - 1, -1, -1):
        next_value = values[t + 1] if t + 1 < steps else final
        bootstrap = np.where(terminated[t], 0.0, next_value)
        delta = reward[t] + gamma * bootstrap - values[t]
        carried = np.where(terminated[t] | truncated[t], 0.0, next_advantage)
        advantage = delta + gamma * lam * carried
        advantages[t] = np.where(train_mask[t], advantage, 0.0)
        returns[t] = np.where(train_mask[t], advantage + values[t], 0.0)
        next_advantage = advantage
    return advantages, returns


def horizon_flags(buffer: RolloutBuffer, settings: PPOSettings):
    """Primary: the horizon is terminal (no bootstrap). TRUNC-BOOT: treated as truncation."""
    if settings.horizon_mode == "terminal":
        return buffer.terminated, buffer.truncated, None
    if buffer.bootstrap_value is None:
        raise ValueError("TRUNC-BOOT needs V_old(o_T) stored at collection")
    terminated, truncated = buffer.terminated.copy(), buffer.truncated.copy()
    terminated[-1], truncated[-1] = False, True
    return terminated, truncated, buffer.bootstrap_value


def normalize_advantages(advantages: np.ndarray, selected: np.ndarray, eps: float):
    """Normalize once per rollout over the trainable, unpadded slots; others hold 0."""
    chosen = advantages[selected]
    if chosen.size == 0:
        raise ValueError("no trainable slots to normalize")
    mean, std = float(chosen.mean()), float(chosen.std())
    return np.where(selected, (advantages - mean) / (std + eps), 0.0), mean, std


# ------------------------------------------------------------------------ prepared rollout
@dataclass(frozen=True)
class Chunk:
    """``length`` consecutive steps ``start .. start + length - 1`` of environment ``env``."""

    env: int
    start: int
    length: int


def make_chunks(steps: int, envs: int, length: int) -> tuple[Chunk, ...]:
    """Section 3.4: consecutive chunks of ``length`` steps, never crossing an episode."""
    if length < 1:
        raise ValueError("chunk length must be >= 1")
    return tuple(Chunk(env, start, min(length, steps - start))
                 for env in range(envs) for start in range(0, steps, length))


@dataclass
class PreparedRollout:
    recurrent: bool
    steps: int
    envs: int
    obs: torch.Tensor  # [T, E, 5, 9]
    windows: Optional[torch.Tensor]  # [T*E, W, 5, 9], feedforward only; slot = t * E + e
    action_index: torch.Tensor  # [T, E, 4] int64
    old_log_prob: torch.Tensor  # [T, E] float32
    advantages: torch.Tensor  # [T, E] float32, normalized
    returns: torch.Tensor  # [T, E] float32
    train_mask: torch.Tensor  # [T, E] bool
    h_actor: Optional[torch.Tensor]  # [T, E, 5, d]
    h_critic: Optional[torch.Tensor]
    chunk_length: Optional[int]
    chunks: tuple[Chunk, ...]
    raw_advantages: np.ndarray  # float64, before normalization
    raw_returns: np.ndarray
    advantage_mean: float
    advantage_std: float
    explained_variance: Optional[float]  # None when the returns have zero variance

    @property
    def slots(self) -> int:
        return self.steps * self.envs


def prepare_rollout(buffer: RolloutBuffer, agent: Agent, settings: PPOSettings) -> PreparedRollout:
    """GAE, returns and normalized advantages on the full ``[T, E]`` rollout, before any split."""
    terminated, truncated, bootstrap = horizon_flags(buffer, settings)
    advantages, returns = compute_gae(buffer.reward, buffer.old_value, terminated, truncated, buffer.train_mask,
                                      settings.gamma, settings.gae_lambda, bootstrap)
    normalized, mean, std = normalize_advantages(advantages, buffer.train_mask, settings.advantage_eps)
    chosen_returns = returns[buffer.train_mask]
    residual = chosen_returns - buffer.old_value.astype(np.float64)[buffer.train_mask]
    variance = float(chosen_returns.var())
    explained = None if variance == 0.0 else 1.0 - float(residual.var()) / variance
    steps, envs = buffer.steps, buffer.envs
    windows = None
    if not agent.recurrent:
        built = build_windows(buffer.obs, agent.window)
        windows = torch.from_numpy(built.reshape(steps * envs, agent.window, NUM_NODES, NUM_FEATURES))
    return PreparedRollout(
        recurrent=agent.recurrent, steps=steps, envs=envs, obs=torch.from_numpy(buffer.obs), windows=windows,
        action_index=torch.from_numpy(buffer.action_index), old_log_prob=torch.from_numpy(buffer.old_log_prob),
        advantages=torch.from_numpy(normalized.astype(np.float32)), returns=torch.from_numpy(returns.astype(np.float32)),
        train_mask=torch.from_numpy(buffer.train_mask),
        h_actor=torch.from_numpy(buffer.h_actor) if agent.recurrent else None,
        h_critic=torch.from_numpy(buffer.h_critic) if agent.recurrent else None,
        chunk_length=settings.chunk_length if agent.recurrent else None,
        chunks=make_chunks(steps, envs, settings.chunk_length) if agent.recurrent else (),
        raw_advantages=advantages, raw_returns=returns, advantage_mean=mean, advantage_std=std,
        explained_variance=explained,
    )


# ------------------------------------------------------------------------------- losses
@dataclass
class LossTerms:
    policy: torch.Tensor
    value: torch.Tensor
    entropy_loss: torch.Tensor
    total: torch.Tensor
    entropy: float
    approx_kl: float
    clip_fraction: float
    count: int


def loss_terms(logits: torch.Tensor, v_hat: torch.Tensor, action_index: torch.Tensor, old_log_prob: torch.Tensor,
               advantages: torch.Tensor, returns: torch.Tensor, hp: HyperParams, settings: PPOSettings) -> LossTerms:
    """``L = L_clip + L_V + L_H`` over already-selected trainable slots (Section 3.2)."""
    count = int(advantages.shape[0])
    if count == 0:
        raise ValueError("a minibatch must contain at least one trainable slot")
    new_log_prob = joint_log_prob(logits, action_index)
    log_ratio = new_log_prob - old_log_prob
    ratio = torch.exp(log_ratio)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - hp.clip_epsilon, 1.0 + hp.clip_epsilon) * advantages
    policy = -torch.minimum(unclipped, clipped).mean()
    value = 0.5 * (v_hat - returns / settings.value_scale).pow(2).mean()
    entropy = joint_entropy(logits)
    entropy_loss = -hp.entropy_coef * entropy.mean()
    with torch.no_grad():
        approx_kl = float(((ratio - 1.0) - log_ratio).mean())
        clip_fraction = float(((ratio - 1.0).abs() > hp.clip_epsilon).float().mean())
        entropy_mean = float(entropy.mean())
    return LossTerms(policy, value, entropy_loss, policy + value + entropy_loss, entropy_mean, approx_kl,
                     clip_fraction, count)


def feedforward_terms(agent: Agent, prepared: PreparedRollout, slot_ids: Sequence[int], hp: HyperParams,
                      settings: PPOSettings) -> LossTerms:
    """Slots ``t * E + e``. Masked slots keep their place in the shuffle and are removed by indexing."""
    ids = torch.as_tensor(np.asarray(slot_ids, dtype=np.int64))
    keep = ids[prepared.train_mask.reshape(-1)[ids]]
    windows = prepared.windows[keep]
    logits, v_hat = agent.actor(windows), agent.critic(windows)
    return loss_terms(logits, v_hat, prepared.action_index.reshape(-1, NUM_SERVICES)[keep],
                      prepared.old_log_prob.reshape(-1)[keep], prepared.advantages.reshape(-1)[keep],
                      prepared.returns.reshape(-1)[keep], hp, settings)


@dataclass
class RecurrentBatch:
    """``[L, B, ...]`` chunks. Padded slots hold the Section 3.2 sentinels."""

    obs: torch.Tensor
    valid: torch.Tensor
    train_mask: torch.Tensor
    action_index: torch.Tensor
    old_log_prob: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    h_actor0: torch.Tensor
    h_critic0: torch.Tensor
    time_index: torch.Tensor  # [L, B] int64, -1 for padding
    env_index: torch.Tensor  # [B] int64


def recurrent_batch(prepared: PreparedRollout, chunk_ids: Sequence[int]) -> RecurrentBatch:
    """Gather whole chunks. It takes chunk ids only and copies each chunk as one contiguous
    slice, so it cannot reorder or interleave timesteps."""
    ids = [int(chunk_id) for chunk_id in chunk_ids]
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(prepared.chunks):
        raise ValueError("chunk_ids must be distinct indices of prepared.chunks")
    length, batch = prepared.chunk_length, len(ids)
    state_dim = prepared.h_actor.shape[-1]
    obs = torch.zeros(length, batch, NUM_NODES, NUM_FEATURES)
    valid = torch.zeros(length, batch, dtype=torch.bool)
    train_mask = torch.zeros(length, batch, dtype=torch.bool)
    action_index = torch.full((length, batch, NUM_SERVICES), HOLD_INDEX, dtype=torch.int64)
    old_log_prob = torch.zeros(length, batch)
    advantages = torch.zeros(length, batch)
    returns = torch.zeros(length, batch)
    h_actor0 = torch.zeros(batch, NUM_NODES, state_dim)
    h_critic0 = torch.zeros(batch, NUM_NODES, state_dim)
    time_index = torch.full((length, batch), -1, dtype=torch.int64)
    env_index = torch.zeros(batch, dtype=torch.int64)
    for column, chunk_id in enumerate(ids):
        chunk = prepared.chunks[chunk_id]
        span, count = slice(chunk.start, chunk.start + chunk.length), chunk.length
        obs[:count, column] = prepared.obs[span, chunk.env]
        valid[:count, column] = True
        train_mask[:count, column] = prepared.train_mask[span, chunk.env]
        action_index[:count, column] = prepared.action_index[span, chunk.env]
        old_log_prob[:count, column] = prepared.old_log_prob[span, chunk.env]
        advantages[:count, column] = prepared.advantages[span, chunk.env]
        returns[:count, column] = prepared.returns[span, chunk.env]
        h_actor0[column] = prepared.h_actor[chunk.start, chunk.env]
        h_critic0[column] = prepared.h_critic[chunk.start, chunk.env]
        time_index[:count, column] = torch.arange(chunk.start, chunk.start + count)
        env_index[column] = chunk.env
    return RecurrentBatch(obs, valid, train_mask, action_index, old_log_prob, advantages, returns,
                          h_actor0, h_critic0, time_index, env_index)


def recurrent_terms(agent: Agent, batch: RecurrentBatch, hp: HyperParams, settings: PPOSettings) -> LossTerms:
    """Forward the encoder and GRU over all ``L`` steps, then select ``valid AND train_mask``."""
    obs = torch.where(batch.valid[..., None, None], batch.obs, torch.zeros((), dtype=batch.obs.dtype))
    logits, _ = agent.actor.sequence(obs, batch.h_actor0)
    v_hat, _ = agent.critic.sequence(obs, batch.h_critic0)
    selected = batch.valid & batch.train_mask
    return loss_terms(logits[selected], v_hat[selected], batch.action_index[selected], batch.old_log_prob[selected],
                      batch.advantages[selected], batch.returns[selected], hp, settings)


# ------------------------------------------------------------------------------- update
def clip_gradients(agent: Agent, max_norm: float) -> tuple[float, float]:
    """Global norm clipping, separately for actor and critic. Returns the norms before clipping."""
    actor = torch.nn.utils.clip_grad_norm_(list(agent.actor.parameters()), max_norm)
    critic = torch.nn.utils.clip_grad_norm_(list(agent.critic.parameters()), max_norm)
    return float(actor), float(critic)


def minibatch_groups(units: int, minibatches: int, rng: np.random.Generator) -> list[np.ndarray]:
    if units % minibatches:
        raise ValueError(f"{units} slots or chunks do not split into {minibatches} equal minibatches")
    return np.split(rng.permutation(units), minibatches)


def ppo_update(agent: Agent, optimizer: torch.optim.Optimizer, prepared: PreparedRollout, hp: HyperParams,
               settings: PPOSettings, rng: np.random.Generator) -> dict:
    """``epochs x minibatches`` Adam updates. No value clipping and no KL early stopping."""
    agent.train()
    units = len(prepared.chunks) if prepared.recurrent else prepared.slots
    history: dict[str, list[float]] = defaultdict(list)
    epoch_clip_fraction = []
    updates = 0
    for _ in range(settings.epochs):
        epoch_clips = []
        for group in minibatch_groups(units, settings.minibatches, rng):
            if prepared.recurrent:
                terms = recurrent_terms(agent, recurrent_batch(prepared, group), hp, settings)
            else:
                terms = feedforward_terms(agent, prepared, group, hp, settings)
            if not bool(torch.isfinite(terms.total.detach())):
                raise NumericalFailure(f"non-finite loss {terms.total.item()}")
            optimizer.zero_grad(set_to_none=True)
            terms.total.backward()
            actor_norm, critic_norm = clip_gradients(agent, settings.max_grad_norm)
            if not (np.isfinite(actor_norm) and np.isfinite(critic_norm)):
                raise NumericalFailure(f"non-finite gradient norm: actor {actor_norm}, critic {critic_norm}")
            optimizer.step()
            updates += 1
            for key, value in (("policy_loss", terms.policy.item()), ("value_loss", terms.value.item()),
                               ("entropy_loss", terms.entropy_loss.item()), ("total_loss", terms.total.item()),
                               ("entropy", terms.entropy), ("approx_kl", terms.approx_kl),
                               ("clip_fraction", terms.clip_fraction), ("actor_grad_norm", actor_norm),
                               ("critic_grad_norm", critic_norm), ("slots", float(terms.count))):
                history[key].append(value)
            epoch_clips.append(terms.clip_fraction)
        epoch_clip_fraction.append(float(np.mean(epoch_clips)))
    summary = {key: float(np.mean(values)) for key, values in history.items()}
    summary.update(updates=updates, epoch_clip_fraction=epoch_clip_fraction,
                   explained_variance=prepared.explained_variance, advantage_mean=prepared.advantage_mean,
                   advantage_std=prepared.advantage_std)
    return summary


def make_optimizer(agent: Agent, hp: HyperParams, settings: PPOSettings) -> torch.optim.Adam:
    """Section 3.2: one Adam over actor and critic, constant learning rate, no weight decay."""
    return torch.optim.Adam(agent.parameters(), lr=hp.learning_rate, betas=settings.adam_betas,
                            eps=settings.adam_eps, weight_decay=0.0)
