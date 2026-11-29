"""Rollout collection with the shield in the loop (SPEC_03 Sections 2.6 and 3.1).

Per step ``k >= 1`` and environment: sample ``j`` from the policy, ``a_raw = j + action_min``,
store ``log pi_old(a_raw)``, call ``env.shield.approve`` exactly once with 4 plain ints,
then ``env.step(token)``. Step 0 is a forced hold, stored with ``train_mask = 0`` and
finite sentinels. Approved actions are diagnostics only; tokens are never stored.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from rl.models import Agent, FrameWindows, as_frame
from rl.policy import joint_log_prob, sample
from rl.settings import HOLD_INDEX, NUM_FEATURES, NUM_NODES, NUM_SERVICES, PPOSettings, require_default_config
from sim.config import SimulatorConfig
from sim.env import MicroserviceMeshEnv
from sim.workloads import WorkloadTrace

EnvFactory = Callable[[np.ndarray, SimulatorConfig], MicroserviceMeshEnv]


def default_env_factory(trace_values: np.ndarray, config: SimulatorConfig) -> MicroserviceMeshEnv:
    return MicroserviceMeshEnv(traffic_trace=trace_values, config=config)


@dataclass
class RolloutBuffer:
    """Section 3.1 rollout buffer, ``[T, E, ...]``, one whole episode per environment."""

    obs: np.ndarray  # [T, E, 5, 9] float32
    final_obs: np.ndarray  # [E, 5, 9] float32, the observation returned by the last step
    action_index: np.ndarray  # [T, E, 4] int64, sampled j: the only action used by the loss
    a_raw: np.ndarray  # [T, E, 4] int64
    old_log_prob: np.ndarray  # [T, E] float32
    old_value: np.ndarray  # [T, E] float32, in return units
    reward: np.ndarray  # [T, E] float64
    terminated: np.ndarray  # [T, E] bool
    truncated: np.ndarray  # [T, E] bool
    train_mask: np.ndarray  # [T, E] bool
    a_approved: Any  # [T, E, 4] int64, diagnostic only
    override_mask: Any  # [T, E, 4] bool, diagnostic only
    fallback_count: Any  # [T, E] int64, diagnostic only, must stay 0
    h_actor: Optional[np.ndarray]  # [T, E, 5, 48] float32, state before step k (Model 4)
    h_critic: Optional[np.ndarray]
    bootstrap_value: Optional[np.ndarray]  # [E] float32, V_old(o_T) for TRUNC-BOOT only
    episode_id: tuple[int, ...]
    trace_sha256: tuple[str, ...]
    reset_seed: tuple[int, ...]

    @property
    def steps(self) -> int:
        return int(self.reward.shape[0])

    @property
    def envs(self) -> int:
        return int(self.reward.shape[1])


def collect_rollout(agent: Agent, traces: Sequence[WorkloadTrace], reset_seeds: Sequence[int],
                    episode_ids: Sequence[int], action_generator: torch.Generator, settings: PPOSettings,
                    config: Optional[SimulatorConfig] = None, env_factory: EnvFactory = default_env_factory,
                    compute_bootstrap: Optional[bool] = None) -> RolloutBuffer:
    """Run one whole episode per trace, environments stepped sequentially in a fixed order."""
    cfg = require_default_config(config)
    envs_count, steps = len(traces), settings.rollout_steps
    if not (envs_count == len(reset_seeds) == len(episode_ids)) or envs_count < 1:
        raise ValueError("traces, reset_seeds and episode_ids must have the same non-zero length")
    if steps != cfg.control_horizon:
        raise ValueError(f"rollout_steps {steps} must equal the episode length {cfg.control_horizon}")
    if compute_bootstrap is None:
        compute_bootstrap = settings.horizon_mode == "trunc_boot"
    action_min = cfg.action_min
    agent.eval()

    envs = [env_factory(trace.values, cfg) for trace in traces]
    current = [env.reset(seed=int(seed))[0] for env, seed in zip(envs, reset_seeds)]

    shape = (steps, envs_count)
    obs = np.zeros(shape + (NUM_NODES, NUM_FEATURES), dtype=np.float32)
    action_index = np.full(shape + (NUM_SERVICES,), HOLD_INDEX, dtype=np.int64)
    old_log_prob = np.zeros(shape, dtype=np.float32)
    old_value = np.zeros(shape, dtype=np.float32)
    reward = np.zeros(shape, dtype=np.float64)
    terminated = np.zeros(shape, dtype=bool)
    truncated = np.zeros(shape, dtype=bool)
    train_mask = np.zeros(shape, dtype=bool)
    a_approved = np.zeros(shape + (NUM_SERVICES,), dtype=np.int64)
    fallback_count = np.zeros(shape, dtype=np.int64)
    h_actor = h_critic = None
    windows = None
    if agent.recurrent:
        h_actor = np.zeros(shape + (NUM_NODES, agent.state_dim), dtype=np.float32)
        h_critic = np.zeros(shape + (NUM_NODES, agent.state_dim), dtype=np.float32)
        state_actor, state_critic = agent.zero_state(envs_count), agent.zero_state(envs_count)
    else:
        windows = FrameWindows(envs_count, agent.window)

    for k in range(steps):
        frames = np.stack([as_frame(observation["node_features"]) for observation in current])
        obs[k] = frames
        with torch.inference_mode():
            if agent.recurrent:
                h_actor[k] = state_actor.numpy()
                h_critic[k] = state_critic.numpy()
                frames_t = torch.from_numpy(frames)
                logits, state_actor = agent.actor.step(frames_t, state_actor)
                values, state_critic = agent.critic.step(frames_t, state_critic)
            else:
                window_t = torch.from_numpy(windows.push(frames))
                logits = values = None
                if k > 0:  # the step-0 hold needs only the window update
                    logits, values = agent.actor(window_t), agent.critic(window_t)
            if k > 0:
                sampled = sample(logits, action_generator)
                action_index[k] = sampled.numpy()
                old_log_prob[k] = joint_log_prob(logits, sampled).numpy()
                old_value[k] = (settings.value_scale * values).numpy()
                train_mask[k] = True
        a_raw_k = action_index[k] + action_min
        for e, env in enumerate(envs):
            proposal = tuple(int(delta) for delta in a_raw_k[e])
            token = env.shield.approve(proposal)
            a_approved[k, e] = token.deltas
            current[e], step_reward, step_terminated, step_truncated, info = env.step(token)
            reward[k, e] = step_reward
            terminated[k, e] = bool(step_terminated)
            truncated[k, e] = bool(step_truncated)
            fallback_count[k, e] = int(info["fallback_count"])
            done = terminated[k, e] or truncated[k, e]
            if done != (k == steps - 1):
                raise ValueError(f"episode {episode_ids[e]} did not end exactly at step {steps}")

    final_obs = np.stack([as_frame(observation["node_features"]) for observation in current])
    bootstrap_value = None
    if compute_bootstrap:
        with torch.inference_mode():
            if agent.recurrent:
                # From the critic state that produced V(o_359), feed o_360 once; no reset or replay.
                final_values, _ = agent.critic.step(torch.from_numpy(final_obs), state_critic)
            else:
                final_values = agent.critic(torch.from_numpy(windows.push(final_obs)))
            bootstrap_value = (settings.value_scale * final_values).numpy().astype(np.float32)

    return RolloutBuffer(
        obs=obs, final_obs=final_obs, action_index=action_index, a_raw=action_index + action_min,
        old_log_prob=old_log_prob, old_value=old_value, reward=reward, terminated=terminated,
        truncated=truncated, train_mask=train_mask, a_approved=a_approved,
        override_mask=(action_index + action_min) != a_approved, fallback_count=fallback_count,
        h_actor=h_actor, h_critic=h_critic, bootstrap_value=bootstrap_value,
        episode_id=tuple(int(e) for e in episode_ids), trace_sha256=tuple(trace.sha256 for trace in traces),
        reset_seed=tuple(int(seed) for seed in reset_seeds),
    )
