"""AT-ENV-1..7: the observability claims of SPEC_03 Section 2.2, on full episodes."""
from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np
import pytest
import torch

from rl.collector import collect_rollout
from rl.controllers import RLController
from rl.graph import build_graph
from rl.models import build_agent
from rl.settings import PPOSettings, require_default_config
from rl.tests.helpers import SETTINGS2, make_agent, smoke_resets, smoke_traces
from rl.settings import GRID_BY_ID, model_spec
from rl.train import adapter_params, train
from sim.config import NUM_SCALABLE, SimulatorConfig
from sim.env import MicroserviceMeshEnv
from sim.shield import arbitrate, convert_proposal

CFG = SimulatorConfig()
R_MAX = np.array(CFG.max_replicas)


def policies():
    """Random and adversarial raw proposals, as functions of the step index."""
    rng = np.random.default_rng(700_000_123)
    random_moves = rng.integers(CFG.action_min, CFG.action_max, size=(CFG.control_horizon, 4), endpoint=True)
    return {
        "random": lambda k: tuple(int(x) for x in random_moves[k]),
        "max_up": lambda k: (2, 2, 2, 2),
        "churn": lambda k: (2, 2, 2, 2) if k % 2 == 0 else (-1, -1, -1, -1),
        "down": lambda k: (-1, -1, -1, -1),
        "burst_then_drop": lambda k: (2, 2, 2, 2) if k < 10 else (-1, -1, -1, -1),
        "mixed": lambda k: (2, -1, 2 if k % 3 else -1, 1),
    }


@lru_cache(maxsize=1)
def recorded_episodes():
    """Per decision: the observation and the true state, then the raw proposal and the token."""
    episodes = []
    for trace in smoke_traces(3, start=3):
        for name, policy in policies().items():
            env = MicroserviceMeshEnv(traffic_trace=trace.values)
            observation, _ = env.reset(seed=0)
            steps = []
            for k in range(CFG.control_horizon):
                raw = policy(k)
                state = {"features": observation["node_features"].copy(), "ready": env.ready,
                         "pending": env.pending, "desired": env.desired, "cooldown": env.cooldown,
                         "occupancy": env.cluster_occupancy, "termination": env.termination_register,
                         "boot": env.boot_register, "raw": raw}
                token = env.shield.approve(raw)
                state["deltas"] = token.deltas
                observation, _, terminated, _, _ = env.step(token)
                steps.append(state)
            assert terminated
            episodes.append((trace.name, name, steps))
    return tuple(episodes)


def reconstruct(features: np.ndarray) -> dict:
    ready = np.rint(features[:, 4] * R_MAX).astype(int)
    pending = np.rint(features[:, 5] * R_MAX).astype(int)
    return {"ready": ready, "pending": pending, "desired": ready + pending,
            "cooldown": np.rint(features[:, 8] * max(1, CFG.cooldown_control_steps)).astype(int),
            "occupancy": int(ready.sum() + pending.sum())}


def test_at_env_1_termination_register_is_empty_at_every_decision():
    decisions = 0
    for _, _, steps in recorded_episodes():
        for state in steps:
            assert not state["termination"].any()
            decisions += 1
    assert decisions == 18 * CFG.control_horizon


def test_at_env_2_reconstructed_lifecycle_state_equals_the_environment():
    for _, _, steps in recorded_episodes():
        for state in steps:
            rec = reconstruct(state["features"])
            for key in ("ready", "pending", "desired", "cooldown"):
                np.testing.assert_array_equal(rec[key], state[key])
            assert rec["occupancy"] == state["occupancy"]
            assert CFG.cluster_quota - rec["occupancy"] >= 0


def test_at_env_3_arbitration_on_reconstructed_inputs_equals_the_token():
    overridden = 0
    for _, _, steps in recorded_episodes():
        for state in steps:
            rec = reconstruct(state["features"])
            proposal = convert_proposal(state["raw"], CFG)
            predicted = arbitrate(proposal, rec["desired"], rec["pending"], rec["cooldown"], rec["occupancy"], CFG)
            assert predicted == state["deltas"]
            overridden += predicted != proposal
    assert overridden > 1000  # the adversarial streams exercise bounds, cooldown and quota


def test_at_env_4_boot_cohorts_from_three_frames_equal_register_slots_14_9_4():
    slots = tuple(CFG.boot_seconds[0] - 1 - CFG.substeps_per_control_step * j for j in (1, 2, 3))
    assert slots == (14, 9, 4)
    nonzero_cohorts = 0
    for _, _, steps in recorded_episodes():
        desired = [reconstruct(s["features"])["desired"][:NUM_SCALABLE] for s in steps]
        for k, state in enumerate(steps):
            d0, d1, d2 = desired[k], desired[max(k - 1, 0)], desired[max(k - 2, 0)]  # no approvals before step 0
            c1, c2 = np.maximum(d0 - d1, 0), np.maximum(d1 - d2, 0)
            c3 = reconstruct(state["features"])["pending"][:NUM_SCALABLE] - c1 - c2
            assert np.all(c3 >= 0)
            boot = state["boot"]
            np.testing.assert_array_equal(boot[:NUM_SCALABLE, slots[0]], c1)
            np.testing.assert_array_equal(boot[:NUM_SCALABLE, slots[1]], c2)
            np.testing.assert_array_equal(boot[:NUM_SCALABLE, slots[2]], c3)
            others = np.delete(boot, list(slots), axis=1)
            assert not others.any() and not boot[NUM_SCALABLE:].any()
            nonzero_cohorts += int(c1.sum() + c2.sum() + c3.sum() > 0)
    assert nonzero_cohorts > 500


def test_at_env_5_capacity_arithmetic_of_section_1_1():
    m = np.array(CFG.call_multiplicity)
    calls_per_request = sum(m[0, v] * m[v, 4] for v in (1, 2, 3))
    assert calls_per_request == pytest.approx(1.0 * 0.3 + 0.8 * 0.5 + 0.2 * 1.0) and calls_per_request == pytest.approx(0.9)
    db_capacity = CFG.service_rate[4] * CFG.max_replicas[4]
    assert db_capacity / calls_per_request == pytest.approx(333.333, abs=1e-3)
    pods = CFG.cluster_quota - CFG.max_replicas[4]
    assert pods == 27
    per_request = (1.0, m[0, 1], m[0, 2], m[0, 3])  # Gateway, Auth, Catalog, Order calls per external request

    def throughput(split):
        return min(n * CFG.service_rate[i] / per_request[i] for i, n in enumerate(split))

    best = max((throughput(s), s) for s in itertools.product(range(1, 11), repeat=4) if sum(s) <= pods)
    assert best[0] == pytest.approx(800.0)
    best_splits = [s for s in itertools.product(range(1, 11), repeat=4)
                   if sum(s) <= pods and throughput(s) >= 800.0 - 1e-9]
    assert best_splits == [(8, 7, 8, 4)]
    more = [s for s in itertools.product(range(1, 11), repeat=4) if throughput(s) > 800.0 + 1e-9]
    assert min(sum(s) for s in more) == 29 and (9, 7, 9, 4) in [s for s in more if sum(s) == 29]


def test_at_env_6_aliasing_example_equal_observations_different_queues_and_expiry():
    def run(first_five):
        values = np.full(CFG.internal_horizon, 200.0)
        values[:5] = first_five
        env = MicroserviceMeshEnv(traffic_trace=values)
        env.reset(seed=0)
        observation, *_ = env.step(env.shield.approve((0, 0, 0, 0)))
        queue = env.queue
        _, _, _, _, info = env.step(env.shield.approve((0, 0, 0, 0)))
        return observation["node_features"], queue, info["substeps"]["timeout"][:, 0]

    obs_a, queue_a, timeout_a = run([900, 600, 200, 200, 200])
    obs_b, queue_b, timeout_b = run([200, 200, 200, 600, 900])
    assert np.array_equal(obs_a, obs_b)
    np.testing.assert_allclose(obs_a[0], [0.42, 0.0, 0.55, 1.0, 0.2, 0.0, 1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_array_equal(queue_a[0, 1:5], [200, 200, 200, 500])
    np.testing.assert_array_equal(queue_b[0, 1:5], [900, 200, 0, 0])
    first_a, first_b = int(np.flatnonzero(timeout_a)[0]), int(np.flatnonzero(timeout_b)[0])
    assert (5 + first_a, timeout_a[first_a]) == (5, 300.0)
    assert (5 + first_b, timeout_b[first_b]) == (8, 300.0)


def test_at_env_7_any_non_default_config_is_refused(tmp_path):
    others = [SimulatorConfig(cluster_quota=29), SimulatorConfig(boot_seconds=(25, 20, 20, 20, 20)),
              SimulatorConfig(cooldown_control_steps=5)]
    assert require_default_config(None) == SimulatorConfig() and require_default_config(SimulatorConfig())
    agent = make_agent("m1_mlp_w1")
    params = adapter_params(model_spec("m1_mlp_w1"), GRID_BY_ID["H1"], PPOSettings(), 12_000, 0, "0" * 64, "0" * 64, "x")
    controller = RLController(agent, params)
    observation = {"node_features": np.zeros((5, 9))}
    for config in others + ["default", {"cluster_quota": 28}]:
        with pytest.raises(ValueError):
            require_default_config(config)
        with pytest.raises(ValueError):
            build_graph(config)
        with pytest.raises(ValueError):
            build_agent("m3_gatv2_w8", torch.Generator().manual_seed(0), config=config)
        with pytest.raises(ValueError):
            collect_rollout(agent, smoke_traces(1), smoke_resets(1), [0], torch.Generator(), PPOSettings(n_envs=1),
                            config=config)
        with pytest.raises(ValueError):
            RLController(agent, params, config=config)
        controller.reset()
        with pytest.raises(ValueError):
            controller.propose(observation, config, 0)
        with pytest.raises(ValueError):
            train("m1_mlp_w1", 12_000, GRID_BY_ID["H1"], 0, tmp_path / "refused", settings=SETTINGS2,
                  validate=False, config=config)
    assert not (tmp_path / "refused").exists()
