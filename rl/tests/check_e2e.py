"""AT-E2E-1..5: end to end (SPEC_03 Section 6.6).

AT-E2E-5 here checks the benchmark harness on a 1-iteration Model 1 run and the projection
arithmetic. The mandatory measurement itself (10 iterations for each primary model) is run
with ``python -B -m rl.train benchmark --output-dir DIR``.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from rl import evaluate, ppo
from rl.checkpoint import all_finite, load_checkpoint
from rl.collector import RolloutBuffer
from rl.models import check_windows
from rl.policy import joint_log_prob, sample
from rl.settings import ALL_MODELS, FINAL, GRID_BY_ID, PRIMARY_MODELS, TUNING, HyperParams, PPOSettings, model_spec
from rl.tests.helpers import SETTINGS2
from rl.train import benchmark, makespan, projections, run_seconds, smoke, train

LOSS_KEYS = ("policy_loss", "value_loss", "entropy_loss", "total_loss")


def test_at_e2e_1_smoke_training_every_model_under_60_seconds(tmp_path):
    started = time.perf_counter()
    results = smoke(tmp_path, ALL_MODELS, iterations=2, n_envs=2)
    elapsed = time.perf_counter() - started
    assert elapsed < 60.0, elapsed
    assert [r["model_id"] for r in results] == list(ALL_MODELS)
    for result in results:
        assert result["status"] == "completed" and result["iterations_completed"] == 2
        assert all(math.isfinite(row[key]) for row in result["history"] for key in LOSS_KEYS)
        assert result["final_parameters_sha256"] != result["checkpoints"][0]["parameters_sha256"]
        assert all_finite(result["agent"])


def test_at_e2e_2_same_seed_same_parameters_sha256_and_different_seed_differs(tmp_path):
    for model_id in ALL_MODELS:
        hashes = [train(model_id, seed, GRID_BY_ID["H6"], 1, tmp_path / f"{model_id}_{tag}", settings=SETTINGS2,
                        validate=False)["final_parameters_sha256"]
                  for tag, seed in (("a", 12_005), ("b", 12_005), ("c", 12_006))]
        assert hashes[0] == hashes[1] and hashes[0] != hashes[2], model_id


class BanditActor(nn.Module):
    """Head 0 chooses between index 0 and index 3; the other indices and heads are fixed."""

    def __init__(self) -> None:
        super().__init__()
        self.arms = nn.Parameter(torch.zeros(2))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        check_windows(windows, 1)
        head0 = torch.cat([self.arms[:1], torch.full((2,), -30.0), self.arms[1:]])
        logits = torch.cat([head0[None], torch.zeros(3, 4)], dim=0)
        return logits.expand(windows.shape[0], 4, 4)


class BanditCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        check_windows(windows, 1)
        return self.bias.expand(windows.shape[0])


class BanditAgent(nn.Module):
    recurrent = False
    window = 1

    def __init__(self) -> None:
        super().__init__()
        self.actor, self.critic = BanditActor(), BanditCritic()


def bandit_buffer(agent, envs, rewarded, generator) -> RolloutBuffer:
    """Two-step episodes: the masked step-0 hold, then one pull of the two-armed bandit."""
    shape = (2, envs)
    window = torch.zeros(envs, 1, 5, 9)
    with torch.no_grad():
        logits = agent.actor(window)
        sampled = sample(logits, generator)
        log_prob = joint_log_prob(logits, sampled)
        value = 100.0 * agent.critic(window)
    action_index = np.ones(shape + (4,), dtype=np.int64)
    action_index[1] = sampled.numpy()
    old_log_prob, old_value = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    old_log_prob[1], old_value[1] = log_prob.numpy(), value.numpy()
    reward = np.zeros(shape)
    reward[1] = (action_index[1, :, 0] == rewarded).astype(np.float64)
    terminated, train_mask = np.zeros(shape, bool), np.zeros(shape, bool)
    terminated[1], train_mask[1] = True, True
    return RolloutBuffer(np.zeros(shape + (5, 9), np.float32), np.zeros((envs, 5, 9), np.float32), action_index,
                         action_index - 1, old_log_prob, old_value, reward, terminated, np.zeros(shape, bool),
                         train_mask, action_index - 1, np.zeros(shape + (4,), bool), np.zeros(shape, np.int64),
                         None, None, None, tuple(range(envs)), ("bandit",) * envs, (0,) * envs)


def test_at_e2e_3_ppo_solves_a_two_action_bandit_through_the_same_loss_code():
    settings = PPOSettings(n_envs=64)
    hp = HyperParams("bandit", 0.05, 0.0, 0.2)
    for rewarded, arm in ((3, 1), (0, 0)):
        agent, generator, rng = BanditAgent(), torch.Generator().manual_seed(rewarded), np.random.default_rng(0)
        optimizer = ppo.make_optimizer(agent, hp, settings)
        start = float(torch.softmax(agent.actor.arms.detach(), 0)[arm])
        for _ in range(40):
            prepared = ppo.prepare_rollout(bandit_buffer(agent, 64, rewarded, generator), agent, settings)
            summary = ppo.ppo_update(agent, optimizer, prepared, hp, settings, rng)
            assert summary["updates"] == 20
        final = float(torch.softmax(agent.actor.arms.detach(), 0)[arm])
        assert start == pytest.approx(0.5) and final > 0.95, (rewarded, final)


def test_at_e2e_4_numerical_failure_keeps_and_evaluates_the_last_finite_checkpoint(tmp_path, monkeypatch):
    original, calls = ppo.ppo_update, []

    def faulty(agent, *args, **kwargs):
        summary = original(agent, *args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            with torch.no_grad():
                next(agent.actor.parameters()).view(-1)[0] = float("nan")
        return summary

    monkeypatch.setattr(ppo, "ppo_update", faulty)
    entries = evaluate.validation_entries()[:2]
    result = train("m1_mlp_w1", 12_004, GRID_BY_ID["H1"], 4, tmp_path, settings=SETTINGS2, evaluate_every=1,
                   validation_entries=entries)
    assert result["status"] == "numerical_failure" and "non-finite parameters" in result["failure"]
    assert result["iterations_completed"] == 1 and len(calls) == 2
    assert [c["iteration"] for c in result["checkpoints"]] == [0, 1]
    run_dir = tmp_path / "rl_m1_mlp_w1_s12004_H1"
    assert not list(run_dir.glob("*_it0002*"))
    last = result["last_finite_checkpoint"]
    assert last["iteration"] == 1 and math.isfinite(last["validation_score"])
    agent, sidecar = load_checkpoint(last["weights"])
    assert all_finite(agent) and sidecar["validation"]["episodes"] == 2
    assert result["selected_checkpoint"]["iteration"] in (0, 1)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "numerical_failure"


def synthetic_measurement(training=10.0, checkpoint=0.5, validation=5.0, static=4.0, overhead=1.0, rss=10 ** 9):
    return {"iterations": 10, "timings": {"training": training, "checkpoint": checkpoint, "validation": validation,
                                          "static_reference": static},
            "counts": {"checkpoint": 1, "validation": 1}, "process_overhead_seconds": overhead, "peak_rss_bytes": rss}


def test_at_e2e_5_benchmark_harness_runs_the_full_pipeline_and_projects_correctly(tmp_path):
    report = benchmark(tmp_path / "bench", models=("m1_mlp_w1",), iterations=1)
    measured = report["models"]["m1_mlp_w1"]
    assert report["pass"] and measured["losses_finite"] and measured["status"] == "completed"
    assert (measured["iterations"], measured["env_steps"], measured["adam_updates"]) == (1, 2_880, 20)
    for key in ("trace_draw", "rollout", "gae", "optimize", "training", "checkpoint", "validation", "static_reference"):
        assert measured["timings"][key] > 0, key
    assert measured["counts"] == {"checkpoint": 1, "validation": 1}
    assert measured["peak_rss_bytes"] > 0 and measured["process_overhead_seconds"] >= 0
    assert report["projections"] is None  # only one of five primary models was measured
    # Torch settings come from inside the timed child process, which this test process cannot have set.
    expected = {"threads": 1, "interop_threads": 1, "deterministic": True, "default_device": "cpu"}
    assert measured["torch_runtime_start"] == measured["torch_runtime_end"] == expected
    assert report["orchestrator_torch_runtime"] == expected
    machine = report["machine"]
    assert machine["device"] == "cpu" and "torch_threads" not in machine and "torch_deterministic" not in machine
    assert json.loads((tmp_path / "bench" / "at_e2e_5_report.json").read_text())["pass"]
    summary = json.loads((Path(measured["run_dir"]) / "summary.json").read_text())
    assert summary["torch_runtime_start"] == expected

    fake = {model_id: synthetic_measurement() for model_id in PRIMARY_MODELS}
    fake["m3_gatv2_w8"] = synthetic_measurement(training=20.0)
    tuning = 120 * 1.0 + 7 * 5.5 + 4.0 + 1.0
    final = 360 * 1.0 + 19 * 5.5 + 4.0 + 1.0
    final_m3 = 360 * 2.0 + 19 * 5.5 + 4.0 + 1.0
    assert run_seconds(fake["m1_mlp_w1"], TUNING) == pytest.approx(tuning)
    assert run_seconds(fake["m1_mlp_w1"], FINAL) == pytest.approx(final)
    ample = {"physical_cores": 8, "performance_cores": 4, "available_ram_bytes": 4 * 10 ** 9}
    result = projections(fake, ample)
    assert result["P"] == 4 and result["parallel_feasible"]
    gate_2b = result["gates"]["gate_2b_tuning"]
    tuning_m3 = 120 * 2.0 + 7 * 5.5 + 5.0
    assert gate_2b["runs"] == 80 and gate_2b["serial_hours"] == pytest.approx((64 * tuning + 16 * tuning_m3) / 3600)
    n5, n10 = result["gates"]["gate_2c_n5"], result["gates"]["gate_2c_n10"]
    assert n5["runs"] == 30 and n10["runs"] == 60
    assert n5["serial_hours"] == pytest.approx((20 * final + 10 * final_m3) / 3600)  # 3-complete uses Model 3
    assert n5["per_model"]["m3_gatv2_w8_complete"]["run_hours"] == pytest.approx(final_m3 / 3600)
    assert n10["serial_hours"] == pytest.approx(2 * n5["serial_hours"])
    assert gate_2b["parallel_hours_lpt"] >= gate_2b["parallel_hours_lower_bound"] == pytest.approx(
        gate_2b["serial_hours"] / 4)
    assert makespan([4.0, 3.0, 3.0, 2.0], 2) == 6.0 and makespan([5.0, 1.0, 1.0], 3) == 5.0
    starved = projections(fake, {"physical_cores": 8, "performance_cores": 4, "available_ram_bytes": 5 * 10 ** 8})
    assert starved["P"] == 0 and not starved["parallel_feasible"]
    assert all("parallel_hours_lpt" not in gate for gate in starved["gates"].values())
    assert all(gate["serial_hours"] > 0 for gate in starved["gates"].values())
    assert model_spec("m3_gatv2_w8_complete").primary is False
