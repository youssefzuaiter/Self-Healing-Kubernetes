"""Gate 3A diagnostics D1 to D5 (SPEC_04 Section 7). D6 is ``python -B -m rl3.train benchmark``.

    python -B -m rl3.diagnostics all --output-dir DIR

They run only on training-distribution traces from the test range (workload seeds
710_000_000+, drawn for training seed 15_000) or on the validation suite; every trace passes
``require_open_trace`` first. Random policies use the action stream of test seeds 15_000-15_004.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from rl import checkpoint, evaluate
from rl.const_quota import ConstQuotaReference
from rl.train import git_commit, require_outside_repo
from rl3 import reward, seeds, selection, workloads
from rl3.launcher import string_keys, validation_baseline_scores
from rl3.settings import EPISODE_STEPS, SPEC_LABEL
from sim.baselines import BaseController, StaticBaseline
from sim.config import SimulatorConfig
from sim.env import MicroserviceMeshEnv
from sim.shield import convert_proposal

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_SEED = 15_000
ACTION_SEEDS = tuple(range(15_000, 15_005))
D1_TRACES = 21  # 3 per regime
D5_TRACES = 100
STAGE2_SELECTION = "results/gate2c/gate2c_selection.json"


class UniformRandomPolicy(BaseController):
    """Each head uniform over the first ``choices`` deltas (4: {-1, 0, +1, +2}; 3: {-1, 0, +1}).

    Step 0 holds, as every Stage 3 arm does (S03-2.6)."""

    def __init__(self, choices: int, generator: np.random.Generator) -> None:
        if choices not in (3, 4):
            raise ValueError("a uniform policy has 3 or 4 choices")
        super().__init__({"choices": choices})
        self.choices = choices
        self.generator = generator

    @property
    def name(self) -> str:
        return f"uniform{self.choices}"

    def propose(self, observation: Mapping[str, Any], config: SimulatorConfig,
                step_index: int) -> tuple[int, int, int, int]:
        if step_index == 0:
            return (0, 0, 0, 0)
        draws = self.generator.integers(0, self.choices, size=4)
        return tuple(int(index) + config.action_min for index in draws)


def test_range_traces(count: int) -> list:
    return [workloads.require_open_trace(workloads.training_episode(workloads.STAGE3, TEST_SEED, e)[0])
            for e in range(count)]


def test_range_reset(index: int) -> int:
    return seeds.training_reset_seed(TEST_SEED, index)


def episode(controller: BaseController, trace: Any, reset_seed: int) -> dict:
    """One episode through the public environment API, counting overrides as ``run_episode`` does."""
    workloads.require_open_trace(trace)
    config = SimulatorConfig()
    controller.reset()
    env = MicroserviceMeshEnv(traffic_trace=trace.values, config=config)
    observation, _ = env.reset(seed=int(reset_seed))
    rewards, occupancy, overrides = [], [], 0
    terminated = truncated = False
    info: dict = {}
    while not (terminated or truncated):
        raw = controller.propose(observation, env.config, env.step_index)
        converted = convert_proposal(raw, env.config)
        token = env.shield.approve(raw)
        if converted is not None and token.deltas != converted:
            overrides += 1
        observation, value, terminated, truncated, info = env.step(token)
        rewards.append(float(value))
        occupancy.append(int(info["cluster_occupancy"]))
    at_quota = [k for k, pods in enumerate(occupancy) if pods >= config.cluster_quota]
    return {"rewards": rewards, "total_reward": float(np.sum(rewards)), "occupancy": occupancy,
            "overrides": overrides, "fallbacks": int(info["fallback_count"]),
            "first_step_at_quota": at_quota[0] if at_quota else None,
            "fraction_at_quota": len(at_quota) / len(occupancy)}


# ---------------------------------------------------------------------------------- D1
def d1(trace_count: int = D1_TRACES, action_seeds: Sequence[int] = ACTION_SEEDS) -> dict:
    """Drift of uniform random policies over 4 and over 3 choices."""
    traces = test_range_traces(trace_count)
    regimes = [workloads.training_episode(workloads.STAGE3, TEST_SEED, e)[1].regime for e in range(trace_count)]
    result = {}
    for choices in (4, 3):
        episodes, by_regime = [], defaultdict(list)
        for seed in action_seeds:
            policy = UniformRandomPolicy(choices, np.random.default_rng(seeds.training_streams(seed)[1]))
            for index, trace in enumerate(traces):
                outcome = episode(policy, trace, test_range_reset(index))
                if outcome["fallbacks"]:
                    raise RuntimeError("shield fallbacks in a diagnostic episode")
                episodes.append(outcome)
                by_regime[regimes[index]].append(outcome)
        first = [e["first_step_at_quota"] for e in episodes if e["first_step_at_quota"] is not None]
        result[f"uniform{choices}"] = {
            "episodes": len(episodes),
            "mean_occupancy_per_step": np.mean([e["occupancy"] for e in episodes], axis=0).tolist(),
            "episodes_reaching_quota": len(first),
            "first_step_at_quota_median": statistics.median(first) if first else None,
            "first_step_at_quota_mean": float(np.mean(first)) if first else None,
            "fraction_of_steps_at_quota_mean": float(np.mean([e["fraction_at_quota"] for e in episodes])),
            "overrides_per_episode_mean": float(np.mean([e["overrides"] for e in episodes])),
            "overrides_per_episode_median": float(np.median([e["overrides"] for e in episodes])),
            "per_regime": {regime: {
                "fraction_of_steps_at_quota_mean": float(np.mean([e["fraction_at_quota"] for e in group])),
                "overrides_per_episode_mean": float(np.mean([e["overrides"] for e in group])),
                "final_occupancy_mean": float(np.mean([e["occupancy"][-1] for e in group]))}
                for regime, group in sorted(by_regime.items())},
        }
    return {"diagnostic": "D1", "traces": trace_count, "action_seeds": list(action_seeds), **result}


# ---------------------------------------------------------------------------------- D2
def d2(trace_count: int = D1_TRACES, action_seed: int = TEST_SEED) -> dict:
    """Mean per-step reward of ``static`` and of a uniform 4-choice policy, raw and F2-scaled."""
    traces = test_range_traces(trace_count)
    regimes = [workloads.training_episode(workloads.STAGE3, TEST_SEED, e)[1].regime for e in range(trace_count)]
    policy = UniformRandomPolicy(4, np.random.default_rng(seeds.training_streams(action_seed)[1]))
    rows = []
    for index, trace in enumerate(traces):
        cost = reward.static_cost(trace)
        per_step = cost / EPISODE_STEPS
        for name, controller in (("static", StaticBaseline()), ("uniform4", policy)):
            outcome = episode(controller, trace, test_range_reset(index))
            rows.append({"regime": regimes[index], "controller": name, "static_cost": cost,
                         "mean_reward_raw": float(np.mean(outcome["rewards"])),
                         "mean_reward_scaled": float(np.mean(np.asarray(outcome["rewards"]) / per_step))})
    table: dict = defaultdict(dict)
    for regime in sorted({row["regime"] for row in rows}):
        for name in ("static", "uniform4"):
            group = [row for row in rows if row["regime"] == regime and row["controller"] == name]
            table[regime][name] = {key: float(np.mean([row[key] for row in group]))
                                   for key in ("mean_reward_raw", "mean_reward_scaled")}
    return {"diagnostic": "D2", "traces": trace_count, "per_regime": dict(table), "rows": rows}


# ---------------------------------------------------------------------------------- D3
def d3(output_dir: Any, iterations: int = 2, n_envs: int = 2) -> dict:
    """AT3-EQ-1 at full validation: rl3 F0 under STAGE2 against ``rl.train.train``, seed 12_000."""
    from rl import train as train2
    from rl.settings import GRID_BY_ID, PPOSettings
    from rl3 import train as train3
    from rl3.settings import MODELS

    if iterations > 2:
        raise ValueError("Gate 3A runs are at most 2 iterations")
    root = require_outside_repo(output_dir)
    result = {}
    for model_id, config_id in MODELS.items():
        settings = PPOSettings(n_envs=n_envs)
        s2 = train2.train(model_id, 12_000, GRID_BY_ID[config_id], iterations, root / "stage2", settings=settings,
                          evaluate_every=1)
        s3 = train3.train3(model_id, "F0", 12_000, iterations, root / "stage3", scheme=workloads.STAGE2,
                           settings=settings, evaluate_every=1)
        same_params = [a["parameters_sha256"] == b["parameters_sha256"]
                       for a, b in zip(s2["checkpoints"], s3["checkpoints"], strict=True)]
        same_scores = [a["validation_score"] == b["validation_score"]
                       for a, b in zip(s2["checkpoints"], s3["checkpoints"], strict=True)]
        result[model_id] = {"checkpoints": len(same_params), "parameters_identical": all(same_params),
                            "validation_scores_identical": all(same_scores),
                            "validation_scores": [c["validation_score"] for c in s3["checkpoints"]],
                            "pass": all(same_params) and all(same_scores)}
    return {"diagnostic": "D3", "training_seed": 12_000, "iterations": iterations, "n_envs": n_envs,
            "validation_traces": 21, "models": result, "pass": all(r["pass"] for r in result.values())}


# ---------------------------------------------------------------------------------- D4
def stage2_selected_scores(root: Path = REPO_ROOT) -> dict[str, list[float]]:
    """Recorded Gate 2C validation scores of the Stage 2 primary selections (read, never re-evaluated)."""
    from rl3.settings import MODELS

    data = json.loads((root / STAGE2_SELECTION).read_text(encoding="utf-8"))
    scores: dict[str, list[float]] = {model: [] for model in MODELS}
    for run in data["runs"]:
        if run["variant"] == "primary" and run["model_id"] in MODELS:
            scores[run["model_id"]].append(float(run["selected"]["validation_score"]))
    return scores


def d4() -> dict:
    """Baseline validation scores, the exit threshold, and the D4 checkpoint of S3-23."""
    baselines = validation_baseline_scores()
    const_quota = evaluate.validate(ConstQuotaReference(), evaluate.validation_entries())["score"]
    threshold = selection.exit_threshold(baselines)
    stage2 = stage2_selected_scores()
    checkpoint_finding = {model: {"min": min(values), "max": max(values), "mean": float(np.mean(values)),
                                  "seeds": len(values), "below_threshold": sum(v < threshold for v in values),
                                  "mean_below_threshold": float(np.mean(values)) < threshold}
                          for model, values in stage2.items()}
    return {"diagnostic": "D4", "validation_traces": 21, "baseline_scores": baselines,
            "const_quota_reference_score": const_quota, "exit_threshold": threshold,
            "stage2_selected_validation_scores": stage2, "d4_checkpoint": checkpoint_finding,
            "stage2_m4_already_meets_threshold": checkpoint_finding["m4_gatv2_gru"]["mean_below_threshold"]}


# ---------------------------------------------------------------------------------- D5
def d5(output_dir: Any, trace_count: int = D5_TRACES) -> dict:
    """Seconds per ``static`` replay, uncached (fresh replays) and cached (read from the file)."""
    root = require_outside_repo(output_dir)
    traces = test_range_traces(trace_count)
    path = root / "d5_static_costs.json"
    if path.exists():
        raise FileExistsError(path)
    started = time.perf_counter()
    cache = reward.StaticCostCache(path)
    uncached_costs = cache.costs(traces)
    uncached = time.perf_counter() - started
    cache.save()
    started = time.perf_counter()
    reloaded = reward.StaticCostCache(path)
    cached_costs = reloaded.costs(traces)
    cached = time.perf_counter() - started
    if cached_costs != uncached_costs or reloaded.computed != 0 or cache.computed != trace_count:
        raise RuntimeError("cached and fresh static costs differ")
    return {"diagnostic": "D5", "traces": trace_count, "uncached_seconds": uncached, "cached_seconds": cached,
            "seconds_per_replay": uncached / trace_count, "seconds_per_cached_lookup": cached / trace_count,
            "costs_identical": True}


def run_all(output_dir: Any) -> dict:
    root = require_outside_repo(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    meta = {"spec_version": SPEC_LABEL, "git_commit": git_commit()}
    reports = {}
    for name, make in (("d1", d1), ("d2", d2), ("d4", d4), ("d5", lambda: d5(root)),
                       ("d3", lambda: d3(root / "d3"))):
        started = time.perf_counter()
        report = {**meta, **make(), "seconds": time.perf_counter() - started}
        checkpoint.write_json_new(root / f"{name}.json", string_keys(report))
        reports[name] = report
    return reports


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    everything = commands.add_parser("all", help="D1 to D5")
    everything.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    reports = run_all(args.output_dir)
    print(json.dumps({"D3_pass": reports["d3"]["pass"], "D4_threshold": reports["d4"]["exit_threshold"],
                      "D5_seconds_per_replay": reports["d5"]["seconds_per_replay"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
