"""Run the headroom check on the 21 validation traces and write one JSON file.

    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B -m headroom.run rules     --out DIR
    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B -m headroom.run planner   --out DIR
    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B -m headroom.run foresight --out DIR

Scores are S_val: the mean over traces of ln(cost / static cost). Lower is better.

Tuned scores are given twice. "In sample" picks the best setting on the same 21 traces it is
scored on, so it flatters the rule. "Leave one out" picks the setting on 20 traces, scores the
one left out, and repeats for each trace.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from headroom import fast
from rl import evaluate
from sim.env import MicroserviceMeshEnv

TARGETS = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30 to 0.95
TOLERANCES = [0.0, 0.05, 0.10, 0.15, 0.20]
THRESHOLD_DRAWS = 40_000
LOOKAHEADS = [4, 8, 12, 24, 48]
SEARCH = {"iterations": 2_000_000, "seeds": [0, 1], "starts": ["sim_hpa", "hold", "const_quota", "planner"]}
WORKERS = 4


@lru_cache(maxsize=1)
def entries():
    return evaluate.validation_entries()


@lru_cache(maxsize=1)
def static_costs() -> np.ndarray:
    return np.array([fast.hold(trace.values).cost for trace, _ in entries()])


def log_ratios(rule) -> np.ndarray:
    return np.array([math.log(rule(trace.values).cost / cost) for (trace, _), cost in zip(entries(), static_costs())])


def _hpa_row(config) -> np.ndarray:
    return log_ratios(lambda v: fast.hpa(v, config[:4], config[4]))


def _threshold_row(config) -> np.ndarray:
    return log_ratios(lambda v: fast.threshold(v, config))


def _planner_row(config) -> np.ndarray:
    return log_ratios(lambda v: fast.planner(v, know_future=False, lookahead=config[0], target=config[1]))


def summarize(configs, matrix: np.ndarray) -> dict:
    """``matrix`` is configs x traces of log cost ratios."""
    total = matrix.sum(axis=1)
    best = int(np.argmin(total))
    left_out = []
    for trace in range(matrix.shape[1]):
        chosen = int(np.argmin(total - matrix[:, trace]))
        left_out.append(float(matrix[chosen, trace]))
    return {"settings_tried": len(configs), "best_setting": list(configs[best]),
            "in_sample": float(matrix[best].mean()), "in_sample_by_trace": matrix[best].tolist(),
            "leave_one_out": float(np.mean(left_out)), "leave_one_out_by_trace": left_out}


def threshold_configs() -> list[tuple]:
    rng = np.random.default_rng(0)
    configs = [fast.THRESHOLD_DEFAULT]
    while len(configs) < THRESHOLD_DRAWS:
        low, medium, high = np.sort(rng.uniform(0.1, 1.0, 3))
        queue_medium, queue_high = np.sort(rng.uniform(0.0, 0.6, 2))
        configs.append(tuple(round(float(v), 3) for v in (high, medium, low, queue_high, queue_medium)))
    return configs


def rules(pool) -> dict:
    shared = [(t,) * 4 + (tol,) for t in TARGETS for tol in TOLERANCES]
    separate = [(*t, tol) for t in itertools.product(TARGETS, repeat=4) for tol in TOLERANCES]
    thresholds = threshold_configs()
    report = {"sim_hpa": float(log_ratios(fast.hpa).mean()), "threshold": float(log_ratios(fast.threshold).mean()),
              "const_quota": float(log_ratios(fast.const_quota).mean()),
              "sim_hpa_by_trace": log_ratios(fast.hpa).tolist(),
              "threshold_by_trace": log_ratios(fast.threshold).tolist()}
    for name, configs, row in (("hpa_one_target", shared, _hpa_row), ("hpa_target_per_service", separate, _hpa_row),
                               ("threshold_tuned", thresholds, _threshold_row)):
        matrix = np.array(list(pool.map(row, configs, chunksize=200)))
        report[name] = summarize(configs, matrix)
        print(name, report[name]["best_setting"], round(report[name]["in_sample"], 4),
              round(report[name]["leave_one_out"], 4), flush=True)
    return report


def planner(pool) -> dict:
    configs = [(h, target) for h in LOOKAHEADS for target in (0.5, 0.6, 0.7, 0.8, 0.9)]
    matrix = np.array(list(pool.map(_planner_row, configs)))
    report = summarize(configs, matrix)
    report["all_settings"] = [{"lookahead": h, "base_target": t, "score": float(row.mean())}
                              for (h, t), row in zip(configs, matrix)]
    print(report["best_setting"], round(report["in_sample"], 4), round(report["leave_one_out"], 4), flush=True)
    return report


def frozen_costs(trace, reset_seed: int, approved: np.ndarray) -> dict:
    """Replay approved deltas in the frozen simulator and split the episode cost."""
    env = MicroserviceMeshEnv(trace.values)
    env.reset(seed=reset_seed)
    totals = {"cost": 0.0, "slo": 0.0, "failure": 0.0, "resources": 0.0, "scaling": 0.0, "pod_seconds": 0.0}
    for row in approved:
        _, reward, _, _, info = env.step(env.shield.approve(tuple(int(v) for v in row)))
        if not np.array_equal(info["approved_delta"], row):
            raise RuntimeError("the frozen shield changed a replayed action")
        parts = info["reward_components"]
        totals["cost"] -= reward
        totals["slo"] += 2.0 * parts["slo_violation"]
        totals["failure"] += 5.0 * parts["failure_cost"]
        totals["resources"] += 0.5 * parts["resource_cost"]
        totals["scaling"] += 0.2 * parts["scaling_cost"]
        totals["pod_seconds"] += float(info["substeps"]["occupancy"].sum())
    return totals


def _chain(job) -> tuple:
    index, start, seed = job
    values = entries()[index][0].values
    first = {"sim_hpa": fast.hpa, "hold": fast.hold, "const_quota": fast.const_quota,
             "planner": lambda v: fast.planner(v, know_future=True, lookahead=60)}[start](values)
    found = fast.search(values, first.targets, SEARCH["iterations"], seed)
    return index, start, seed, found.cost, found.approved


def foresight(pool) -> dict:
    jobs = [(i, start, seed) for i in range(len(entries())) for start in SEARCH["starts"] for seed in SEARCH["seeds"]]
    chains: dict[int, list] = {}
    for done, (index, start, seed, cost, approved) in enumerate(pool.map(_chain, jobs), 1):
        chains.setdefault(index, []).append((cost, start, seed, approved))
        if done % 8 == 0:
            print(f"{done}/{len(jobs)} searches", flush=True)
    traces = []
    for index, (trace, reset_seed) in enumerate(entries()):
        ranked = sorted(chains[index], key=lambda chain: chain[0])
        cost, start, seed, approved = ranked[0]
        split = frozen_costs(trace, reset_seed, approved)
        if not math.isclose(split["cost"], cost, rel_tol=1e-10):
            raise RuntimeError(f"{trace.name}: the frozen simulator gives {split['cost']}, the search {cost}")
        static = float(static_costs()[index])
        traces.append({"index": index, "name": trace.name, "static_cost": static,
                       "log_cost_ratio": math.log(cost / static), "best_start": start, "best_seed": seed,
                       "chain_costs": [chain[0] for chain in ranked], "known_future": split,
                       "sim_hpa": frozen_costs(trace, reset_seed, fast.hpa(trace.values).approved),
                       "approved": approved.tolist()})
    return {"settings": SEARCH, "score": float(np.mean([t["log_cost_ratio"] for t in traces])), "traces": traces}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("rules", "planner", "foresight"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    path = args.out / f"{args.part}.json"
    if path.exists():
        raise FileExistsError(path)
    args.out.mkdir(parents=True, exist_ok=True)
    fast.library()  # compile once, before the workers start
    started = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        report = {"rules": rules, "planner": planner, "foresight": foresight}[args.part](pool)
    root = Path(__file__).resolve().parents[1]
    report["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                                          check=True).stdout.strip()
    report["seconds"] = time.perf_counter() - started
    part = path.with_suffix(f".{os.getpid()}.part")
    part.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    part.replace(path)
    print(f"wrote {path} in {report['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
