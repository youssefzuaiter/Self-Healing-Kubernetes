"""Describe the judged controllers: how many pods they use, and what their cost is made of.

Run after ``headroom.retrain judge``, on the same 420 check traces, so it decides nothing. Every
controller goes through the frozen simulator. The ten selected Stage 2 M4 networks, trained with
PPO, are scored here too: same architecture and same observation, another way of training.

    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B -m headroom.replay --new DIR3 --pilot DIR

Writes headroom/results/check_replay.json once. Fatal checks: every network file matches its
recorded hash, and every cost matches check.json (to 1e-12) for the controllers judged there.
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from headroom import fast, pilot, retrain
from headroom.run import frozen_costs
from rl import evaluate
from rl.checkpoint import file_sha256
from rl.const_quota import ConstQuotaReference
from rl.controllers import RLController
from rl.settings import configure_torch
from sim.baselines import SimHPABaseline, StaticBaseline, TunedReactiveThresholdController

REPO = Path(__file__).resolve().parents[1]
SELECTION = REPO / "results/gate2c/gate2c_selection.json"
OUT = REPO / "headroom/results/check_replay.json"
COLUMNS = ("score", "cost", "slo_failure", "resource", "scaling", "pod_seconds", "scaling_events")
MODEL = "m4_gatv2_gru"


def ppo_runs() -> list[dict]:
    """The ten selected M4 networks of the Stage 2 final runs."""
    runs = [r for r in json.loads(SELECTION.read_text())["runs"]
            if r["model_id"] == MODEL and r["variant"] == "primary"]
    if sorted(r["training_seed"] for r in runs) != list(range(10000, 10010)):
        raise RuntimeError("expected the ten Stage 2 final seeds")
    for record in runs:
        if file_sha256(Path(record["selected"]["weights"])) != record["selected"]["checkpoint_sha256"]:
            raise RuntimeError(f"{record['run']}: the network file changed since it was selected")
    return runs


def row(static: float, cost: float, slo_failure: float, resource: float, scaling: float, pods: float,
        events: float) -> list[float]:
    return [math.log(cost / static), cost, slo_failure, resource, scaling, pods, events]


def from_controller(controller, trace) -> list[float]:
    cost, metrics = evaluate.episode_cost(controller, trace, 0)
    parts = metrics["weighted_cost_sums"]
    return row(fast.hold(trace.values).cost, cost, parts["slo_violation"] + parts["failure_cost"],
               parts["resource_cost"], parts["scaling_cost"], metrics["total_pod_seconds"],
               metrics["total_scaling_events"])


def from_schedule(run: fast.Run, trace) -> list[float]:
    parts = frozen_costs(trace, 0, run.approved)
    return row(fast.hold(trace.values).cost, parts["cost"], parts["slo"] + parts["failure"], parts["resources"],
               parts["scaling"], parts["pod_seconds"], int(np.abs(run.approved).sum()))


def episode(job) -> list[float]:
    kind, what, index = job
    trace = retrain.traces("check")[index]
    if kind == "network":
        agent, _ = pilot.load_run(*what)
        return from_controller(pilot.controller(agent, what[1]), trace)
    if kind == "ppo":
        return from_controller(RLController.from_checkpoint(Path(what)), trace)
    if kind == "rule":
        controllers = {"static": StaticBaseline, "hpa_0.70": SimHPABaseline, "const_quota": ConstQuotaReference,
                       "threshold_rule": TunedReactiveThresholdController}
        return from_controller(controllers[what](), trace)
    if kind == "hpa":
        return from_schedule(fast.hpa(trace.values, *what), trace)
    return from_schedule(fast.planner(trace.values, False, 24, 0.9), trace)


def describe(new: Path, pilot_dir: Path) -> dict:
    judged = json.loads((new / "check.json").read_text())
    rule = json.loads((new / "rule.json").read_text())
    ppo = ppo_runs()
    members = {
        "static": [("rule", "static")], "tuned_rule": [("hpa", (rule["targets"], rule["tolerance"]))],
        "hpa_0.70": [("rule", "hpa_0.70")], "threshold_rule": [("rule", "threshold_rule")],
        "const_quota": [("rule", "const_quota")], "planner": [("planner", None)],
        "new_networks": [("network", (new, run)) for run in retrain.RUNS],
        "pilot_networks": [("network", (pilot_dir, run)) for run in pilot.FINAL_RUNS],
        "ppo_networks": [("ppo", record["selected"]["weights"]) for record in ppo],
    }
    count = len(retrain.traces("check"))
    rows = {}
    with ProcessPoolExecutor(4, initializer=configure_torch) as pool:
        for name, jobs in members.items():
            flat = list(pool.map(episode, [(*job, i) for job in jobs for i in range(count)], chunksize=10))
            rows[name] = np.array(flat).reshape(len(jobs), count, len(COLUMNS))
            print(f"{name:15s}", dict(zip(COLUMNS, rows[name].mean((0, 1)).round(4).tolist())), flush=True)
    worst = max(float(np.abs(rows[name][:, :, 0].mean(0) - judged["by_trace"][name]).max())
                for name in members if name in judged["by_trace"])
    if worst > 1e-12:
        raise RuntimeError(f"a score differs from check.json by {worst}")
    score = {name: values[:, :, 0].mean(0) for name, values in rows.items()}
    return {
        "description": "Replay of the controllers judged in check.json, and of the ten selected Stage 2 M4 networks, "
                       "on the 420 check traces. Done after judging; it decides nothing.",
        "columns": COLUMNS, "traces": count, "largest_difference_from_check_json": worst,
        "means": {name: dict(zip(COLUMNS, values.mean((0, 1)).tolist())) for name, values in rows.items()},
        "by_run": {name: values.mean(1).tolist() for name, values in rows.items() if len(values) > 1},
        "ppo_runs": [record["run"] for record in ppo],
        "ppo_validation_scores": [record["selected"]["validation_score"] for record in ppo],
        "ppo_against_tuned_rule": retrain.compare(score["ppo_networks"], score["tuned_rule"]),
        "new_against_ppo": retrain.compare(score["new_networks"], score["ppo_networks"]),
        "near_limit": [i for i, trace in enumerate(retrain.traces("check"))
                       if retrain.NEAR_RATES[0] < retrain.sustained_peak(trace.values) < retrain.NEAR_RATES[1]],
        "by_trace": {name: {"score": values[:, :, 0].mean(0).tolist(), "cost": values[:, :, 1].mean(0).tolist(),
                            "pod_seconds": values[:, :, 5].mean(0).tolist()} for name, values in rows.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    args = parser.parse_args()
    if OUT.exists():
        raise FileExistsError(OUT)
    fast.library(), pilot.library()
    report = describe(args.new, args.pilot)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print({key: report[key] for key in ("ppo_against_tuned_rule", "new_against_ppo")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
