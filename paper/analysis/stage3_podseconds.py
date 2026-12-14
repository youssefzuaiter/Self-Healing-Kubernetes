"""Descriptive pod-seconds evaluation of the 30 selected Stage 3 checkpoints (authorized 2026-12-05).

Gate 3B recorded only ``S_val`` for each checkpoint. This script replays every selected
checkpoint in ``results/stage3/gate3b/gate3b_selection.json`` on the 21 validation traces,
through the frozen ``run_episode``, and keeps the full episode metrics: pod-seconds, the
weighted cost terms, latency percentiles, scaling events and shield counts. It also runs
static, sim_hpa, tuned_reactive_threshold and the CONST-QUOTA reference on the same traces.

It changes nothing that Gate 3B decided. It uses no sealed trace and trains nothing. It
imports rl/, rl3/ and sim/ read-only and refuses to run if any tracked file there differs
from HEAD.

Checks, each fatal on failure:
  * every checkpoint file matches the SHA-256 recorded at selection;
  * every per-trace cost and static cost equals the value in the checkpoint's sidecar, exactly;
  * every recomputed S_val equals ``selected.validation_score``, exactly;
  * the sim_hpa and tuned S_val equal ``exit_rule.baseline_scores``, exactly;
  * the per-arm means equal ``per_model.*.means`` to within 1e-12;
  * no episode has a shield fallback.

Run from the repository root, with the project venv:

    PYTHONPATH=. ~/rl_autoscaler_artifacts/venv-rl/bin/python -B paper/analysis/stage3_podseconds.py

Outputs (each written once; the script refuses to overwrite):
  * ``~/rl_autoscaler_artifacts/stage3/podseconds/episodes.json``: one row per episode;
  * ``paper/analysis/stage3_podseconds.json``: per-run and per-arm means, and the checks.
"""
from __future__ import annotations

import json
import math
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[2]
SELECTION = REPO / "results/stage3/gate3b/gate3b_selection.json"
EPISODES_OUT = Path.home() / "rl_autoscaler_artifacts/stage3/podseconds/episodes.json"
SUMMARY_OUT = REPO / "paper/analysis/stage3_podseconds.json"
GUARDED = ("rl", "rl3", "sim", "tests", "tools", "docs", "CLAUDE.md", "results")
MEAN_TOLERANCE = 1e-12

# The Gate 2C results report, section 7.5, column order.
METRICS = ("total_cost", "slo_cost", "failure_cost", "resource_cost", "scaling_cost", "p95_ms", "p99_ms",
           "slo_substeps", "failure_proxy", "pod_seconds", "scaling_events", "overrides", "fallbacks")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def require_clean_tree() -> str:
    """The evaluated code is HEAD's code: no tracked change under the guarded paths."""
    changed = git("status", "--porcelain", "--untracked-files=no", "--", *GUARDED)
    if changed:
        raise SystemExit(f"tracked files differ from HEAD; refusing to run:\n{changed}")
    return git("rev-parse", "HEAD")


def episode_row(manifest: Mapping[str, Any], static_cost: float) -> dict:
    m = manifest["metrics"]
    if m["shield_fallback_count"] != 0:
        raise RuntimeError(f"{manifest['controller']['name']} on {manifest['workload']['name']}: shield fallback")
    w = m["weighted_cost_sums"]
    cost = -m["total_reward"]
    return {
        "controller": manifest["controller"]["name"],
        "trace": manifest["workload"]["name"], "trace_sha256": manifest["workload"]["sha256"],
        "reset_seed": manifest["seed"],
        "cost": cost, "static_cost": static_cost, "log_cost_ratio": math.log(cost / static_cost),
        "total_cost": w["total_cost"], "slo_cost": w["slo_violation"], "failure_cost": w["failure_cost"],
        "resource_cost": w["resource_cost"], "scaling_cost": w["scaling_cost"],
        "p95_ms": m["substep_latency_proxy_ms"]["p95"], "p99_ms": m["substep_latency_proxy_ms"]["p99"],
        "slo_substeps": m["slo_violation_substeps"], "failure_proxy": m["mean_e2e_failure_proxy"],
        "pod_seconds": m["total_pod_seconds"], "scaling_events": m["total_scaling_events"],
        "overrides": m["shield_arbitration_override_count"], "fallbacks": m["shield_fallback_count"],
    }


def run_controller(controller: Any, entries: Sequence, static: Sequence[float]) -> list[dict]:
    from sim.runner import run_episode

    return [episode_row(run_episode(controller, trace, seed=reset_seed), static_cost)
            for (trace, reset_seed), static_cost in zip(entries, static, strict=True)]


def score(rows: Sequence[dict]) -> float:
    """``rl.evaluate.validate``'s formula, summed in the same order."""
    return sum(row["log_cost_ratio"] for row in rows) / len(rows)


def means(rows: Sequence[dict]) -> dict:
    return {key: statistics.fmean(row[key] for row in rows) for key in METRICS}


def check_against_sidecar(rows: Sequence[dict], sidecar: Mapping[str, Any], run: str) -> None:
    recorded = sidecar["validation"]["traces"]
    if len(recorded) != len(rows):
        raise AssertionError(f"{run}: {len(rows)} episodes, the sidecar has {len(recorded)}")
    for row, old in zip(rows, recorded, strict=True):
        if (row["trace"], row["trace_sha256"], row["reset_seed"]) != (old["name"], old["sha256"], old["reset_seed"]):
            raise AssertionError(f"{run}: trace order differs from the sidecar at {row['trace']}")
        if row["cost"] != old["cost"] or row["static_cost"] != old["static_cost"]:
            raise AssertionError(f"{run} on {row['trace']}: cost {row['cost']!r} vs recorded {old['cost']!r}, "
                                 f"static {row['static_cost']!r} vs {old['static_cost']!r}")
        if row["scaling_events"] != old["scaling_events"] or row["overrides"] != old["overrides"]:
            raise AssertionError(f"{run} on {row['trace']}: scaling events or overrides differ from the sidecar")


def write_new(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=1, sort_keys=True)
        stream.write("\n")


def main() -> int:
    for path in (EPISODES_OUT, SUMMARY_OUT):
        if path.exists():
            raise SystemExit(f"{path} exists; this evaluation writes each output once")
    commit = require_clean_tree()
    started = time.perf_counter()

    from rl import evaluate
    from rl.checkpoint import file_sha256, sidecar_path
    from rl.const_quota import ConstQuotaReference
    from rl3.controllers import RL3Controller
    from sim.baselines import SimHPABaseline, StaticBaseline, TunedReactiveThresholdController

    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    entries = evaluate.validation_entries()
    static = evaluate.static_costs(entries)
    episodes: list[dict] = []
    runs: list[dict] = []

    for record in selection["runs"]:
        chosen = record["selected"]
        weights = Path(chosen["weights"])
        digest = file_sha256(weights)
        if digest != chosen["checkpoint_sha256"]:
            raise AssertionError(f"{record['run']}: checkpoint SHA-256 {digest} differs from the selection record")
        sidecar = json.loads(sidecar_path(weights).read_text(encoding="utf-8"))
        controller = RL3Controller.from_checkpoint(weights)
        tic = time.perf_counter()
        rows = run_controller(controller, entries, static)
        check_against_sidecar(rows, sidecar, record["run"])
        recomputed = score(rows)
        if recomputed != chosen["validation_score"]:
            raise AssertionError(f"{record['run']}: S_val {recomputed!r} vs recorded {chosen['validation_score']!r}")
        for row in rows:
            row.update(run=record["run"], model_id=record["model_id"], arm=record["arm"],
                       training_seed=record["training_seed"], iteration=chosen["iteration"])
        episodes.extend(rows)
        runs.append({"run": record["run"], "model_id": record["model_id"], "arm": record["arm"],
                     "training_seed": record["training_seed"], "iteration": chosen["iteration"],
                     "checkpoint_sha256": digest, "s_val": recomputed, "means": means(rows),
                     "seconds": time.perf_counter() - tic})
        print(f"{record['run']:<42} S_val {recomputed:+.4f}  pod-s {runs[-1]['means']['pod_seconds']:>9,.0f}  "
              f"({runs[-1]['seconds']:.1f} s)", flush=True)

    references = {}
    for controller in (StaticBaseline(), SimHPABaseline(), TunedReactiveThresholdController(), ConstQuotaReference()):
        rows = run_controller(controller, entries, static)
        for row in rows:
            row.update(run=controller.name, model_id=None, arm=None, training_seed=None, iteration=None)
        episodes.extend(rows)
        references[controller.name] = {"s_val": score(rows), "means": means(rows)}
        print(f"{controller.name:<42} S_val {references[controller.name]['s_val']:+.4f}  "
              f"pod-s {references[controller.name]['means']['pod_seconds']:>9,.0f}", flush=True)

    recorded_baselines = selection["exit_rule"]["baseline_scores"]
    for name, value in recorded_baselines.items():
        if references[name]["s_val"] != value:
            raise AssertionError(f"{name}: S_val {references[name]['s_val']!r} vs exit-rule record {value!r}")

    arms: dict[str, dict] = {}
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for run in runs:
        grouped[(run["model_id"], run["arm"])].append(run)
    for (model_id, arm), members in sorted(grouped.items()):
        s_mean = statistics.fmean(run["s_val"] for run in members)
        recorded = selection["per_model"][model_id]["means"][arm]
        if abs(s_mean - recorded) > MEAN_TOLERANCE:
            raise AssertionError(f"{model_id} {arm}: mean S_val {s_mean!r} vs per_model record {recorded!r}")
        arms[f"{model_id}/{arm}"] = {
            "model_id": model_id, "arm": arm, "seeds": [run["training_seed"] for run in members],
            "s_val_mean": s_mean,
            "means": {key: statistics.fmean(run["means"][key] for run in members) for key in METRICS},
        }

    import torch

    summary = {
        "description": "Descriptive replay of the 30 selected Stage 3 checkpoints on the 21 validation traces. "
                       "Means are over the 21 traces, then over the 3 seeds for an arm.",
        "authorization": "2026-12-05 16:55 +0300, 'Authorize it'; ~/rl_autoscaler_artifacts/stage3/authorizations/"
                         "RECORD.txt",
        "git_commit": commit, "selection_file": str(SELECTION.relative_to(REPO)),
        "selection_sha256": file_sha256(SELECTION), "episodes_file": str(EPISODES_OUT),
        "metrics": list(METRICS), "episodes": len(episodes), "validation_traces": len(entries),
        "checks": {
            "checkpoint_sha256_match": True, "per_trace_cost_matches_sidecar": True,
            "s_val_reproduced_exactly": True, "baseline_s_val_reproduced_exactly": True,
            "arm_means_match_per_model_within": MEAN_TOLERANCE, "shield_fallbacks": 0,
        },
        "references": references, "arms": arms, "runs": runs,
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "platform": platform.platform()},
        "wall_seconds": time.perf_counter() - started,
    }
    write_new(EPISODES_OUT, {"git_commit": commit, "rows": episodes})
    summary["episodes_sha256"] = file_sha256(EPISODES_OUT)
    write_new(SUMMARY_OUT, summary)
    print(f"\nall checks passed; {len(episodes)} episodes in {summary['wall_seconds']:.0f} s")
    print(f"wrote {EPISODES_OUT}\nwrote {SUMMARY_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
