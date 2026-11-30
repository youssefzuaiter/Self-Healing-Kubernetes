"""Gate 2B: the tuning launcher and configuration selection (SPEC_03 Sections 1.9, 4.2, 5.5, RL-31).

    python -B -m rl.tune run --output-dir DIR --processes 4   # the 80 tuning runs
    python -B -m rl.tune select --output-dir DIR              # the configuration per primary model

Each run is ``python -B -m rl.train run`` in its own single-threaded process, so its result
depends only on its model, training seed and configuration, never on the number of
processes, the launch order or the worker. Runs start longest first.

A run counts as complete only when its ``summary.json`` matches the plan and every
checkpoint file matches its recorded SHA-256. An incomplete run directory is moved aside,
never deleted, and the run restarts from scratch, logged as an infrastructure incident
(Section 5.5). A run that exits with an error, or ends incomplete, stops the campaign: no
new run starts, and the problem is reported.

Everything is written under ``--output-dir``, which must be outside the repository.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from rl import checkpoint, seeds
from rl.settings import GRID, GRID_BY_ID, PRIMARY_MODELS, SPEC_VERSION, TUNING, VARIANTS
from rl.train import REPO_ROOT, git_commit, machine_info, require_outside_repo

TUNING_SEEDS = seeds.TUNING_SEEDS
CONFIG_ORDER = {hp.config_id: index for index, hp in enumerate(GRID)}
# Longest runs first, from the AT-E2E-5 training time per 10 iterations: Model 4 22.8 s,
# Model 3 20.8 s, Model 3-self-loop 20.7 s, Model 1 14.3 s, Model 2 13.5 s. Order changes
# only the wall-clock time, never a result.
LONGEST_FIRST = ("m4_gatv2_gru", "m3_gatv2_w8", "m3_gatv2_w8_selfloop", "m1_mlp_w1", "m2_mlp_w8")
INHERITS = {"m3_gatv2_w8_complete": "m3_gatv2_w8"}  # Section 1.9: secondary, not tuned
STATUSES = ("completed", "collapsed", "numerical_failure")
RUNS, INCOMPLETE, LOGS = "runs", "incomplete", "logs"
CAMPAIGN_LOG = "campaign_log.jsonl"
SELECTION_FILE = "gate2b_selection.json"

if sorted(LONGEST_FIRST) != sorted(PRIMARY_MODELS):
    raise RuntimeError("LONGEST_FIRST must list exactly the primary models")


@dataclass(frozen=True)
class RunSpec:
    """One training run. Gate 2B runs are all ``primary``; Gate 2C adds the RL-34 variants."""

    model_id: str
    training_seed: int
    config_id: str
    iterations: int
    variant: str = "primary"

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown run variant {self.variant!r}")

    @property
    def name(self) -> str:
        """The directory ``rl.train`` creates for this run."""
        return f"rl_{self.model_id}_s{self.training_seed}_{self.config_id}{VARIANTS[self.variant]['suffix']}"

    def command(self, runs_root: Path) -> list[str]:
        command = [sys.executable, "-B", "-m", "rl.train", "run", "--model", self.model_id,
                   "--seed", str(self.training_seed), "--config", self.config_id,
                   "--iterations", str(self.iterations), "--output-dir", str(runs_root)]
        return command if self.variant == "primary" else command + ["--variant", self.variant]


# ---------------------------------------------------------------------------------- plan
def _distinct(name: str, values: Sequence[Any], allowed: Sequence[Any]) -> tuple:
    values = tuple(values)
    if not values:
        raise ValueError(f"no {name} given")
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {name}: {values}")
    outside = [value for value in values if value not in allowed or isinstance(value, bool)]
    if outside:
        raise ValueError(f"{name} outside the Gate 2B search: {outside}")
    return values


def plan(models: Sequence[str] = PRIMARY_MODELS, configs: Sequence[str] = tuple(GRID_BY_ID),
         training_seeds: Sequence[int] = TUNING_SEEDS, iterations: int = TUNING.iterations) -> list[RunSpec]:
    """The Gate 2B runs, longest first. Defaults: all 80 runs of 120 iterations.

    Subsets and fewer iterations exist for tests; nothing outside the search is accepted.
    """
    models = _distinct("models", models, PRIMARY_MODELS)
    configs = _distinct("configurations", configs, tuple(GRID_BY_ID))
    training_seeds = _distinct("training seeds", training_seeds, TUNING_SEEDS)
    if type(iterations) is not int or not 1 <= iterations <= TUNING.iterations:
        raise ValueError(f"iterations must be an int in [1, {TUNING.iterations}], got {iterations!r}")
    ordered_configs = sorted(configs, key=CONFIG_ORDER.__getitem__)
    return [RunSpec(model_id, int(seed), config_id, iterations)
            for model_id in LONGEST_FIRST if model_id in models
            for config_id in ordered_configs for seed in training_seeds]


def require_clean_commit(commit: str) -> str:
    """Gate 2B runs must record a clean, committed tree as ``train_git_commit``."""
    if commit == "unavailable" or commit.endswith("-dirty"):
        raise RuntimeError(f"Gate 2B runs need a clean committed tree; git reports {commit!r}")
    return commit


# ------------------------------------------------------------------------------ verify
def incomplete_reason(run_dir: Path, spec: RunSpec) -> Optional[str]:
    """``None`` if the run finished and its files are intact, otherwise why it is incomplete."""
    run_dir = Path(run_dir).resolve()
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return "no summary.json: the run did not finish"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return f"summary.json is unreadable: {error}"
    expected = {"model_id": spec.model_id, "training_seed": spec.training_seed, "config_id": spec.config_id,
                "iterations_requested": spec.iterations}
    for key, value in expected.items():
        if summary.get(key) != value:
            return f"summary.json has {key} {summary.get(key)!r}, expected {value!r}"
    variant = summary.get("variant", "primary")  # Gate 2B summaries predate the field: all primary
    if variant != spec.variant:
        return f"summary.json has variant {variant!r}, expected {spec.variant!r}"
    status = summary.get("status")
    if status not in STATUSES:
        return f"summary.json has unknown status {status!r}"
    if status != "numerical_failure" and summary.get("iterations_completed") != spec.iterations:
        return f"{status} run completed {summary.get('iterations_completed')} of {spec.iterations} iterations"
    records = summary.get("checkpoints") or []
    if not records or records[0].get("iteration") != 0:
        return "no iteration-0 checkpoint"
    for record in records:
        weights = Path(record["weights"]).resolve()
        if weights.parent != run_dir:
            return f"checkpoint {weights} is outside the run directory"
        if not weights.is_file() or not checkpoint.sidecar_path(weights).is_file():
            return f"checkpoint {weights.name} or its sidecar is missing"
        if checkpoint.file_sha256(weights) != record["checkpoint_sha256"]:
            return f"checkpoint {weights.name} does not match its recorded SHA-256"
    if summary.get("selected_checkpoint") not in records:
        return "the selected checkpoint is not one of the run's checkpoints"
    return None


def _aside(folder: Path, name: str) -> Path:
    attempt = 1
    while (folder / f"{name}.attempt{attempt}").exists():
        attempt += 1
    return folder / f"{name}.attempt{attempt}"


def prepare(specs: Sequence[RunSpec], output_dir: Any, log: Callable[[dict], None]) -> tuple[list, list]:
    """Split the plan into runs to launch and runs already complete; move incomplete runs aside."""
    root = require_outside_repo(output_dir)
    runs_root = root / RUNS
    runs_root.mkdir(parents=True, exist_ok=True)
    pending, complete = [], []
    for spec in specs:
        run_dir = runs_root / spec.name
        if not run_dir.exists():
            pending.append(spec)
            continue
        reason = incomplete_reason(run_dir, spec)
        if reason is None:
            complete.append(spec)
            log({"event": "skip_complete", "run": spec.name})
            continue
        target = _aside(root / INCOMPLETE, spec.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        run_dir.rename(target)
        log({"event": "infrastructure_incident", "run": spec.name, "reason": reason, "moved_to": str(target),
             "action": "restart from scratch (Section 5.5)"})
        pending.append(spec)
    return pending, complete


# ------------------------------------------------------------------------------ launch
class CampaignLog:
    """Append-only JSON lines, safe to write from several worker threads."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.lock = threading.Lock()

    def write(self, record: dict) -> None:
        line = json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record}, sort_keys=True)
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def _peak_rss_bytes(usage: Any) -> int:
    return int(usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024)


def launch(specs: Sequence[RunSpec], output_dir: Any, processes: int, *, require_clean: bool = True) -> dict:
    """Run ``specs`` in order on ``processes`` workers, skipping complete runs."""
    if type(processes) is not int or processes < 1:
        raise ValueError(f"processes must be a positive int, got {processes!r}")
    commit = git_commit()
    if require_clean:
        require_clean_commit(commit)
    root = require_outside_repo(output_dir)
    (root / LOGS).mkdir(parents=True, exist_ok=True)
    log = CampaignLog(root / CAMPAIGN_LOG)
    log.write({"event": "start", "processes": processes, "runs_planned": len(specs), "git_commit": commit,
               "spec_version": SPEC_VERSION, "machine": machine_info()})
    pending, complete = prepare(specs, root, log.write)
    stop = threading.Event()

    def run_one(spec: RunSpec) -> dict:
        if stop.is_set():
            log.write({"event": "not_started", "run": spec.name})
            return {"run": spec.name, "started": False}
        started = time.perf_counter()
        with (root / LOGS / f"{spec.name}.log").open("a", encoding="utf-8") as output:
            process = subprocess.Popen(spec.command(root / RUNS), cwd=REPO_ROOT, stdout=output,
                                       stderr=subprocess.STDOUT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            log.write({"event": "launch", "run": spec.name, "pid": process.pid})
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
        problem = (f"exit code {process.returncode}" if process.returncode != 0
                   else incomplete_reason(root / RUNS / spec.name, spec))
        record = {"run": spec.name, "started": True, "exit_code": process.returncode,
                  "seconds": time.perf_counter() - started, "peak_rss_bytes": _peak_rss_bytes(usage),
                  "problem": problem}
        log.write({"event": "finish", **record})
        if problem is not None:
            stop.set()
        return record

    with ThreadPoolExecutor(max_workers=processes) as pool:
        results = list(pool.map(run_one, pending))
    outcome = {"skipped_complete": [spec.name for spec in complete],
               "finished": [r["run"] for r in results if r["started"] and r["problem"] is None],
               "failed": [r for r in results if r["started"] and r["problem"] is not None],
               "not_started": [r["run"] for r in results if not r["started"]], "results": results}
    log.write({"event": "end", **{key: outcome[key] for key in ("skipped_complete", "finished", "failed",
                                                                 "not_started")}})
    return outcome


# ------------------------------------------------------------------------------ select
def run_score(summary: dict) -> float:
    """RL-31: the ``S_val`` of the run's selected checkpoint, its best finite one."""
    return float(summary["selected_checkpoint"]["validation_score"])


def select(summaries: Sequence[dict]) -> dict:
    """RL-31: per primary model, the lowest mean score over both tuning seeds; ties to the lowest ID."""
    expected = {(model_id, seed, config_id) for model_id in PRIMARY_MODELS for seed in TUNING_SEEDS
                for config_id in GRID_BY_ID}
    found = [(summary["model_id"], summary["training_seed"], summary["config_id"]) for summary in summaries]
    if len(found) != len(set(found)) or set(found) != expected:
        raise ValueError("selection needs exactly one run per primary model, tuning seed and configuration")
    models: dict[str, dict] = {}
    for model_id in PRIMARY_MODELS:
        runs = [summary for summary in summaries if summary["model_id"] == model_id]
        scores: dict[str, dict[int, float]] = {}
        statuses: dict[str, dict[str, str]] = {}
        for summary in runs:
            score = run_score(summary)
            if not math.isfinite(score):
                raise ValueError(f"{model_id} {summary['config_id']} seed {summary['training_seed']}: score {score}")
            scores.setdefault(summary["config_id"], {})[summary["training_seed"]] = score
            statuses.setdefault(summary["config_id"], {})[str(summary["training_seed"])] = summary["status"]
        means: dict[str, float] = {}
        for config, by_seed in scores.items():
            if set(by_seed) != set(TUNING_SEEDS):
                raise ValueError(f"{model_id} {config}: needs one score per tuning seed, got seeds {sorted(by_seed)}")
            means[config] = sum(by_seed[seed] for seed in TUNING_SEEDS) / len(TUNING_SEEDS)
        if set(means) != set(GRID_BY_ID):
            raise ValueError(f"{model_id}: needs every configuration, got {sorted(means)}")
        ranked = sorted(means, key=lambda config: (means[config], CONFIG_ORDER[config]))
        best, runner_up = ranked[0], ranked[1]
        spread = abs(scores[best][TUNING_SEEDS[0]] - scores[best][TUNING_SEEDS[1]])
        margin = means[runner_up] - means[best]
        models[model_id] = {
            "selected": best, "mean_score": means[best], "runner_up": runner_up, "margin": margin,
            "selected_seed_spread": spread, "near_tie": margin < spread,
            "means": {config: means[config] for config in GRID_BY_ID},
            "scores": {config: {str(seed): scores[config][seed] for seed in TUNING_SEEDS} for config in GRID_BY_ID},
            "statuses": {config: statuses[config] for config in GRID_BY_ID},
        }
    for secondary, source in INHERITS.items():
        models[secondary] = {"selected": models[source]["selected"], "inherited_from": source}
    return {"rule": "RL-31", "spec_version": SPEC_VERSION, "tuning_seeds": list(TUNING_SEEDS), "models": models}


def trace_sequences_identical(summaries: Sequence[dict]) -> dict[str, bool]:
    """Per tuning seed: did every run see the same traces in the same order (Section 4.1)?

    A numerically failed run stops early, so its sequence must be a prefix of the longest.
    """
    result = {}
    for seed in TUNING_SEEDS:
        sequences = [[(e["episode"], e["reset_seed"], e["workload_seed"], e["attempt"], e["sha256"])
                      for e in summary["trace_log"]] for summary in summaries if summary["training_seed"] == seed]
        if not sequences:
            raise ValueError(f"no runs for tuning seed {seed}")
        longest = max(sequences, key=len)
        result[str(seed)] = all(sequence == longest[:len(sequence)] for sequence in sequences)
    return result


def select_campaign(output_dir: Any) -> dict:
    """Verify all 80 runs, select, and write ``gate2b_selection.json`` (never overwritten)."""
    root = require_outside_repo(output_dir)
    summaries, problems = [], []
    for spec in plan():
        run_dir = root / RUNS / spec.name
        reason = incomplete_reason(run_dir, spec)
        if reason is not None:
            problems.append(f"{spec.name}: {reason}")
            continue
        summaries.append(json.loads((run_dir / "summary.json").read_text(encoding="utf-8")))
    if problems:
        raise RuntimeError("cannot select before every run is complete:\n" + "\n".join(problems))
    selection = select(summaries)
    selection["trace_sequences_identical"] = trace_sequences_identical(summaries)
    selection["git_commit"] = git_commit()
    selection["runs"] = [{
        "run": f"rl_{s['model_id']}_s{s['training_seed']}_{s['config_id']}", "model_id": s["model_id"],
        "training_seed": s["training_seed"], "config_id": s["config_id"], "status": s["status"],
        "iterations_completed": s["iterations_completed"], "train_git_commit": s["train_git_commit"],
        "score": run_score(s), "selected_iteration": s["selected_checkpoint"]["iteration"],
        "selected_checkpoint_sha256": s["selected_checkpoint"]["checkpoint_sha256"],
        "validation_scores": [record["validation_score"] for record in s["checkpoints"]],
        "final_parameters_sha256": s["final_parameters_sha256"], "torch_runtime_start": s["torch_runtime_start"],
        "torch_runtime_end": s["torch_runtime_end"], "wall_seconds": s["timings"]["wall"],
    } for s in summaries]
    checkpoint.write_json_new(root / SELECTION_FILE, selection)
    return selection


# --------------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="the 80 Gate 2B tuning runs")
    run.add_argument("--output-dir", required=True)
    run.add_argument("--processes", required=True, type=int)
    choose = commands.add_parser("select", help="RL-31 selection over the complete campaign")
    choose.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        outcome = launch(plan(), args.output_dir, args.processes)
        print(json.dumps({key: outcome[key] for key in ("skipped_complete", "finished", "failed", "not_started")},
                         indent=2))
        return 0 if not outcome["failed"] and not outcome["not_started"] else 1
    selection = select_campaign(args.output_dir)
    print(json.dumps({model_id: entry["selected"] for model_id, entry in selection["models"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
