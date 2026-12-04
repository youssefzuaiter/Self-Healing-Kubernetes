"""Gate 3B and 3C launchers and the Gate 3B selection (SPEC_04 Sections 5 and 6.1).

    python -B -m rl3.launcher screening --output-dir DIR --processes 4   # the 30 Gate 3B runs
    python -B -m rl3.launcher select-screening --output-dir DIR          # arms, primary pair, exit rule, N

The Gate 2C guarantees hold: each run is ``python -B -m rl3.train run`` in its own
single-threaded process, from a clean commit, with outputs outside the repository, longest
runs first, so results depend only on the model, arm and training seed. A run is complete
only when its summary matches the plan and every checkpoint matches its SHA-256. An
incomplete run is moved aside, never deleted, and restarts from scratch as a logged
infrastructure incident. A failed or incomplete run stops the campaign.

The F2 static-cost cache of a campaign is filled before any run starts, so runs only read it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from rl import checkpoint
from rl.final import trace_sequences_identical
from rl.settings import PPOSettings
from rl.train import REPO_ROOT, git_commit, machine_info, require_outside_repo
from rl.tune import CampaignLog, require_clean_commit
from rl3 import power, reward, seeds, selection
from rl3.settings import ARMS, ITERATIONS, MODELS, N_CANDIDATES, OTHER_MODEL_SEEDS, SCREENING_SEEDS, SPEC_LABEL
from rl3.settings import FINAL_SEED_START, arm, require_model
from rl3.train import run_name

# Longest first, from the AT-E2E-5 training time per 10 iterations (Model 4 22.8 s, Model
# 3-self-loop 20.7 s); D6 rechecks it. Order changes only the wall-clock time.
LONGEST_FIRST = ("m4_gatv2_gru", "m3_gatv2_w8_selfloop")
STATUSES = ("completed", "collapsed", "numerical_failure")
RUNS, INCOMPLETE, LOGS = "runs", "incomplete", "logs"
CAMPAIGN_LOG = "campaign_log.jsonl"
STATIC_CACHE = "static_costs.json"
SCREENING_FILE = "gate3b_selection.json"

if sorted(LONGEST_FIRST) != sorted(MODELS):
    raise RuntimeError("LONGEST_FIRST must list exactly the Stage 3 models")


@dataclass(frozen=True)
class RunSpec3:
    """One Stage 3 training run."""

    model_id: str
    arm_id: str
    training_seed: int
    iterations: int

    def __post_init__(self) -> None:
        require_model(self.model_id)
        arm(self.arm_id)
        seeds.run_kind(self.training_seed)
        if type(self.iterations) is not int or not 1 <= self.iterations <= ITERATIONS:
            raise ValueError(f"iterations must be an int in [1, {ITERATIONS}], got {self.iterations!r}")

    @property
    def name(self) -> str:
        return run_name(self.model_id, self.arm_id, self.training_seed)

    @property
    def reward_scaling(self) -> bool:
        return arm(self.arm_id).reward_scaling

    def command(self, runs_root: Path, static_cache: Optional[Path] = None) -> list[str]:
        command = [sys.executable, "-B", "-m", "rl3.train", "run", "--model", self.model_id, "--arm", self.arm_id,
                   "--seed", str(self.training_seed), "--iterations", str(self.iterations),
                   "--output-dir", str(runs_root)]
        return command + ["--static-cache", str(static_cache)] if self.reward_scaling and static_cache else command


# ---------------------------------------------------------------------------------- plans
def distinct(name: str, values: Sequence[Any], allowed: Sequence[Any]) -> tuple:
    values = tuple(values)
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must be distinct and non-empty: {values}")
    outside = [value for value in values if value not in allowed or isinstance(value, bool)]
    if outside:
        raise ValueError(f"{name} outside SPEC_04: {outside}")
    return values


def screening_plan(iterations: int = ITERATIONS, models: Sequence[str] = LONGEST_FIRST,
                   arms: Sequence[str] = tuple(a.arm_id for a in ARMS),
                   seeds: Sequence[int] = SCREENING_SEEDS) -> list[RunSpec3]:
    """Section 5.1: 2 models x 5 arms x seeds 13_000-13_002, longest first. Subsets exist for tests."""
    models = distinct("models", models, LONGEST_FIRST)
    arms = distinct("arms", arms, tuple(a.arm_id for a in ARMS))
    chosen_seeds = distinct("screening seeds", seeds, SCREENING_SEEDS)
    if type(iterations) is not int or not 1 <= iterations <= ITERATIONS:
        raise ValueError(f"iterations must be an int in [1, {ITERATIONS}]")
    order = {a.arm_id: i for i, a in enumerate(ARMS)}
    return [RunSpec3(model, arm_id, seed, iterations) for model in LONGEST_FIRST if model in models
            for arm_id in sorted(arms, key=order.__getitem__) for seed in chosen_seeds]


def final_plan(primary_model: str, primary_arm: str, other_arm: str, n: int,
               iterations: int = ITERATIONS) -> list[RunSpec3]:
    """Section 6.1: the primary pair for seeds 14_000..14_000+N-1, the other model for 14_000..14_009."""
    require_model(primary_model)
    arm(primary_arm), arm(other_arm)
    if n not in N_CANDIDATES:
        raise ValueError(f"N must be one of {N_CANDIDATES}, got {n!r}")
    other_model = next(model for model in LONGEST_FIRST if model != primary_model)
    runs = {primary_model: (primary_arm, n), other_model: (other_arm, OTHER_MODEL_SEEDS)}
    return [RunSpec3(model, runs[model][0], FINAL_SEED_START + i, iterations)
            for model in LONGEST_FIRST for i in range(runs[model][1])]


# ------------------------------------------------------------------------------ verify
def incomplete_reason(run_dir: Path, spec: RunSpec3) -> Optional[str]:
    """``None`` if the run finished and its files are intact, otherwise why it is incomplete."""
    run_dir = Path(run_dir).resolve()
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return "no summary.json: the run did not finish"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return f"summary.json is unreadable: {error}"
    expected = {"model_id": spec.model_id, "arm": spec.arm_id, "training_seed": spec.training_seed,
                "scheme": "STAGE3", "spec_version": SPEC_LABEL, "config_id": MODELS[spec.model_id],
                "iterations_requested": spec.iterations}
    for key, value in expected.items():
        if summary.get(key) != value:
            return f"summary.json has {key} {summary.get(key)!r}, expected {value!r}"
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


def aside_path(folder: Path, name: str) -> Path:
    attempt = 1
    while (folder / f"{name}.attempt{attempt}").exists():
        attempt += 1
    return folder / f"{name}.attempt{attempt}"


def prepare(specs: Sequence[RunSpec3], output_dir: Any, log: Callable[[dict], None]) -> tuple[list, list]:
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
        target = aside_path(root / INCOMPLETE, spec.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        run_dir.rename(target)
        log({"event": "infrastructure_incident", "run": spec.name, "reason": reason, "moved_to": str(target),
             "action": "restart from scratch (S03-5.5)"})
        pending.append(spec)
    return pending, complete


# ------------------------------------------------------------------------------ launch
def precompute_static(specs: Sequence[RunSpec3], root: Path, log: Callable[[dict], None]) -> Optional[Path]:
    """Fill the campaign's F2 cache for every training seed an F2 run uses, before any run starts."""
    scaled = [spec for spec in specs if spec.reward_scaling]
    if not scaled:
        return None
    started = time.perf_counter()
    episodes = max(spec.iterations for spec in scaled) * PPOSettings().n_envs
    result = reward.precompute("STAGE3", sorted({spec.training_seed for spec in scaled}), episodes,
                               root / STATIC_CACHE)
    log({"event": "static_cache", **result, "episodes_per_seed": episodes,
         "seconds": time.perf_counter() - started})
    return root / STATIC_CACHE


def peak_rss(usage: Any) -> int:
    return int(usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024)


def launch(specs: Sequence[RunSpec3], output_dir: Any, processes: int, *, require_clean: bool = True) -> dict:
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
               "spec_version": SPEC_LABEL, "machine": machine_info()})
    pending, complete = prepare(specs, root, log.write)
    static_cache = precompute_static(pending, root, log.write)
    stop = threading.Event()

    def run_one(spec: RunSpec3) -> dict:
        if stop.is_set():
            log.write({"event": "not_started", "run": spec.name})
            return {"run": spec.name, "started": False}
        started = time.perf_counter()
        with (root / LOGS / f"{spec.name}.log").open("a", encoding="utf-8") as output:
            process = subprocess.Popen(spec.command(root / RUNS, static_cache), cwd=REPO_ROOT, stdout=output,
                                       stderr=subprocess.STDOUT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            log.write({"event": "launch", "run": spec.name, "pid": process.pid})
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
        problem = (f"exit code {process.returncode}" if process.returncode != 0
                   else incomplete_reason(root / RUNS / spec.name, spec))
        record = {"run": spec.name, "started": True, "exit_code": process.returncode,
                  "seconds": time.perf_counter() - started, "peak_rss_bytes": peak_rss(usage), "problem": problem}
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
def checkpoint_entry(record: Optional[Mapping]) -> Optional[dict]:
    if record is None:
        return None
    return {key: record[key] for key in ("iteration", "checkpoint_sha256", "parameters_sha256", "validation_score",
                                         "weights") if key in record}


def verified_summaries(root: Path, specs: Sequence[RunSpec3]) -> list[tuple[RunSpec3, dict]]:
    problems, found = [], []
    for spec in specs:
        reason = incomplete_reason(root / RUNS / spec.name, spec)
        if reason is not None:
            problems.append(f"{spec.name}: {reason}")
        else:
            found.append((spec, json.loads((root / RUNS / spec.name / "summary.json").read_text(encoding="utf-8"))))
    if problems:
        raise RuntimeError("cannot select before every run is complete:\n" + "\n".join(problems))
    return found


def run_record(spec: RunSpec3, summary: dict) -> dict:
    """Section 5.2: the run's score is its selected checkpoint's ``S_val``, recomputed here."""
    selected = selection.select_checkpoint(summary["checkpoints"])
    if selected != summary["selected_checkpoint"]:
        raise RuntimeError(f"{spec.name}: the recorded selection does not follow Section 5.2")
    return {"run": spec.name, "model_id": spec.model_id, "arm": spec.arm_id, "training_seed": spec.training_seed,
            "status": summary["status"], "iterations_completed": summary["iterations_completed"],
            "train_git_commit": summary.get("train_git_commit"),
            "validation_scores": [record["validation_score"] for record in summary["checkpoints"]],
            "selected": checkpoint_entry(selected), "last_finite": checkpoint_entry(summary.get("last_finite_checkpoint")),
            "score": selected["validation_score"]}


def string_keys(value: Any) -> Any:
    """JSON object keys must be strings: the power tables are keyed by N."""
    if isinstance(value, Mapping):
        return {str(key): string_keys(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [string_keys(item) for item in value]
    return value


def validation_baseline_scores() -> dict[str, float]:
    """D4: ``S_val`` of both adaptive baselines on the 21 validation traces."""
    from rl import evaluate
    from sim.baselines import SimHPABaseline, TunedReactiveThresholdController

    entries = evaluate.validation_entries()
    return {"sim_hpa": evaluate.validate(SimHPABaseline(), entries)["score"],
            "tuned_reactive_threshold": evaluate.validate(TunedReactiveThresholdController(), entries)["score"]}


def select_screening(output_dir: Any, specs: Optional[Sequence[RunSpec3]] = None,
                     seeds: Sequence[int] = SCREENING_SEEDS,
                     baseline_scores: Optional[Mapping[str, float]] = None) -> dict:
    """Section 5.3 to 5.5 on a complete screening campaign; writes ``gate3b_selection.json`` once."""
    root = require_outside_repo(output_dir)
    specs = screening_plan() if specs is None else list(specs)
    found = verified_summaries(root, specs)
    records = [run_record(spec, summary) for spec, summary in found]
    by_key = {(r["model_id"], r["arm"], r["training_seed"]): r["score"] for r in records}
    scores = {(model, a.arm_id): [by_key[(model, a.arm_id, seed)] for seed in seeds] for model in MODELS for a in ARMS}
    chosen = selection.select_arms(scores)
    pair = selection.select_primary(chosen)
    baselines = dict(baseline_scores) if baseline_scores is not None else validation_baseline_scores()
    exit_rule = selection.exit_rule(pair["mean"], baselines)
    plan = string_keys(power.plan(pair["scores"]))
    result = {"spec_version": SPEC_LABEL, "git_commit": git_commit(), "seeds": list(seeds), "runs": records,
              "trace_sequences_identical": trace_sequences_identical([summary for _, summary in found]),
              "per_model": chosen, "primary_pair": pair, "exit_rule": exit_rule, "power": plan,
              "proceed_to_gate_3c": bool(exit_rule["continue"] and plan["n"] is not None)}
    checkpoint.write_json_new(root / SCREENING_FILE, result)
    return result


# --------------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("screening", help="the 30 Gate 3B runs")
    run.add_argument("--output-dir", required=True)
    run.add_argument("--processes", required=True, type=int)
    choose = commands.add_parser("select-screening", help="arms, primary pair, exit rule and N")
    choose.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "screening":
        outcome = launch(screening_plan(), args.output_dir, args.processes)
        print(json.dumps({key: outcome[key] for key in ("skipped_complete", "finished", "failed", "not_started")},
                         indent=2))
        return 0 if not outcome["failed"] and not outcome["not_started"] else 1
    result = select_screening(args.output_dir)
    print(json.dumps({key: result[key] for key in ("primary_pair", "exit_rule", "proceed_to_gate_3c")}, indent=2))
    print(json.dumps({"n": result["power"]["n"], "sigma_plan": result["power"]["sigma_plan"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
