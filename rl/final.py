"""Gate 2C final runs (SPEC_03 Sections 1.9, 4.2, 4.3, 5.5, RL-32 to RL-34).

    python -B -m rl.final run --output-dir DIR --processes 4          # the 105 Gate 2C runs
    python -B -m rl.final select --output-dir DIR                     # verify every run; final checkpoints
    python -B -m rl.final const-quota --output-dir DIR --processes 4  # RL-33 on the validation suite
    python -B -m rl.final manifest --output-dir DIR --out FILE        # the test-open manifest

Runs use the Gate 2B launcher unchanged (``rl.tune.launch``): one single-threaded
``rl.train run`` process per run, a clean commit, outputs outside the repository, resume
that moves an incomplete run aside and restarts it from scratch as a logged infrastructure
incident, and a stop on any problem. Final runs start first, then ``TRUNC-BOOT``, then
``GAMMA-1``, longest first within each.

Nothing here runs a policy on a held-out trace: that is ``rl.heldout``, after the test-open
commit.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional, Sequence

from rl import checkpoint, tune
from rl.settings import ALL_MODELS, FINAL, GRID_BY_ID, PRIMARY_MODELS, SPEC_VERSION, VARIANTS
from rl.train import REPO_ROOT, git_commit, require_outside_repo
from rl.tune import RUNS, RunSpec

FINAL_SEEDS = tuple(range(10_000, 10_010))  # RL-34: N = 10 (Section 4.4)
GAMMA_1_SEEDS = FINAL_SEEDS[:5]  # RL-34: GAMMA-1 at N = 5
# RL-32: the Gate 2B selections; Model 3-complete inherits Model 3's.
SELECTED_CONFIGS = {"m1_mlp_w1": "H7", "m2_mlp_w8": "H6", "m3_gatv2_w8": "H8", "m3_gatv2_w8_selfloop": "H4",
                    "m4_gatv2_gru": "H1", "m3_gatv2_w8_complete": "H8"}
# Longest first (AT-E2E-5); Model 3-complete is timed as Model 3.
FINAL_MODELS = ("m4_gatv2_gru", "m3_gatv2_w8", "m3_gatv2_w8_complete", "m3_gatv2_w8_selfloop", "m1_mlp_w1",
                "m2_mlp_w8")
TRUNC_BOOT_MODELS = ("m4_gatv2_gru", "m3_gatv2_w8")  # Section 3.3: Models 3 and 4
GAMMA_1_MODELS = tune.LONGEST_FIRST  # RL-34: all five primary models
GROUPS = (("primary", FINAL_MODELS, FINAL_SEEDS), ("trunc_boot", TRUNC_BOOT_MODELS, FINAL_SEEDS),
          ("gamma_1", GAMMA_1_MODELS, GAMMA_1_SEEDS))
SELECTION_FILE = "gate2c_selection.json"
CONST_QUOTA_DIR = "const_quota"
CONST_QUOTA_FILE = "gate2c_const_quota_validation.json"
MANIFEST_RELATIVE = "rl/test_open_manifest.json"
# Code the held-out evaluation and the analysis run; the test-open manifest pins their SHA-256.
ANALYSIS_CODE = ("rl/analysis.py", "rl/heldout.py", "rl/const_quota.py", "rl/stats.py", "rl/evaluate.py",
                 "rl/controllers.py", "rl/checkpoint.py", "rl/models.py", "rl/graph.py", "rl/policy.py",
                 "rl/settings.py", "rl/seeds.py", "rl/workloads.py", "rl/final.py")

if sorted(SELECTED_CONFIGS) != sorted(ALL_MODELS) or set(SELECTED_CONFIGS.values()) - set(GRID_BY_ID):
    raise RuntimeError("SELECTED_CONFIGS must give a grid configuration for every model")
if sorted(FINAL_MODELS) != sorted(ALL_MODELS) or sorted(GAMMA_1_MODELS) != sorted(PRIMARY_MODELS):
    raise RuntimeError("the Gate 2C model lists do not match SPEC_03")


# ---------------------------------------------------------------------------------- plan
def plan(iterations: int = FINAL.iterations, variants: Sequence[str] = tuple(VARIANTS),
         models: Optional[Sequence[str]] = None, training_seeds: Optional[Sequence[int]] = None) -> list[RunSpec]:
    """The Gate 2C runs in launch order. Defaults: all 105 runs of 360 iterations.

    Subsets and fewer iterations exist for tests; nothing outside RL-34 is accepted.
    """
    if type(iterations) is not int or not 1 <= iterations <= FINAL.iterations:
        raise ValueError(f"iterations must be an int in [1, {FINAL.iterations}], got {iterations!r}")
    variants = tune._distinct("variants", variants, tuple(VARIANTS))
    if models is not None:
        models = tune._distinct("models", models, ALL_MODELS)
    if training_seeds is not None:
        training_seeds = tune._distinct("training seeds", training_seeds, FINAL_SEEDS)
    specs = [RunSpec(model_id, seed, SELECTED_CONFIGS[model_id], iterations, variant)
             for variant, group_models, group_seeds in GROUPS if variant in variants
             for model_id in group_models if models is None or model_id in models
             for seed in group_seeds if training_seeds is None or seed in training_seeds]
    if not specs:
        raise ValueError("the requested subset contains no Gate 2C run")
    return specs


def launch(output_dir: Any, processes: int, specs: Optional[Sequence[RunSpec]] = None, *,
           require_clean: bool = True) -> dict:
    return tune.launch(plan() if specs is None else specs, output_dir, processes, require_clean=require_clean)


# ------------------------------------------------------------------------------ select
def checkpoint_entry(record: Optional[dict]) -> Optional[dict]:
    if record is None:
        return None
    return {key: record[key] for key in ("iteration", "checkpoint_sha256", "parameters_sha256", "validation_score",
                                         "weights")}


def trace_sequences_identical(summaries: Sequence[dict]) -> dict[str, bool]:
    """Per training seed: did every run, of every model and variant, see the same traces in order?"""
    result = {}
    for seed in sorted({summary["training_seed"] for summary in summaries}):
        sequences = [[(e["episode"], e["reset_seed"], e["workload_seed"], e["attempt"], e["sha256"])
                      for e in summary["trace_log"]] for summary in summaries if summary["training_seed"] == seed]
        longest = max(sequences, key=len)
        result[str(seed)] = all(sequence == longest[:len(sequence)] for sequence in sequences)
    return result


def run_record(spec: RunSpec, summary: dict) -> dict:
    """Section 4.2: the selected checkpoint is the lowest ``S_val``, ties to the earliest (computed by
    ``rl.train``); the last finite checkpoint is the secondary result."""
    return {
        "run": spec.name, "model_id": spec.model_id, "variant": spec.variant, "training_seed": spec.training_seed,
        "config_id": spec.config_id, "status": summary["status"], "horizon_mode": summary["horizon_mode"],
        "gamma": summary["gamma"], "iterations_completed": summary["iterations_completed"],
        "train_git_commit": summary["train_git_commit"],
        "validation_scores": [record["validation_score"] for record in summary["checkpoints"]],
        "selected": checkpoint_entry(summary["selected_checkpoint"]),
        "last_finite": checkpoint_entry(summary["last_finite_checkpoint"]),
        "final_parameters_sha256": summary["final_parameters_sha256"],
        "torch_runtime_start": summary["torch_runtime_start"], "torch_runtime_end": summary["torch_runtime_end"],
        "wall_seconds": summary["timings"]["wall"],
    }


def select_campaign(output_dir: Any, specs: Optional[Sequence[RunSpec]] = None) -> dict:
    """Verify every run and write ``gate2c_selection.json`` (never overwritten)."""
    root = require_outside_repo(output_dir)
    specs = plan() if specs is None else list(specs)
    summaries, records, problems = [], [], []
    for spec in specs:
        run_dir = root / RUNS / spec.name
        reason = tune.incomplete_reason(run_dir, spec)
        if reason is not None:
            problems.append(f"{spec.name}: {reason}")
            continue
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        summaries.append(summary)
        records.append(run_record(spec, summary))
    if problems:
        raise RuntimeError("cannot select before every run is complete:\n" + "\n".join(problems))
    selection = {"rule": "Section 4.2 and RL-26: lowest S_val, ties to the earliest; last finite is secondary",
                 "spec_version": SPEC_VERSION, "selected_configs": dict(SELECTED_CONFIGS),
                 "git_commit": git_commit(), "trace_sequences_identical": trace_sequences_identical(summaries),
                 "runs": records}
    checkpoint.write_json_new(root / SELECTION_FILE, selection)
    return selection


# ------------------------------------------------------------------------ CONST-QUOTA
def const_quota_targets(selection: dict) -> list[tuple[str, str, Path]]:
    """(run, role, weights) for every selected and last finite checkpoint; one entry per file."""
    targets, seen = [], set()
    for run in selection["runs"]:
        for role in ("selected", "last_finite"):
            entry = run[role]
            if entry is None or entry["checkpoint_sha256"] in seen:
                continue
            seen.add(entry["checkpoint_sha256"])
            targets.append((run["run"], role, Path(entry["weights"])))
    return targets


def const_quota_campaign(output_dir: Any, processes: int) -> dict:
    """RL-33 on the validation suite for every final checkpoint, one process per checkpoint, resumable."""
    root = require_outside_repo(output_dir)
    selection = json.loads((root / SELECTION_FILE).read_text(encoding="utf-8"))
    folder = root / CONST_QUOTA_DIR
    folder.mkdir(exist_ok=True)

    def one(target: tuple[str, str, Path]) -> Path:
        run, _, weights = target
        out = folder / f"{weights.stem}__{run}.json"
        if not out.exists():
            subprocess.run([sys.executable, "-B", "-m", "rl.const_quota", "validation", "--checkpoint", str(weights),
                            "--out", str(out)], cwd=REPO_ROOT, check=True,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        return out

    targets = const_quota_targets(selection)
    reference_out = folder / "reference.json"
    if not reference_out.exists():
        subprocess.run([sys.executable, "-B", "-m", "rl.const_quota", "reference", "--out", str(reference_out)],
                       cwd=REPO_ROOT, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    with ThreadPoolExecutor(max_workers=processes) as pool:
        outputs = list(pool.map(one, targets))
    by_sha = {}
    for path in outputs:
        result = json.loads(path.read_text(encoding="utf-8"))
        by_sha[result["checkpoint_sha256"]] = {key: result[key] for key in (
            "validation_score", "episodes", "valid_episodes", "matching_episodes", "matches_on_every_episode",
            "invalid_episodes")}
    summary = summarize_const_quota(selection, by_sha)
    summary["reference"] = {key: json.loads(reference_out.read_text(encoding="utf-8"))[key]
                            for key in ("validation_score", "episodes", "valid_episodes", "matching_episodes")}
    summary["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    checkpoint.write_json_new(root / CONST_QUOTA_FILE, summary)
    return summary


def summarize_const_quota(selection: dict, by_sha: dict[str, dict]) -> dict:
    """Per run and role, and per model, variant and role: how many seeds match on every episode."""
    runs, counts = [], {}
    for run in selection["runs"]:
        row = {"run": run["run"], "model_id": run["model_id"], "variant": run["variant"],
               "training_seed": run["training_seed"]}
        for role in ("selected", "last_finite"):
            entry = run[role]
            row[role] = None if entry is None else {"checkpoint_sha256": entry["checkpoint_sha256"],
                                                    **by_sha[entry["checkpoint_sha256"]]}
            if row[role] is not None:
                key = f"{run['model_id']}|{run['variant']}|{role}"
                total, matching = counts.get(key, (0, 0))
                counts[key] = (total + 1, matching + int(row[role]["matches_on_every_episode"]))
        runs.append(row)
    per_model = [{"model_id": key.split("|")[0], "variant": key.split("|")[1], "role": key.split("|")[2],
                  "seeds": total, "seeds_matching_on_every_episode": matching}
                 for key, (total, matching) in sorted(counts.items())]
    return {"check": "CONST-QUOTA (RL-33), validation suite", "spec_version": SPEC_VERSION,
            "runs": runs, "per_model": per_model}


# ---------------------------------------------------------------------- test-open manifest
def test_open_manifest(output_dir: Any) -> dict:
    """Section 4.3: every final checkpoint's SHA-256, the selected configurations and the analysis code."""
    from rl import workloads

    root = require_outside_repo(output_dir)
    selection = json.loads((root / SELECTION_FILE).read_text(encoding="utf-8"))
    runs = []
    for run in selection["runs"]:
        entry = {key: run[key] for key in ("run", "model_id", "variant", "training_seed", "config_id", "status")}
        for role in ("selected", "last_finite"):
            item = run[role]
            entry[role] = None if item is None else {"iteration": item["iteration"],
                                                      "checkpoint_sha256": item["checkpoint_sha256"]}
        runs.append(entry)
    code = {path: checkpoint.file_sha256(REPO_ROOT / path) for path in ANALYSIS_CODE}
    return {"manifest": "Gate 2C test-open manifest (SPEC_03 Section 4.3)", "spec_version": SPEC_VERSION,
            "n": len(FINAL_SEEDS), "final_seeds": list(FINAL_SEEDS), "selected_configs": dict(SELECTED_CONFIGS),
            "runs_commit": sorted({run["train_git_commit"] for run in selection["runs"]}),
            "selection_sha256": checkpoint.file_sha256(root / SELECTION_FILE), "runs": runs,
            "analysis_code_sha256": code,
            "heldout_suite": [{"id": trace_id, "sha256": trace.sha256} for trace_id, trace in workloads.heldout_suite()]}


# --------------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="the 105 Gate 2C runs")
    run.add_argument("--output-dir", required=True)
    run.add_argument("--processes", required=True, type=int)
    choose = commands.add_parser("select", help="verify every run and record its final checkpoints")
    choose.add_argument("--output-dir", required=True)
    cq = commands.add_parser("const-quota", help="RL-33 on the validation suite")
    cq.add_argument("--output-dir", required=True)
    cq.add_argument("--processes", required=True, type=int)
    man = commands.add_parser("manifest", help="write the test-open manifest")
    man.add_argument("--output-dir", required=True)
    man.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        outcome = launch(args.output_dir, args.processes)
        print(json.dumps({key: outcome[key] for key in ("skipped_complete", "finished", "failed", "not_started")},
                         indent=2))
        return 0 if not outcome["failed"] and not outcome["not_started"] else 1
    if args.command == "select":
        selection = select_campaign(args.output_dir)
        print(json.dumps({"runs": len(selection["runs"]), "trace_sequences_identical":
                          selection["trace_sequences_identical"]}, indent=2))
        return 0
    if args.command == "const-quota":
        summary = const_quota_campaign(args.output_dir, args.processes)
        print(json.dumps(summary["per_model"], indent=1))
        return 0
    manifest = test_open_manifest(args.output_dir)
    checkpoint.write_json_new(Path(args.out).resolve(), manifest)
    print(json.dumps({"runs": len(manifest["runs"]), "out": str(Path(args.out).resolve())}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
