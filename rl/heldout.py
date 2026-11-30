"""Held-out evaluation (SPEC_03 Section 4.3), Gate 2C, after the test-open commit only.

    python -B -m rl.heldout run --campaign-dir DIR --output-dir DIR [--rerun-authorization TEXT]

``run`` refuses unless ``rl/test_open_manifest.json`` is committed at HEAD, the working tree
is clean, the analysis code and the held-out suite match the manifest, and every checkpoint
file matches its listed SHA-256. The suite runs once: an existing output directory is
refused, and a rerun needs ``--rerun-authorization`` with the written authorization, which
is recorded with the results.

Every listed checkpoint (each run's selected and last finite checkpoint), the three frozen
baselines and the `CONST-QUOTA` reference run through frozen ``run_episode`` on the 25
held-out traces, environment-reset seed 0. Each episode's manifest is written to disk.
`CONST-QUOTA` (RL-33) is checked for every learned checkpoint and the reference.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from rl import checkpoint, workloads
from rl.const_quota import ConstQuotaReference, ReferenceTrajectories, check_entries
from rl.settings import SPEC_VERSION
from sim.baselines import BaseController, SimHPABaseline, StaticBaseline, TunedReactiveThresholdController
from sim.runner import run_episode

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_RELATIVE = "rl/test_open_manifest.json"
HELDOUT_RESET_SEED = 0  # Section 4.4
ROLE_SUFFIX = {"selected": "sel", "last_finite": "last"}
RESULTS_FILE = "heldout_results.json"
LEDGER_FILE = "heldout_ledger.jsonl"


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, timeout=60)


def require_test_open(manifest_relative: str = MANIFEST_RELATIVE) -> dict:
    """Section 4.3: the test-open commit must exist before any policy sees a held-out trace."""
    path = REPO_ROOT / manifest_relative
    if not path.is_file():
        raise RuntimeError(f"no test-open manifest at {manifest_relative}: the held-out suite stays closed")
    committed = git("show", f"HEAD:{manifest_relative}")
    if committed.returncode != 0 or committed.stdout != path.read_bytes():
        raise RuntimeError("the test-open manifest is not committed at HEAD exactly as it is on disk")
    status = git("status", "--porcelain")
    if status.returncode != 0 or status.stdout.strip():
        raise RuntimeError("the working tree must be clean for the held-out evaluation")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for relative, sha in manifest["analysis_code_sha256"].items():
        if checkpoint.file_sha256(REPO_ROOT / relative) != sha:
            raise RuntimeError(f"{relative} differs from the test-open manifest")
    current = [{"id": trace_id, "sha256": trace.sha256} for trace_id, trace in workloads.heldout_suite()]
    if current != manifest["heldout_suite"]:
        raise RuntimeError("the held-out suite differs from the test-open manifest")
    return manifest


def controller_name(run: str, role: str) -> str:
    return f"{run}_{ROLE_SUFFIX[role]}"


def learned_controllers(manifest: dict, runs_root: Any) -> list[tuple[BaseController, dict]]:
    """Every listed checkpoint, loaded only after its file matches the manifest's SHA-256."""
    from rl.controllers import RLController

    controllers = []
    for run in manifest["runs"]:
        for role in ("selected", "last_finite"):
            item = run[role]
            if item is None:
                continue
            stem = checkpoint.checkpoint_stem(run["model_id"], run["training_seed"], run["config_id"],
                                              item["iteration"])
            weights = Path(runs_root) / run["run"] / f"{stem}{checkpoint.WEIGHTS_SUFFIX}"
            if checkpoint.file_sha256(weights) != item["checkpoint_sha256"]:
                raise RuntimeError(f"{weights} does not match the test-open manifest")
            meta = {"run": run["run"], "model_id": run["model_id"], "variant": run["variant"],
                    "training_seed": run["training_seed"], "role": role, "iteration": item["iteration"],
                    "checkpoint_sha256": item["checkpoint_sha256"]}
            controllers.append((RLController.from_checkpoint(weights, name=controller_name(run["run"], role)), meta))
    return controllers


def evaluate_suite(suite: Sequence[tuple[str, Any]], learned: Sequence[tuple[BaseController, dict]],
                   output_dir: Any) -> dict:
    """Run every controller on every trace through frozen ``run_episode`` and write each manifest.

    ``suite`` is ``[(trace_id, trace)]``. Tests pass non-test traces; the CLI passes the
    held-out suite after ``require_test_open``.
    """
    out = Path(output_dir)
    manifests_dir = out / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=False)  # the suite runs once
    baselines = [(StaticBaseline(), {"baseline": "static"}), (SimHPABaseline(), {"baseline": "sim_hpa"}),
                 (TunedReactiveThresholdController(), {"baseline": "tuned_reactive_threshold"})]
    reference = (ConstQuotaReference(), {"reference": "CONST-QUOTA"})
    trajectories = ReferenceTrajectories()
    entries = [(trace, HELDOUT_RESET_SEED) for _, trace in suite]
    rows, const_quota = [], []
    for controller, meta in [*learned, *baselines, reference]:
        totals = []
        for trace_id, trace in suite:
            manifest = run_episode(controller, trace, seed=HELDOUT_RESET_SEED)
            name = f"{controller.name}__{trace_id}__{trace.sha256[:12]}.json"
            checkpoint.write_json_new(manifests_dir / name, manifest)
            metrics = manifest["metrics"]
            totals.append(metrics["total_reward"])
            rows.append({"controller": controller.name, **meta, "trace_id": trace_id, "trace_sha256": trace.sha256,
                         "total_reward": metrics["total_reward"], "cost": -metrics["total_reward"],
                         "valid": metrics["shield_fallback_count"] == 0, "manifest": name, "metrics": metrics})
        if "baseline" not in meta:
            result = check_entries(controller, entries, totals, trajectories)
            const_quota.append({**meta, "controller": controller.name,
                                **{key: result[key] for key in ("episodes", "valid_episodes", "matching_episodes",
                                                                "matches_on_every_episode", "invalid_episodes")},
                                "rows": [{key: row[key] for key in ("name", "sha256", "valid", "matches_reference",
                                                                    "first_mismatch_step")}
                                         for row in result["rows"]]})
    return {"rows": rows, "const_quota": const_quota,
            "invalid_episodes": [(row["controller"], row["trace_id"]) for row in rows if not row["valid"]]}


def run(campaign_dir: Any, output_dir: Any, rerun_authorization: Optional[str] = None) -> dict:
    from rl.train import git_commit, require_outside_repo

    manifest = require_test_open()
    out = require_outside_repo(output_dir)
    if out.exists():
        raise RuntimeError(f"{out} exists: the held-out suite runs once")
    campaign = require_outside_repo(campaign_dir)
    ledger = campaign / LEDGER_FILE  # every held-out evaluation of this campaign, in order
    if ledger.exists() and ledger.read_text(encoding="utf-8").strip() and not rerun_authorization:
        raise RuntimeError(f"{ledger} records an earlier held-out evaluation; a rerun needs written authorization")
    learned = learned_controllers(manifest, campaign / "runs")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"started": started, "output_dir": str(out),
                                 "rerun_authorization": rerun_authorization}) + "\n")
    results = evaluate_suite(workloads.heldout_suite(), learned, out)
    record = {"spec_version": SPEC_VERSION, "git_commit": git_commit(), "started": started,
              "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "reset_seed": HELDOUT_RESET_SEED,
              "rerun_authorization": rerun_authorization,
              "test_open_manifest_sha256": checkpoint.file_sha256(REPO_ROOT / MANIFEST_RELATIVE), **results}
    checkpoint.write_json_new(out / RESULTS_FILE, record)
    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run", help="the held-out evaluation, after the test-open commit")
    go.add_argument("--campaign-dir", required=True)
    go.add_argument("--output-dir", required=True)
    go.add_argument("--rerun-authorization")
    args = parser.parse_args(argv)
    record = run(args.campaign_dir, args.output_dir, args.rerun_authorization)
    print(json.dumps({"episodes": len(record["rows"]), "invalid": record["invalid_episodes"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
