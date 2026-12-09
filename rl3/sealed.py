"""The Stage 3 sealed evaluation (SPEC_04 Section 6.2, S3-09, S3-19, S3-20), after the test-open commit only.

    python -B -m rl3.sealed run --campaign-dir DIR --output-dir DIR [--rerun-authorization TEXT]
        [--stage2-campaign-dir DIR --stage2-authorization TEXT]

``run`` refuses unless ``rl3/test_open_manifest.json`` is committed at HEAD, the tree is clean,
the analysis code and the sealed suite match the manifest, and every listed checkpoint file
matches its SHA-256. The suite runs once: a second evaluation needs a written rerun
authorization, and the ledger records every evaluation. ``evaluate`` refuses every sealed and
Stage 2 held-out trace unless it is handed the proof that the test-open checks passed.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from rl import checkpoint
from rl import workloads as workloads2
from rl.const_quota import ConstQuotaReference, ReferenceTrajectories, check_entries
from rl.train import git_commit, require_outside_repo
from rl3 import analysis, workloads
from rl3.final import MANIFEST_RELATIVE
from rl3.launcher import RUNS, string_keys
from rl3.settings import SPEC_LABEL
from sim.baselines import BaseController, SimHPABaseline, StaticBaseline, TunedReactiveThresholdController
from sim.runner import run_benchmark_suite

REPO_ROOT = Path(__file__).resolve().parents[1]
SEALED_RESET_SEED = 0
LEDGER_FILE = "sealed_ledger.jsonl"
RESULTS_FILE = "sealed_results.json"
ROLE_SUFFIX = {"selected": "sel", "last_finite": "last"}
ANALYSIS_ROLE = {("primary", "selected"): "primary", ("primary", "last_finite"): "primary_last",
                 ("other", "selected"): "other", ("other", "last_finite"): "other_last"}
STAGE2_MANIFEST = "rl/test_open_manifest.json"


class SealedAccessError(RuntimeError):
    """A sealed or Stage 2 held-out trace was about to be used without the test-open commit."""


@dataclasses.dataclass(frozen=True)
class OpenedSuite:
    """Proof that ``require_test_open`` passed; ``evaluate`` accepts closed traces only with it."""

    manifest: dict
    manifest_sha256: str


def git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=60)


def require_test_open(root: Path = REPO_ROOT, manifest_relative: str = MANIFEST_RELATIVE) -> OpenedSuite:
    """Section 6.2: the manifest is committed at HEAD, the tree is clean, code and suite match it."""
    path = Path(root) / manifest_relative
    if not path.is_file():
        raise SealedAccessError(f"no test-open manifest at {manifest_relative}: the sealed suite stays closed")
    committed = git(root, "show", f"HEAD:{manifest_relative}")
    if committed.returncode != 0 or committed.stdout != path.read_bytes():
        raise SealedAccessError("the test-open manifest is not committed at HEAD exactly as it is on disk")
    status = git(root, "status", "--porcelain")
    if status.returncode != 0 or status.stdout.strip():
        raise SealedAccessError("the working tree must be clean for the sealed evaluation")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for relative, sha in manifest["analysis_code_sha256"].items():
        if checkpoint.file_sha256(Path(root) / relative) != sha:
            raise SealedAccessError(f"{relative} differs from the test-open manifest")
    current = [{"id": trace_id, "sha256": trace.sha256, "regime": record.regime}
               for trace_id, trace, record in workloads.sealed_suite()]
    if current != manifest["sealed_suite"]:
        raise SealedAccessError("the sealed suite differs from the test-open manifest")
    return OpenedSuite(manifest, checkpoint.file_sha256(path))


def learned_controllers(manifest: Mapping, runs_root: Any,
                        roles: Sequence[str] = ("selected", "last_finite")) -> list[tuple[BaseController, dict]]:
    """Every listed checkpoint, loaded only after its file matches the manifest's SHA-256."""
    from rl3.controllers import RL3Controller
    from rl3.train import checkpoint_stem

    controllers = []
    for run in manifest["runs"]:
        for role in roles:
            item = run[role]
            if item is None:
                continue
            stem = checkpoint_stem(run["model_id"], run["arm"], run["training_seed"], item["iteration"])
            weights = Path(runs_root) / run["run"] / f"{stem}{checkpoint.WEIGHTS_SUFFIX}"
            if not weights.is_file() or checkpoint.file_sha256(weights) != item["checkpoint_sha256"]:
                raise SealedAccessError(f"{weights} does not match the test-open manifest")
            meta = {"run": run["run"], "model_id": run["model_id"], "arm": run["arm"],
                    "training_seed": run["training_seed"], "checkpoint_role": role,
                    "role": ANALYSIS_ROLE[(run["role"], role)], "iteration": item["iteration"],
                    "checkpoint_sha256": item["checkpoint_sha256"]}
            name = f"{run['run']}_{ROLE_SUFFIX[role]}"
            controllers.append((RL3Controller.from_checkpoint(weights, name=name), meta))
    return controllers


def stage2_controllers(stage2_runs_root: Any, primary_model: str,
                       root: Path = REPO_ROOT) -> list[tuple[BaseController, dict]]:
    """S3-19: the 20 Stage 2 primary selected checkpoints of the two Stage 3 models (seeds 10_000-10_009)."""
    from rl.heldout import learned_controllers as stage2_learned

    from rl3.settings import MODELS
    manifest = json.loads((Path(root) / STAGE2_MANIFEST).read_text(encoding="utf-8"))
    runs = [{**run, "last_finite": None} for run in manifest["runs"]
            if run["variant"] == "primary" and run["model_id"] in MODELS]
    loaded = stage2_learned({**manifest, "runs": runs}, stage2_runs_root)
    return [(controller, {**meta, "role": "stage2" if meta["model_id"] == primary_model else "stage2_other"})
            for controller, meta in loaded]


def reference_controllers() -> list[tuple[BaseController, dict]]:
    return [(StaticBaseline(), {"role": "static"}), (SimHPABaseline(), {"role": "baseline"}),
            (TunedReactiveThresholdController(), {"role": "baseline"}), (ConstQuotaReference(), {"role": "reference"})]


def evaluate(suite: Sequence[tuple[str, Any, str]], learned: Sequence[tuple[BaseController, dict]], output_dir: Any,
             opened: Optional[OpenedSuite] = None) -> dict:
    """Every controller and reference on every ``(trace_id, trace, family)`` through frozen
    ``run_benchmark_suite``, reset seed 0. Closed traces need ``opened`` (AT3-SEAL-3)."""
    if opened is None:
        for _, trace, _ in suite:
            try:
                workloads.require_open_trace(trace)
            except ValueError as error:
                raise SealedAccessError(str(error)) from None
    elif not isinstance(opened, OpenedSuite):
        raise SealedAccessError("evaluate needs the OpenedSuite that require_test_open returns")
    out = Path(output_dir)
    controllers = [*learned, *reference_controllers()]
    traces = [trace for _, trace, _ in suite]
    manifests = run_benchmark_suite([c for c, _ in controllers], traces, seed=SEALED_RESET_SEED,
                                    output_dir=out / "manifests")
    rows, index = [], 0
    totals: dict[str, list[float]] = {}
    for controller, meta in controllers:
        for trace_id, trace, family in suite:
            manifest = manifests[index]
            index += 1
            if manifest["workload"]["sha256"] != trace.sha256 or manifest["controller"]["name"] != controller.name:
                raise RuntimeError("run_benchmark_suite returned manifests out of order")
            rows.append(analysis.row_from_manifest(manifest, meta, trace_id, family))
            totals.setdefault(controller.name, []).append(manifest["metrics"]["total_reward"])
    trajectories = ReferenceTrajectories()
    entries = [(trace, SEALED_RESET_SEED) for trace in traces]
    const_quota = []
    for controller, meta in controllers:
        if meta["role"] in ("static", "baseline"):
            continue
        result = check_entries(controller, entries, totals[controller.name], trajectories)
        const_quota.append({**meta, "controller": controller.name,
                            **{key: result[key] for key in ("episodes", "valid_episodes", "matching_episodes",
                                                            "matches_on_every_episode", "invalid_episodes")}})
    return {"rows": rows, "const_quota": const_quota,
            "invalid_episodes": [(row["controller"], row["trace_id"]) for row in rows if not row["valid"]]}


def sealed_entries() -> list[tuple[str, Any, str]]:
    return [(trace_id, trace, record.regime) for trace_id, trace, record in workloads.sealed_suite()]


def heldout_entries() -> list[tuple[str, Any, str]]:
    return [(trace_id, trace, trace_id.split("-")[0]) for trace_id, trace in workloads2.heldout_suite()]


def continuity_scores(rows: Sequence[Mapping]) -> dict:
    """S03 continuity: S per controller on the canonical and GEN groups of the Stage 2 held-out suite."""
    result: dict[str, dict] = {}
    for group in ("CANON", "GEN"):
        subset = [row for row in rows if row["family"] == group]
        for role in ("primary", "other"):
            for controller, ratios in analysis.log_ratios(subset, role).items():
                result.setdefault(controller, {})[group] = sum(ratios.values()) / len(ratios)
        for b, score in analysis.baseline_scores(subset).items():
            result.setdefault(b, {})[group] = score
    return result


def run(campaign_dir: Any, output_dir: Any, rerun_authorization: Optional[str] = None,
        stage2_runs_root: Any = None, stage2_authorization: Optional[str] = None) -> dict:
    opened = require_test_open()
    out = require_outside_repo(output_dir)
    if out.exists():
        raise SealedAccessError(f"{out} exists: the sealed suite runs once")
    campaign = require_outside_repo(campaign_dir)
    ledger = campaign / LEDGER_FILE
    if ledger.exists() and ledger.read_text(encoding="utf-8").strip() and not rerun_authorization:
        raise SealedAccessError(f"{ledger} records an earlier sealed evaluation; a rerun needs written authorization")
    if stage2_runs_root is not None and not stage2_authorization:
        raise SealedAccessError("the Stage 2 checkpoints run on the sealed suite only with written authorization "
                                "(S3-19)")
    manifest = opened.manifest
    learned = learned_controllers(manifest, campaign / RUNS)
    stage2 = [] if stage2_runs_root is None else stage2_controllers(stage2_runs_root,
                                                                    manifest["primary_pair"]["model_id"])
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"started": started, "output_dir": str(out), "rerun_authorization": rerun_authorization,
                                 "stage2_authorization": stage2_authorization,
                                 "test_open_manifest_sha256": opened.manifest_sha256}) + "\n")
    out.mkdir(parents=True, exist_ok=False)
    sealed = evaluate(sealed_entries(), [*learned, *stage2], out / "sealed", opened)
    selected = [(c, m) for c, m in learned if m["checkpoint_role"] == "selected"]
    continuity = evaluate(heldout_entries(), selected, out / "continuity", opened)
    stage2_scores = None
    if stage2:
        stage2_scores = list(analysis.seed_scores(sealed["rows"], "stage2").values())
    report = analysis.analyze(sealed["rows"], int(manifest["n"]), stage2_scores)
    record = {"spec_version": SPEC_LABEL, "git_commit": git_commit(), "started": started,
              "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "reset_seed": SEALED_RESET_SEED,
              "rerun_authorization": rerun_authorization, "stage2_authorization": stage2_authorization,
              "test_open_manifest_sha256": opened.manifest_sha256, "analysis": report, "sealed": sealed,
              "continuity": {"label": "already-seen traces (S3-20)", "scores": continuity_scores(continuity["rows"]),
                             **continuity}}
    checkpoint.write_json_new(out / RESULTS_FILE, string_keys(record))
    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run", help="the sealed evaluation, after the test-open commit")
    go.add_argument("--campaign-dir", required=True)
    go.add_argument("--output-dir", required=True)
    go.add_argument("--rerun-authorization")
    go.add_argument("--stage2-campaign-dir")
    go.add_argument("--stage2-authorization")
    args = parser.parse_args(argv)
    stage2_runs = None if args.stage2_campaign_dir is None else Path(args.stage2_campaign_dir) / "runs"
    record = run(args.campaign_dir, args.output_dir, args.rerun_authorization, stage2_runs, args.stage2_authorization)
    print(json.dumps({"episodes": len(record["sealed"]["rows"]), "invalid": record["sealed"]["invalid_episodes"],
                      "step1": record["analysis"]["primary"]["step1"]["pass"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
