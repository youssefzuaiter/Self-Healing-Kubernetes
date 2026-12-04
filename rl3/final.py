"""Gate 3C final runs, their selection and the test-open manifest (SPEC_04 Sections 6.1 and 6.2).

    python -B -m rl3.final run --output-dir DIR --gate3b FILE --processes 4
    python -B -m rl3.final select --output-dir DIR --gate3b FILE
    python -B -m rl3.final manifest --output-dir DIR --out rl3/test_open_manifest.json

Runs use the Gate 3B launcher unchanged. Nothing here runs a policy on a sealed trace: that
is ``rl3.sealed``, after the test-open manifest is committed.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from rl import checkpoint
from rl.final import trace_sequences_identical
from rl.train import git_commit, require_outside_repo
from rl3 import launcher, workloads
from rl3.launcher import RunSpec3
from rl3.settings import SPEC_LABEL

REPO_ROOT = Path(__file__).resolve().parents[1]
FINAL_FILE = "gate3c_selection.json"
MANIFEST_RELATIVE = "rl3/test_open_manifest.json"
# The sealed evaluation and the analysis start here; every rl3 module they import is pinned.
ANALYSIS_ENTRY_POINTS = ("rl3/sealed.py", "rl3/analysis.py", "rl3/final.py")


def rl3_imports(relative: str, root: Path = REPO_ROOT) -> set[str]:
    """``rl3`` modules imported by one file, as repository-relative paths."""
    tree = ast.parse((root / relative).read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        names: Iterable[str] = ()
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
        for name in names:
            if name == "rl3" or not name.startswith("rl3."):
                continue
            path = "/".join(name.split(".")[:2]) + ".py"
            if (root / path).is_file():
                found.add(path)
    return found


def analysis_modules(root: Path = REPO_ROOT) -> list[str]:
    """The transitive closure of ``rl3`` imports from the analysis entry points, plus ``rl3/settings.py``."""
    seen, queue = set(), list(ANALYSIS_ENTRY_POINTS) + ["rl3/settings.py"]
    while queue:
        path = queue.pop()
        if path not in seen:
            seen.add(path)
            queue.extend(rl3_imports(path, root) - seen)
    return sorted(seen)


def read_gate3b(path: Any) -> dict:
    selection = json.loads(Path(path).read_text(encoding="utf-8"))
    if not selection.get("proceed_to_gate_3c"):
        raise RuntimeError("the Gate 3B selection says Stage 3 stops before Gate 3C (Section 5.4 or 5.5)")
    return selection


def plan(gate3b: dict, iterations: int = launcher.ITERATIONS) -> list[RunSpec3]:
    pair = gate3b["primary_pair"]
    return launcher.final_plan(pair["model_id"], pair["arm"], pair["other_arm"], int(gate3b["power"]["n"]),
                               iterations)


def select_final(output_dir: Any, gate3b_path: Any, specs: Optional[Sequence[RunSpec3]] = None) -> dict:
    """Verify every final run and record its selected and last finite checkpoints (written once)."""
    root = require_outside_repo(output_dir)
    gate3b = read_gate3b(gate3b_path)
    pair = gate3b["primary_pair"]
    specs = plan(gate3b) if specs is None else list(specs)
    found = launcher.verified_summaries(root, specs)
    runs = []
    for spec, summary in found:
        record = launcher.run_record(spec, summary)
        record["role"] = "primary" if (spec.model_id, spec.arm_id) == (pair["model_id"], pair["arm"]) else "other"
        runs.append(record)
    selection = {"spec_version": SPEC_LABEL, "git_commit": git_commit(), "primary_pair": pair,
                 "n": int(gate3b["power"]["n"]), "gate3b_selection_sha256": checkpoint.file_sha256(gate3b_path),
                 "trace_sequences_identical": trace_sequences_identical([summary for _, summary in found]),
                 "runs": runs}
    checkpoint.write_json_new(root / FINAL_FILE, selection)
    return selection


def test_open_manifest(output_dir: Any, root: Path = REPO_ROOT) -> dict:
    """Section 6.2: every final checkpoint's SHA-256, the pair, N, the analysis code and the sealed suite."""
    campaign = require_outside_repo(output_dir)
    selection = json.loads((campaign / FINAL_FILE).read_text(encoding="utf-8"))
    runs = []
    for run in selection["runs"]:
        entry = {key: run[key] for key in ("run", "model_id", "arm", "training_seed", "role", "status")}
        for role in ("selected", "last_finite"):
            item = run[role]
            entry[role] = None if item is None else {"iteration": item["iteration"],
                                                      "checkpoint_sha256": item["checkpoint_sha256"]}
        runs.append(entry)
    pair = selection["primary_pair"]
    return {"manifest": "Stage 3 test-open manifest (SPEC_04 Section 6.2)", "spec_version": SPEC_LABEL,
            "n": selection["n"], "primary_pair": {"model_id": pair["model_id"], "arm": pair["arm"]},
            "other": {"model_id": pair["other_model"], "arm": pair["other_arm"]},
            "runs_commit": sorted({str(run["train_git_commit"]) for run in selection["runs"]}),
            "selection_sha256": checkpoint.file_sha256(campaign / FINAL_FILE),
            "gate3b_selection_sha256": selection["gate3b_selection_sha256"], "runs": runs,
            "analysis_code_sha256": {path: checkpoint.file_sha256(root / path) for path in analysis_modules(root)},
            "sealed_suite": [{"id": trace_id, "sha256": trace.sha256, "regime": record.regime}
                             for trace_id, trace, record in workloads.sealed_suite()]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="the Gate 3C final runs")
    run.add_argument("--output-dir", required=True)
    run.add_argument("--gate3b", required=True)
    run.add_argument("--processes", required=True, type=int)
    choose = commands.add_parser("select", help="verify every final run")
    choose.add_argument("--output-dir", required=True)
    choose.add_argument("--gate3b", required=True)
    man = commands.add_parser("manifest", help="write the test-open manifest")
    man.add_argument("--output-dir", required=True)
    man.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        outcome = launcher.launch(plan(read_gate3b(args.gate3b)), args.output_dir, args.processes)
        print(json.dumps({key: outcome[key] for key in ("skipped_complete", "finished", "failed", "not_started")},
                         indent=2))
        return 0 if not outcome["failed"] and not outcome["not_started"] else 1
    if args.command == "select":
        selection = select_final(args.output_dir, args.gate3b)
        print(json.dumps({"runs": len(selection["runs"]),
                          "trace_sequences_identical": selection["trace_sequences_identical"]}, indent=2))
        return 0
    manifest = test_open_manifest(args.output_dir)
    out = Path(args.out).resolve()
    if out != REPO_ROOT / MANIFEST_RELATIVE:
        raise ValueError(f"the test-open manifest belongs at {MANIFEST_RELATIVE}")
    checkpoint.write_json_new(out, manifest)
    print(json.dumps({"runs": len(manifest["runs"]), "out": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
