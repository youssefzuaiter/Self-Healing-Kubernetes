#!/usr/bin/env python3
"""Stage 3 mutation check (SPEC_04 Section 8): the arms, the F2 reward and its cache, the sealed
guards, the selection rules, the power calculation and the primary analysis.

    python -B rl3/mutation_check.py              # every required mutant, 4 at a time
    python -B rl3/mutation_check.py --jobs 1

Each mutant makes one exact-text edit to a temporary copy of ``sim/``, ``rl/``, ``rl3/`` and
``results/gate2c/`` and runs the Stage 3 suite on that copy, without ``check_frozen3.py``:
that module checks the frozen files and git state, which no edit to ``rl3/`` can change. A
mutant is killed when the suite fails. The working tree is never changed. Exit code 0 means
the baseline passed and every required mutant was killed.

No mutant can make a test run anything on a sealed or held-out trace: every test of a guard
replaces the runner with a sentinel that raises before an episode starts. Mutants are
hand-picked; a clean run is evidence, not proof.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[1]
ARMS, REWARD, TRAIN, CONTROLLERS = "rl3/arms.py", "rl3/reward.py", "rl3/train.py", "rl3/controllers.py"
SEALED, ANALYSIS, SELECTION, POWER, LAUNCHER = ("rl3/sealed.py", "rl3/analysis.py", "rl3/selection.py",
                                                "rl3/power.py", "rl3/launcher.py")
COPIED = ("sim", "rl", "rl3", "results/gate2c")
TIMEOUT_SECONDS = 1800


class Mutant(NamedTuple):
    group: str
    name: str
    path: str
    old: str
    new: str


REQUIRED = [
    # SPEC_04 Section 8, the listed mutants
    Mutant("arms", "F1 mask skipped in the PPO loss", ARMS,
           "    return output + torch.tensor(F1_MASK, dtype=output.dtype)\n",
           "    return output if torch.is_grad_enabled() else output + torch.tensor(F1_MASK, dtype=output.dtype)\n"),
    Mutant("arms", "F1 mask not applied by the evaluation controller", CONTROLLERS,
           "        prepare_agent(agent, chosen.arm_id, initialize=False)  # re-applies the F1 mask; never the F3 bias\n",
           ""),
    Mutant("arms", "F3 bias on the wrong index", ARMS, "agent.actor.head.output.bias[HOLD_INDEX] = hold_bias",
           "agent.actor.head.output.bias[HOLD_INDEX + 1] = hold_bias"),
    Mutant("reward", "F2 scaling leaks into validation", TRAIN,
           "        static = evaluate.static_costs(entries)  # the frozen reward: F2 never reaches validation\n",
           "        static = [c / 360.0 if chosen.reward_scaling else c for c in evaluate.static_costs(entries)]\n"),
    Mutant("reward", "F2 divides by C_static, not C_static/360", REWARD,
           "reward=buffer.reward / (costs / EPISODE_STEPS)[None, :]", "reward=buffer.reward / costs[None, :]"),
    Mutant("reward", "static cache keyed by trace name", REWARD,
           "        if trace.sha256 not in self.entries:\n"
           "            self.entries[trace.sha256] = static_cost(trace)\n"
           "            self.computed += 1\n"
           "        return self.entries[trace.sha256]\n",
           "        if trace.name not in self.entries:\n"
           "            self.entries[trace.name] = static_cost(trace)\n"
           "            self.computed += 1\n"
           "        return self.entries[trace.name]\n"),
    Mutant("sealed", "sealed guard skipped", SEALED, "    if opened is None:\n        for _, trace, _ in suite:",
           "    if False:\n        for _, trace, _ in suite:"),
    Mutant("sealed", "test-open commit check skipped", SEALED,
           "    if committed.returncode != 0 or committed.stdout != path.read_bytes():", "    if False:"),
    Mutant("analysis", "step 1 accepts either baseline", ANALYSIS,
           'step1["pass"] = all(step1[b]["reject"] for b in BASELINES)',
           'step1["pass"] = any(step1[b]["reject"] for b in BASELINES)'),
    Mutant("analysis", "step 2 runs when step 1 failed", ANALYSIS, '    if step1["pass"]:\n', "    if True:\n"),
    Mutant("analysis", "margin sign flipped", ANALYSIS, "shifted = mean - margin", "shifted = mean + margin"),
    Mutant("analysis", "n counts seeds x traces", ANALYSIS,
           "d = {b: [seed_scores_[s] - baseline_scores_[b] for s in seeds] for b in BASELINES}",
           "d = {b: [seed_scores_[s] - baseline_scores_[b] for s in seeds for _ in range(28)] for b in BASELINES}"),
    Mutant("selection", "selection takes the last checkpoint", SELECTION,
           'return min(scored, key=lambda record: (record["validation_score"], record["iteration"])) if scored else None',
           "return scored[-1] if scored else None"),
    Mutant("selection", "exit rule uses max instead of min", SELECTION,
           "return min(float(baseline_scores[b]) for b in BASELINES) + EXIT_MARGIN",
           "return max(float(baseline_scores[b]) for b in BASELINES) + EXIT_MARGIN"),
    Mutant("power", "one-sided alpha 0.05", POWER, "alpha: float = ALPHA_ONE_SIDED, replicates",
           "alpha: float = 0.05, replicates"),
    # Further mutants
    Mutant("arms", "F3 bias re-applied when a checkpoint loads", ARMS, "    if initialize and chosen.hold_bias:",
           "    if chosen.hold_bias:"),
    Mutant("selection", "arm ties go to the later arm", SELECTION,
           "key=lambda arm_id: (means[arm_id], order[arm_id])", "key=lambda arm_id: (means[arm_id], -order[arm_id])"),
    Mutant("selection", "pair ties go to M3-self-loop", SELECTION, "0 if m == PRIMARY_TIE_MODEL else 1",
           "1 if m == PRIMARY_TIE_MODEL else 0"),
    Mutant("sealed", "checkpoint SHA-256 not verified", SEALED,
           'if not weights.is_file() or checkpoint.file_sha256(weights) != item["checkpoint_sha256"]:',
           "if not weights.is_file():"),
    Mutant("sealed", "rerun allowed without authorization", SEALED,
           'if ledger.exists() and ledger.read_text(encoding="utf-8").strip() and not rerun_authorization:',
           "if False:"),
    Mutant("launcher", "run checkpoints not verified", LAUNCHER,
           'if checkpoint.file_sha256(weights) != record["checkpoint_sha256"]:', "if False:"),
    Mutant("launcher", "a summary from another arm accepted", LAUNCHER,
           'expected = {"model_id": spec.model_id, "arm": spec.arm_id,', 'expected = {"model_id": spec.model_id,'),
    Mutant("analysis", "G4 against the worse baseline", ANALYSIS,
           "best = min(theirs[b][family] for b in BASELINES)", "best = max(theirs[b][family] for b in BASELINES)"),
]

EQUIVALENT = [
    ("rl3/checkpoint.py without prepare_agent", "RL3Controller re-applies the mask itself; the loader's call is "
     "a second layer, so removing either one alone leaves every controller masked"),
    ("StaticCostCache.cost without require_open_trace", "static_cost checks the same guard before every replay"),
]


class Result(NamedTuple):
    mutant: Optional[Mutant]
    status: str
    failures: list
    seconds: float


def run_suite(mutant: Optional[Mutant]) -> Result:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="stage3-mutant-") as directory:
        root = Path(directory)
        for folder in COPIED:
            shutil.copytree(ROOT / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__"))
        if mutant is not None:
            target = root / mutant.path
            source = target.read_text()
            if source.count(mutant.old) != 1:
                return Result(mutant, "BAD PATTERN", [], 0.0)
            target.write_text(source.replace(mutant.old, mutant.new))
        command = [sys.executable, "-B", "-m", "pytest", "-q", "--tb=no", "-x", "-p", "no:cacheprovider",
                   "-o", "python_files=check_*.py", "--ignore=rl3/tests/check_frozen3.py", "rl3/tests"]
        try:
            completed = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
                                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        except subprocess.TimeoutExpired:
            return Result(mutant, "killed (timeout)", [], time.perf_counter() - started)
    seconds = time.perf_counter() - started
    if completed.returncode == 0:
        return Result(mutant, "SURVIVED", [], seconds)
    failures = re.findall(r"^(?:FAILED|ERROR) \S*?::(\S+)", completed.stdout, flags=re.M)
    status = "killed" if failures else f"killed (exit {completed.returncode})"
    return Result(mutant, status, failures, seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    baseline = run_suite(None)
    if baseline.status != "SURVIVED":
        print(f"Baseline suite must pass first. Status: {baseline.status}, failures: {baseline.failures}")
        return 2
    print(f"Baseline suite passed in {baseline.seconds:.0f} s.\n")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run_suite, REQUIRED))
    for result in results:
        first = result.failures[0].split("[")[0] if result.failures else "-"
        print(f"{result.status:18} {result.mutant.group:10} {result.mutant.name:48} {first}")
    killed = sum(result.status.startswith("killed") for result in results)
    print(f"\nrequired: {killed}/{len(results)} killed")
    print("\nequivalent edits (not required):")
    for name, reason in EQUIVALENT:
        print(f"  {name}: {reason}")
    return 0 if killed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
