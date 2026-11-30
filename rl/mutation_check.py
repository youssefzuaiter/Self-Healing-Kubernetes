#!/usr/bin/env python3
"""Stage 2 mutation check (SPEC_03 Section 6.6): PPO, shield, masking, GAE and recurrent code,
the Gate 2B configuration selection (RL-31) and run verification, and the Gate 2C
`CONST-QUOTA` check (RL-33), final checkpoint selection and held-out analysis.

    python -B rl/mutation_check.py              # every required mutant, 4 at a time
    python -B rl/mutation_check.py --jobs 1

Each mutant makes one exact-text edit to a temporary copy of ``sim/`` and ``rl/`` and runs
the Stage 2A suite on that copy, without ``check_frozen.py``: that module checks the
frozen files and git state, which no edit to ``rl/`` can change. A mutant is killed when
the suite fails. The working tree is never changed. Exit code 0 means the baseline
passed and every required mutant was killed.

Mutants are hand-picked, not generated. A clean run is evidence, not proof. Edits known
to be equivalent are listed in ``EQUIVALENT`` with the reason, and are not required.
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
PPO, POLICY, COLLECTOR, CONTROLLERS = "rl/ppo.py", "rl/policy.py", "rl/collector.py", "rl/controllers.py"
TUNE = "rl/tune.py"
CONST_QUOTA, FINAL, ANALYSIS = "rl/const_quota.py", "rl/final.py", "rl/analysis.py"
TIMEOUT_SECONDS = 1200


class Mutant(NamedTuple):
    group: str
    name: str
    path: str
    old: str
    new: str


REQUIRED = [
    # PPO ratio and clipping
    Mutant("ratio", "log-ratio sign flipped", PPO, "log_ratio = new_log_prob - old_log_prob",
           "log_ratio = old_log_prob - new_log_prob"),
    Mutant("ratio", "ratio without exp", PPO, "ratio = torch.exp(log_ratio)", "ratio = 1.0 + log_ratio"),
    Mutant("ratio", "max instead of min", PPO, "-torch.minimum(unclipped, clipped)", "-torch.maximum(unclipped, clipped)"),
    Mutant("ratio", "clip range doubled", PPO, "torch.clamp(ratio, 1.0 - hp.clip_epsilon, 1.0 + hp.clip_epsilon)",
           "torch.clamp(ratio, 1.0 - 2 * hp.clip_epsilon, 1.0 + 2 * hp.clip_epsilon)"),
    Mutant("ratio", "no clipping", PPO, "clipped = torch.clamp(ratio, 1.0 - hp.clip_epsilon, 1.0 + hp.clip_epsilon) * advantages",
           "clipped = ratio * advantages"),
    Mutant("ratio", "policy loss sign flipped", PPO, "policy = -torch.minimum(", "policy = torch.minimum("),
    Mutant("ratio", "value target not scaled by c_V", PPO, "returns / settings.value_scale", "returns"),
    Mutant("ratio", "value loss without one half", PPO, "value = 0.5 * (v_hat", "value = 1.0 * (v_hat"),
    Mutant("ratio", "entropy bonus sign flipped", PPO, "entropy_loss = -hp.entropy_coef * entropy.mean()",
           "entropy_loss = hp.entropy_coef * entropy.mean()"),
    Mutant("ratio", "joint log-prob averaged over heads", POLICY, "return per_head.sum(dim=-1)",
           "return per_head.mean(dim=-1)"),
    Mutant("ratio", "entropy of head 0 only", POLICY, "return -(log_probs.exp() * log_probs).sum(dim=-1).sum(dim=-1)",
           "return -(log_probs.exp() * log_probs).sum(dim=-1)[..., 0]"),
    Mutant("ratio", "actor and critic clipped jointly", PPO,
           "actor = torch.nn.utils.clip_grad_norm_(list(agent.actor.parameters()), max_norm)",
           "actor = torch.nn.utils.clip_grad_norm_(list(agent.parameters()), max_norm)"),
    Mutant("ratio", "actor gradients never clipped", PPO,
           "actor = torch.nn.utils.clip_grad_norm_(list(agent.actor.parameters()), max_norm)",
           "actor = torch.nn.utils.clip_grad_norm_(list(agent.actor.parameters()), 1e9)"),
    Mutant("ratio", "one epoch fewer", PPO, "    for _ in range(settings.epochs):\n",
           "    for _ in range(settings.epochs - 1):\n"),
    # Shield: the stored log-prob and the loss action are those of a_raw
    Mutant("shield", "stored log-prob of the approved action", COLLECTOR,
           "            a_approved[k, e] = token.deltas\n",
           "            a_approved[k, e] = token.deltas\n"
           "            if k > 0:\n"
           "                approved = torch.as_tensor(np.asarray(token.deltas, dtype=np.int64) - action_min)\n"
           "                old_log_prob[k, e] = float(joint_log_prob(logits[e:e + 1], approved[None])[0])\n"),
    Mutant("shield", "loss scores the approved action", PPO,
           "action_index=torch.from_numpy(buffer.action_index)",
           "action_index=torch.from_numpy(buffer.a_approved + HOLD_INDEX)"),
    Mutant("shield", "proposal without the action_min offset", COLLECTOR, "a_raw_k = action_index[k] + action_min",
           "a_raw_k = action_index[k]"),
    Mutant("shield", "approve called twice per step", COLLECTOR, "            token = env.shield.approve(proposal)\n",
           "            env.shield.approve(proposal)\n            token = env.shield.approve(proposal)\n"),
    Mutant("shield", "step 0 is trainable", COLLECTOR, "train_mask = np.zeros(shape, dtype=bool)",
           "train_mask = np.ones(shape, dtype=bool)"),
    Mutant("shield", "step 0 is sampled", COLLECTOR, "            if k > 0:\n                sampled",
           "            if k >= 0:\n                sampled"),
    Mutant("shield", "adapter does not hold at step 0", CONTROLLERS, "        if step_index == 0:\n            return (0, 0, 0, 0)",
           "        if step_index < 0:\n            return (0, 0, 0, 0)"),
    # NaN-safe operand masking
    Mutant("masking", "feedforward masked slots not removed", PPO, "keep = ids[prepared.train_mask.reshape(-1)[ids]]",
           "keep = ids"),
    Mutant("masking", "recurrent step-0 slots kept", PPO, "selected = batch.valid & batch.train_mask",
           "selected = batch.valid"),
    Mutant("masking", "padded observations not replaced", PPO,
           "obs = torch.where(batch.valid[..., None, None], batch.obs, torch.zeros((), dtype=batch.obs.dtype))",
           "obs = batch.obs"),
    Mutant("masking", "padded observations multiplied by the mask", PPO,
           "obs = torch.where(batch.valid[..., None, None], batch.obs, torch.zeros((), dtype=batch.obs.dtype))",
           "obs = batch.obs * batch.valid[..., None, None]"),
    Mutant("masking", "advantage statistics over all slots", PPO, "chosen = advantages[selected]",
           "chosen = advantages.reshape(-1)"),
    Mutant("masking", "step-0 advantage not zeroed", PPO, "advantages[t] = np.where(train_mask[t], advantage, 0.0)",
           "advantages[t] = advantage"),
    Mutant("masking", "step-0 return not zeroed", PPO, "returns[t] = np.where(train_mask[t], advantage + values[t], 0.0)",
           "returns[t] = advantage + values[t]"),
    # GAE: terminal versus truncation
    Mutant("gae", "terminal step bootstraps", PPO, "bootstrap = np.where(terminated[t], 0.0, next_value)",
           "bootstrap = next_value"),
    Mutant("gae", "truncation does not stop the recursion", PPO,
           "carried = np.where(terminated[t] | truncated[t], 0.0, next_advantage)",
           "carried = np.where(terminated[t], 0.0, next_advantage)"),
    Mutant("gae", "termination does not stop the recursion", PPO,
           "carried = np.where(terminated[t] | truncated[t], 0.0, next_advantage)",
           "carried = np.where(truncated[t], 0.0, next_advantage)"),
    Mutant("gae", "lambda dropped", PPO, "advantage = delta + gamma * lam * carried", "advantage = delta + gamma * carried"),
    Mutant("gae", "gamma dropped from the bootstrap", PPO, "delta = reward[t] + gamma * bootstrap - values[t]",
           "delta = reward[t] + bootstrap - values[t]"),
    Mutant("gae", "returns without the value baseline", PPO, "np.where(train_mask[t], advantage + values[t], 0.0)",
           "np.where(train_mask[t], advantage, 0.0)"),
    Mutant("gae", "bootstrap from the current value", PPO, "next_value = values[t + 1] if t + 1 < steps else final",
           "next_value = values[t] if t + 1 < steps else final"),
    Mutant("gae", "TRUNC-BOOT keeps the terminal flag", PPO, "terminated[-1], truncated[-1] = False, True",
           "terminated[-1], truncated[-1] = True, True"),
    Mutant("gae", "TRUNC-BOOT bootstrap from a reset critic state", COLLECTOR,
           "final_values, _ = agent.critic.step(torch.from_numpy(final_obs), state_critic)",
           "final_values, _ = agent.critic.step(torch.from_numpy(final_obs), agent.zero_state(envs_count))"),
    # Recurrent chunking and boundary masks
    Mutant("recurrent", "chunk initial state always zero", PPO,
           "h_actor0[column] = prepared.h_actor[chunk.start, chunk.env]", "h_actor0[column] = 0.0"),
    Mutant("recurrent", "chunk initial state one step early", PPO,
           "h_critic0[column] = prepared.h_critic[chunk.start, chunk.env]",
           "h_critic0[column] = prepared.h_critic[max(chunk.start - 1, 0), chunk.env]"),
    Mutant("recurrent", "timesteps reversed inside a chunk", PPO,
           "obs[:count, column] = prepared.obs[span, chunk.env]", "obs[:count, column] = prepared.obs[span, chunk.env].flip(0)"),
    Mutant("recurrent", "valid mask one step too long", PPO, "valid[:count, column] = True",
           "valid[:count + 1, column] = True"),
    Mutant("recurrent", "padding at the start of a chunk", PPO, "valid[:count, column] = True",
           "valid[length - count:, column] = True"),
    Mutant("recurrent", "overlapping chunks", PPO, "for env in range(envs) for start in range(0, steps, length))",
           "for env in range(envs) for start in range(0, steps, max(1, length // 2)))"),
    Mutant("recurrent", "last chunk not shortened", PPO, "Chunk(env, start, min(length, steps - start))",
           "Chunk(env, start, length)"),
    # Gate 2B configuration selection (RL-31) and run verification
    Mutant("selection", "ties go to the highest configuration ID", TUNE,
           "key=lambda config: (means[config], CONFIG_ORDER[config])",
           "key=lambda config: (means[config], -CONFIG_ORDER[config])"),
    Mutant("selection", "score from the first tuning seed only", TUNE,
           "means[config] = sum(by_seed[seed] for seed in TUNING_SEEDS) / len(TUNING_SEEDS)",
           "means[config] = by_seed[TUNING_SEEDS[0]]"),
    Mutant("selection", "score from the last checkpoint", TUNE,
           'return float(summary["selected_checkpoint"]["validation_score"])',
           'return float(summary["checkpoints"][-1]["validation_score"])'),
    Mutant("selection", "numerically failed runs excluded", TUNE,
           'runs = [summary for summary in summaries if summary["model_id"] == model_id]',
           'runs = [summary for summary in summaries if summary["model_id"] == model_id'
           ' and summary["status"] != "numerical_failure"]'),
    Mutant("selection", "checkpoint hashes not verified", TUNE,
           'if checkpoint.file_sha256(weights) != record["checkpoint_sha256"]:', "if False:"),
    # Gate 2C: CONST-QUOTA (RL-33), final checkpoint selection (Section 4.2) and the analysis (Section 5.3)
    Mutant("gate2c", "CONST-QUOTA compares proposals, not approved", CONST_QUOTA,
           "approved.append(tuple(int(value) for value in token.deltas))",
           "approved.append(tuple(int(value) for value in raw))"),
    Mutant("gate2c", "CONST-QUOTA replay guard skipped", CONST_QUOTA,
           'valid = replay_total == frozen_total and ref["valid"]', 'valid = ref["valid"]'),
    Mutant("gate2c", "final selection takes the last checkpoint", FINAL,
           '"selected": checkpoint_entry(summary["selected_checkpoint"]),',
           '"selected": checkpoint_entry(summary["last_finite_checkpoint"]),'),
    Mutant("gate2c", "n counts seeds x workloads", ANALYSIS,
           "d = [endpoints[a][s] - endpoints[b][s] for s in seeds]",
           "d = [endpoints[a][s] - endpoints[b][s] for s in seeds for _ in range(7)]"),
    Mutant("gate2c", "Holm over more than the two primary p-values", ANALYSIS,
           "adjusted = holm_adjust(primary_p)", "adjusted = holm_adjust(primary_p + secondary_p)[:2]"),
]

EQUIVALENT = [
    ("selected = batch.train_mask (dropping valid)", "the batcher stores train_mask = False at every padded slot, "
     "so train_mask already implies valid; the selected set is identical"),
]


class Result(NamedTuple):
    mutant: Optional[Mutant]
    status: str
    failures: list
    seconds: float


def run_suite(mutant: Optional[Mutant]) -> Result:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="stage2a-mutant-") as directory:
        root = Path(directory)
        for folder in ("sim", "rl"):
            shutil.copytree(ROOT / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__"))
        if mutant is not None:
            target = root / mutant.path
            source = target.read_text()
            if source.count(mutant.old) != 1:
                return Result(mutant, "BAD PATTERN", [], 0.0)
            target.write_text(source.replace(mutant.old, mutant.new))
        command = [sys.executable, "-B", "-m", "pytest", "-q", "--tb=no", "-x", "-p", "no:cacheprovider",
                   "-o", "python_files=check_*.py", "--ignore=rl/tests/check_frozen.py", "rl/tests"]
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
        print(f"{result.status:18} {result.mutant.group:10} {result.mutant.name:46} {first}")
    killed = sum(result.status.startswith("killed") for result in results)
    print(f"\nrequired: {killed}/{len(results)} killed")
    print("\nequivalent edits (not required):")
    for name, reason in EQUIVALENT:
        print(f"  {name}: {reason}")
    return 0 if killed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
