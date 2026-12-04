"""`CONST-QUOTA`, a descriptive Gate 2C check (SPEC_03 RL-33, Section 7.2 item 15).

The reference controller proposes hold at step 0 and +1 for every scalable service at every
later step. It is a reference trajectory, not a baseline: it enters no contrast, test,
interval or claim-4 table.

A checkpoint matches the reference on an episode when its approved deltas equal the
reference controller's at every control step, on the same trace with the same reset seed.
Approved deltas are read by ``replay_episode``, which uses only the public interfaces the
frozen ``run_episode`` itself uses. Per episode, the replay's total reward must equal frozen
``run_episode``'s ``metrics.total_reward`` exactly; otherwise the check is invalid for that
episode and is reported so. Scores always come from frozen ``run_episode``.

    python -B -m rl.const_quota validation --checkpoint PT --out JSON   # one checkpoint
    python -B -m rl.const_quota reference --out JSON                    # the reference itself
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from rl import checkpoint, evaluate
from rl.settings import SPEC_VERSION
from sim.baselines import BaseController
from sim.config import NUM_SCALABLE, SimulatorConfig
from sim.env import MicroserviceMeshEnv
from sim.runner import run_episode

REFERENCE_NAME = "const_quota_reference"
HOLD = (0,) * NUM_SCALABLE
SCALE_UP = (1,) * NUM_SCALABLE


class ConstQuotaReference(BaseController):
    """RL-33: hold at step 0, then +1 for every scalable service. Never a baseline."""

    def __init__(self) -> None:
        super().__init__({"rule": "hold at step 0, then +1 for every scalable service", "spec": "RL-33"})

    @property
    def name(self) -> str:
        return REFERENCE_NAME

    def propose(self, observation: Mapping[str, Any], config: SimulatorConfig,
                step_index: int) -> tuple[int, int, int, int]:
        return HOLD if step_index == 0 else SCALE_UP


def replay_episode(controller: BaseController, trace: Any, reset_seed: int,
                   config: Optional[SimulatorConfig] = None) -> tuple[list[tuple[int, ...]], float]:
    """Approved deltas per control step and the total reward, through public interfaces only.

    The loop is ``run_episode``'s: reset, propose, approve once, step. The total reward is
    summed exactly as ``run_episode`` sums it.
    """
    cfg = config if config is not None else SimulatorConfig()
    controller.reset()
    env = MicroserviceMeshEnv(traffic_trace=trace.values, config=cfg)
    observation, _ = env.reset(seed=int(reset_seed))
    approved: list[tuple[int, ...]] = []
    rewards: list[float] = []
    terminated = truncated = False
    while not (terminated or truncated):
        raw = controller.propose(observation, env.config, env.step_index)
        token = env.shield.approve(raw)
        approved.append(tuple(int(value) for value in token.deltas))
        observation, reward, terminated, truncated, _ = env.step(token)
        rewards.append(float(reward))
    return approved, float(np.sum(rewards))


def frozen_total_reward(controller: BaseController, trace: Any, reset_seed: int) -> float:
    return run_episode(controller, trace, seed=int(reset_seed))["metrics"]["total_reward"]


class ReferenceTrajectories:
    """The reference controller's approved deltas per (trace, reset seed), computed once each."""

    def __init__(self) -> None:
        self.controller = ConstQuotaReference()
        self.cache: dict[tuple[str, int], dict] = {}

    def get(self, trace: Any, reset_seed: int) -> dict:
        key = (trace.sha256, int(reset_seed))
        if key not in self.cache:
            approved, replay_total = replay_episode(self.controller, trace, reset_seed)
            frozen_total = frozen_total_reward(self.controller, trace, reset_seed)
            self.cache[key] = {"approved": approved, "valid": replay_total == frozen_total,
                               "replay_total_reward": replay_total, "frozen_total_reward": frozen_total}
        return self.cache[key]


def check_entries(controller: BaseController, entries: Sequence[evaluate.Entry],
                  frozen_totals: Optional[Sequence[float]] = None,
                  reference: Optional[ReferenceTrajectories] = None) -> dict:
    """RL-33 for one controller on ``entries``. ``frozen_totals`` are ``run_episode``'s, if already known."""
    reference = reference or ReferenceTrajectories()
    totals = (list(frozen_totals) if frozen_totals is not None
              else [frozen_total_reward(controller, trace, reset) for trace, reset in entries])
    rows = []
    for (trace, reset_seed), frozen_total in zip(entries, totals, strict=True):
        approved, replay_total = replay_episode(controller, trace, reset_seed)
        ref = reference.get(trace, reset_seed)
        valid = replay_total == frozen_total and ref["valid"]
        mismatch = next((k for k, (a, b) in enumerate(zip(approved, ref["approved"], strict=True)) if a != b), None)
        rows.append({"name": trace.name, "sha256": trace.sha256, "reset_seed": int(reset_seed), "valid": valid,
                     "matches_reference": valid and mismatch is None, "first_mismatch_step": mismatch,
                     "replay_total_reward": replay_total, "frozen_total_reward": frozen_total})
    return {"controller": controller.name, "episodes": len(rows),
            "valid_episodes": sum(row["valid"] for row in rows),
            "matching_episodes": sum(row["matches_reference"] for row in rows),
            "matches_on_every_episode": bool(rows) and all(row["matches_reference"] for row in rows),
            "invalid_episodes": [row["name"] for row in rows if not row["valid"]], "rows": rows}


def check_checkpoint_on_validation(weights_path: Any, reference: Optional[ReferenceTrajectories] = None) -> dict:
    """RL-33 on the validation suite for one saved checkpoint.

    The frozen totals come from ``evaluate.validate``, whose score must equal the score the run
    recorded for this checkpoint, bit for bit; otherwise the result is refused.
    """
    from rl.controllers import RLController  # torch is imported only when a checkpoint is checked

    weights = Path(weights_path).resolve()
    sidecar = json.loads(checkpoint.sidecar_path(weights).read_text(encoding="utf-8"))
    controller = RLController.from_checkpoint(weights)
    entries = evaluate.validation_entries()
    result = evaluate.validate(controller, entries)
    recorded = sidecar["validation"]["score"] if sidecar.get("validation") else None
    if recorded is not None and result["score"] != recorded:
        raise RuntimeError(f"{weights.name}: validation score {result['score']!r} differs from the recorded "
                           f"{recorded!r}")
    check = check_entries(controller, entries, [row["total_reward"] for row in result["traces"]], reference)
    return {"spec_version": SPEC_VERSION, "suite": "validation", "checkpoint": str(weights),
            "checkpoint_sha256": checkpoint.file_sha256(weights), "params": sidecar["params"],
            "validation_score": result["score"], "recorded_validation_score": recorded, **check}


def reference_on_validation() -> dict:
    """The reference controller's own validation score and check (the descriptive row of RL-33)."""
    entries = evaluate.validation_entries()
    controller = ConstQuotaReference()
    result = evaluate.validate(controller, entries)
    check = check_entries(controller, entries, [row["total_reward"] for row in result["traces"]])
    return {"spec_version": SPEC_VERSION, "suite": "validation", "controller": REFERENCE_NAME,
            "params": controller.params, "validation_score": result["score"], **check}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("validation", help="RL-33 on the validation suite for one checkpoint")
    one.add_argument("--checkpoint", required=True)
    one.add_argument("--out", required=True)
    ref = commands.add_parser("reference", help="the reference controller on the validation suite")
    ref.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    from rl.train import require_outside_repo

    out = require_outside_repo(args.out)
    result = check_checkpoint_on_validation(args.checkpoint) if args.command == "validation" else reference_on_validation()
    checkpoint.write_json_new(out, result)
    print(json.dumps({key: result[key] for key in ("controller", "matching_episodes", "episodes", "valid_episodes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
