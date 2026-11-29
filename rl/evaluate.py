"""Validation evaluation through the frozen runner (SPEC_03 Sections 4.2 and 5.1).

Validation uses deterministic actions and the frozen ``run_episode``, which approves every
proposal exactly once. The score is ``S_val = mean_w ln(C_policy,w / C_static,w)`` with
``C = -total_reward``; lower is better.

Held-out evaluation is not here: it belongs to Gate 2C, after the test-open commit
(Section 4.3), and must not run before then.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Optional, Sequence

from rl import seeds
from rl.workloads import validation_suite
from sim.baselines import BaseController, StaticBaseline
from sim.runner import run_episode
from sim.workloads import WorkloadTrace

Entry = tuple[WorkloadTrace, int]  # (trace, environment reset seed)
STATIC_COSTS: dict[tuple[str, int], float] = {}


def validation_entries() -> list[Entry]:
    """The 21 validation traces with reset seeds ``500_000_000 + i``."""
    return [(trace, seeds.validation_reset_seed(i)) for i, (trace, _) in enumerate(validation_suite())]


def episode_cost(controller: BaseController, trace: WorkloadTrace, reset_seed: int) -> tuple[float, dict]:
    manifest = run_episode(controller, trace, seed=reset_seed)
    metrics = manifest["metrics"]
    if metrics["shield_fallback_count"] != 0:
        raise RuntimeError(f"{controller.name} on {trace.name}: shield fallbacks make the evaluation invalid")
    return -metrics["total_reward"], metrics


def static_costs(entries: Sequence[Entry]) -> list[float]:
    """``C_static`` per trace, computed once per process."""
    costs = []
    for trace, reset_seed in entries:
        key = (trace.sha256, int(reset_seed))
        if key not in STATIC_COSTS:
            STATIC_COSTS[key] = episode_cost(StaticBaseline(), trace, reset_seed)[0]
        costs.append(STATIC_COSTS[key])
    return costs


def validate(controller: BaseController, entries: Sequence[Entry], static: Optional[Sequence[float]] = None) -> dict:
    static = static_costs(entries) if static is None else list(static)
    rows = []
    for (trace, reset_seed), static_cost in zip(entries, static, strict=True):
        cost, metrics = episode_cost(controller, trace, reset_seed)
        rows.append({"name": trace.name, "sha256": trace.sha256, "reset_seed": int(reset_seed), "cost": cost,
                     "static_cost": static_cost, "log_cost_ratio": math.log(cost / static_cost),
                     "total_reward": metrics["total_reward"],
                     "overrides": metrics["shield_arbitration_override_count"],
                     "scaling_events": metrics["total_scaling_events"]})
    return {"score": sum(row["log_cost_ratio"] for row in rows) / len(rows),
            "mean_total_reward": sum(row["total_reward"] for row in rows) / len(rows),
            "episodes": len(rows), "traces": rows}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validation score of a saved checkpoint (SPEC_03 Section 4.2).")
    parser.add_argument("checkpoint", help="path to a .pt checkpoint with its .json sidecar")
    args = parser.parse_args(argv)
    from rl.controllers import RLController  # torch is imported only when a checkpoint is evaluated

    result = validate(RLController.from_checkpoint(args.checkpoint), validation_entries())
    print(json.dumps({"score": result["score"], "mean_total_reward": result["mean_total_reward"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
