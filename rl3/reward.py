"""F2, the endpoint-aligned training reward (SPEC_04 Section 3.2), and its static-cost cache (S3-07).

``r~_k = r_k / (C_static,w / 360)``: training only. ``C_static,w`` is frozen ``StaticBaseline``
through frozen ``run_episode`` on the same trace; physics ignores the reset seed.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from rl.collector import RolloutBuffer
from rl.evaluate import episode_cost
from rl3.settings import EPISODE_STEPS
from rl3.workloads import require_open_trace
from sim.baselines import StaticBaseline
from sim.workloads import WorkloadTrace

REPLAY_RESET_SEED = 0


def static_cost(trace: WorkloadTrace) -> float:
    """A fresh replay: ``-total_reward`` of ``StaticBaseline`` on ``trace``."""
    require_open_trace(trace)
    return episode_cost(StaticBaseline(), trace, REPLAY_RESET_SEED)[0]


class StaticCostCache:
    """``C_static`` by trace SHA-256. One JSON file per campaign, written atomically.

    An entry is reused only under its own trace SHA-256; anything missing is replayed fresh.
    Sealed and Stage 2 held-out traces are refused (AT3-SEAL-3).
    """

    def __init__(self, path: Optional[Any] = None) -> None:
        self.path = None if path is None else Path(path)
        self.entries: dict[str, float] = {}
        self.computed = 0
        if self.path is not None and self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.entries = {str(k): float(v) for k, v in data["entries"].items()}

    def cost(self, trace: WorkloadTrace) -> float:
        require_open_trace(trace)
        if trace.sha256 not in self.entries:
            self.entries[trace.sha256] = static_cost(trace)
            self.computed += 1
        return self.entries[trace.sha256]

    def costs(self, traces: Sequence[WorkloadTrace]) -> list[float]:
        return [self.cost(trace) for trace in traces]

    def save(self) -> Path:
        if self.path is None:
            raise ValueError("this cache has no file")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"entries": dict(sorted(self.entries.items()))}, indent=1, sort_keys=True) + "\n"
        handle, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, self.path)
        return self.path


def scale_rewards(buffer: RolloutBuffer, static_costs: Sequence[float]) -> RolloutBuffer:
    """A copy of ``buffer`` whose reward column ``e`` is divided by ``static_costs[e] / 360``."""
    costs = np.asarray(static_costs, dtype=np.float64)
    if costs.shape != (buffer.envs,) or not np.all(np.isfinite(costs)) or np.any(costs <= 0):
        raise ValueError(f"need one positive finite static cost per environment, got {static_costs!r}")
    return dataclasses.replace(buffer, reward=buffer.reward / (costs / EPISODE_STEPS)[None, :])


def precompute(scheme_name: str, training_seeds: Sequence[int], episodes: int, path: Any) -> dict:
    """Fill the campaign cache for every episode of ``training_seeds`` before the runs start."""
    from rl3 import workloads
    scheme = workloads.SCHEMES[scheme_name]
    cache = StaticCostCache(path)
    for seed in training_seeds:
        for e in range(episodes):
            cache.cost(workloads.training_episode(scheme, int(seed), e)[0])
    cache.save()
    return {"entries": len(cache.entries), "computed": cache.computed, "path": str(cache.path)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Precompute the F2 static-cost cache of a campaign.")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--path", required=True)
    parser.add_argument("--scheme", default="STAGE3", choices=("STAGE3",))
    args = parser.parse_args(argv)
    from rl.train import require_outside_repo
    print(json.dumps(precompute(args.scheme, args.seeds, args.episodes, require_outside_repo(args.path))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
