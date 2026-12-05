"""Shared fixtures for the Stage 3 acceptance tests (SPEC_04 Section 8).

Traces and resets use the Stage 3 test range 710_000_000+, training seeds 15_000+.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_SEED = 15_000


@lru_cache(maxsize=None)
def range_trace(index: int):
    """Test-range trace ``index``, regime ``index mod 7``, drawn like a Stage 3 training trace."""
    from rl3 import workloads
    return workloads.training_episode(workloads.STAGE3, TEST_SEED, index)[0]


def range_traces(count: int, start: int = 0) -> list:
    return [range_trace(start + i) for i in range(count)]


def range_resets(count: int, start: int = 0) -> list[int]:
    from rl3 import seeds
    return [seeds.RANGES["reset_test"][0] + start + i for i in range(count)]


def generator(seed: int = TEST_SEED):
    """The initialization generator of training seed ``seed`` (Stage 3 test range)."""
    from rl.seeds import torch_generator
    from rl3 import seeds
    return torch_generator(seeds.training_streams(seed)[0])


def rollout(agent, count: int = 2, start: int = 0, action_seed: int = 1):
    import torch
    from rl.collector import collect_rollout
    from rl.settings import PPOSettings
    return collect_rollout(agent, range_traces(count, start), range_resets(count, start),
                           list(range(count)), torch.Generator().manual_seed(action_seed), PPOSettings(n_envs=count))


def policy_logits(agent, buffer):
    """Logits for every stored observation of ``buffer``, ``[T, E, 4, 4]``."""
    import torch
    from rl.models import build_windows
    obs = torch.from_numpy(buffer.obs)
    with torch.inference_mode():
        if agent.recurrent:
            logits, _ = agent.actor.sequence(obs, agent.zero_state(obs.shape[1]))
            return logits
        steps, envs = buffer.obs.shape[:2]
        windows = torch.from_numpy(build_windows(buffer.obs, agent.window))
        flat = windows.reshape(steps * envs, agent.window, *buffer.obs.shape[2:])
        return agent.actor(flat).reshape(steps, envs, 4, 4)


# A fake finished run (files and hashes only, no training), for launcher and selection tests.
def write_run(runs_root: Path, spec, tamper: bool = False, finished: bool = True,
              **overrides) -> Path:
    """A finished run directory with real checkpoint files and hashes, as ``rl3.train`` leaves it."""
    from rl import checkpoint as checkpoint2
    from rl3 import settings
    run_dir = runs_root / spec.name
    run_dir.mkdir(parents=True)
    records = []
    for iteration in (0, spec.iterations):
        weights = run_dir / f"ckpt_it{iteration:04d}.pt"
        weights.write_bytes(f"weights {iteration}".encode())
        checkpoint2.sidecar_path(weights).write_text("{}", encoding="utf-8")
        records.append({"iteration": iteration, "weights": str(weights), "validation_score": 0.5,
                        "checkpoint_sha256": checkpoint2.file_sha256(weights)})
    if tamper:
        Path(records[-1]["weights"]).write_bytes(b"changed")
    if finished:
        summary = {"model_id": spec.model_id, "arm": spec.arm_id, "training_seed": spec.training_seed,
                   "scheme": "STAGE3", "spec_version": "SPEC_04 1.0.1", "config_id": settings.MODELS[spec.model_id],
                   "iterations_requested": spec.iterations, "iterations_completed": spec.iterations,
                   "status": "completed", "checkpoints": records, "selected_checkpoint": records[0],
                   **overrides}
        (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run_dir
