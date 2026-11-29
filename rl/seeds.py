"""Disjoint seed ranges and per-episode offsets (SPEC_03 Sections 4.4, 5.2 and 6.3).

The training seed is the only replication seed. ``np.random.SeedSequence(s).spawn(3)``
gives independent streams for initialization, action sampling and minibatch order.
"""
from __future__ import annotations

from typing import Any

import numpy as np

RANGES: dict[str, tuple[int, int]] = {
    "training_final": (10_000, 10_999),
    "training_tuning": (11_000, 11_999),
    "training_test": (12_000, 12_999),
    "workload_training": (100_000_000, 119_999_999),
    "workload_validation": (200_000_000, 200_000_999),
    "workload_heldout": (300_000_000, 300_000_999),
    "workload_heldout_canonical": (42, 42),
    "reset_training": (400_000_000, 419_999_999),
    "reset_validation": (500_000_000, 500_000_999),
    "reset_heldout": (0, 0),
    "bootstrap": (600_000_000, 600_000_000),
    "workload_test": (700_000_000, 700_499_999),
    "reset_test": (700_500_000, 700_999_999),
}
EPISODES_PER_SEED = 10_000  # final and tuning offsets (Section 4.4)
TEST_EPISODES_PER_SEED = 500  # tests and smoke runs split 700_000_000-700_999_999 in two
VALIDATION_EPISODES = 21
TUNING_SEEDS = (11_000, 11_001)
BOOTSTRAP_SEED = 600_000_000


def in_range(name: str, value: int) -> bool:
    low, high = RANGES[name]
    return low <= value <= high


def check_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int, got {value!r}")
    return int(value)


def run_kind(training_seed: int) -> str:
    seed = check_int("training_seed", training_seed)
    for kind in ("final", "tuning", "test"):
        if in_range(f"training_{kind}", seed):
            return kind
    raise ValueError(f"training seed {seed} is outside the final, tuning and test ranges")


def episode_offset(training_seed: int, episode: int) -> int:
    """Final ``(s - 10_000) * 10_000 + e``; tuning ``10_000_000 + (s - 11_000) * 10_000 + e``."""
    kind, e = run_kind(training_seed), check_int("episode", episode)
    limit = TEST_EPISODES_PER_SEED if kind == "test" else EPISODES_PER_SEED
    if not 0 <= e < limit:
        raise ValueError(f"episode index {e} must be in [0, {limit}) for {kind} seeds")
    if kind == "final":
        return (training_seed - 10_000) * EPISODES_PER_SEED + e
    if kind == "tuning":
        return 10_000_000 + (training_seed - 11_000) * EPISODES_PER_SEED + e
    return (training_seed - 12_000) * TEST_EPISODES_PER_SEED + e


def training_workload_seed(training_seed: int, episode: int) -> int:
    offset = episode_offset(training_seed, episode)
    base = 700_000_000 if run_kind(training_seed) == "test" else 100_000_000
    return base + offset


def training_reset_seed(training_seed: int, episode: int) -> int:
    offset = episode_offset(training_seed, episode)
    base = 700_500_000 if run_kind(training_seed) == "test" else 400_000_000
    return base + offset


def validation_workload_seed(index: int) -> int:
    if not 0 <= index < VALIDATION_EPISODES:
        raise ValueError(f"validation index must be in [0, {VALIDATION_EPISODES})")
    return 200_000_000 + index


def validation_reset_seed(index: int) -> int:
    if not 0 <= index < VALIDATION_EPISODES:
        raise ValueError(f"validation index must be in [0, {VALIDATION_EPISODES})")
    return 500_000_000 + index


def training_streams(training_seed: int) -> tuple[np.random.SeedSequence, ...]:
    """Initialization, action sampling and minibatch order, in that order."""
    run_kind(training_seed)
    return tuple(np.random.SeedSequence(int(training_seed)).spawn(3))


def torch_generator(stream: np.random.SeedSequence):
    """A CPU ``torch.Generator`` seeded from 64 bits of ``stream``."""
    import torch

    low, high = (int(word) for word in stream.generate_state(2, dtype=np.uint32))
    return torch.Generator(device="cpu").manual_seed((high << 32) | low)
