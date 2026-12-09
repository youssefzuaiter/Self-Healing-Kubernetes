"""Stage 3 seed ranges (SPEC_04 Section 4.1), disjoint from each other and from SPEC_03 Section 4.4."""
from __future__ import annotations

from typing import Any

import numpy as np

from rl.seeds import check_int

RANGES: dict[str, tuple[int, int]] = {
    "training_screening": (13_000, 13_999),
    "training_final": (14_000, 14_999),
    "training_test": (15_000, 15_999),
    "workload_training": (120_000_000, 139_999_999),
    "reset_training": (420_000_000, 439_999_999),
    "workload_sealed": (800_000_000, 800_000_999),
    "bootstrap": (600_000_001, 600_000_001),
    "power": (610_000_000, 610_000_000),
    "workload_test": (710_000_000, 710_499_999),
    "reset_test": (710_500_000, 710_999_999),
}
SEALED_RESET_SEED = 0  # also the continuity runs, matching the frozen baseline runs
EPISODES_PER_SEED = 10_000
TEST_EPISODES_PER_SEED = 500
SEALED_COUNT = 28


def in_range(name: str, value: int) -> bool:
    low, high = RANGES[name]
    return low <= value <= high


def run_kind(training_seed: Any) -> str:
    seed = check_int("training_seed", training_seed)
    for kind in ("screening", "final", "test"):
        if in_range(f"training_{kind}", seed):
            return kind
    raise ValueError(f"training seed {seed} is outside the Stage 3 screening, final and test ranges")


def episode_offset(training_seed: int, episode: Any) -> int:
    """Final ``(s - 14_000) * 10_000 + e``; screening ``10_000_000 + (s - 13_000) * 10_000 + e``;
    test ``(s - 15_000) * 500 + e``."""
    kind, e = run_kind(training_seed), check_int("episode", episode)
    limit = TEST_EPISODES_PER_SEED if kind == "test" else EPISODES_PER_SEED
    if not 0 <= e < limit:
        raise ValueError(f"episode index {e} must be in [0, {limit}) for {kind} seeds")
    if kind == "final":
        return (training_seed - 14_000) * EPISODES_PER_SEED + e
    if kind == "screening":
        return 10_000_000 + (training_seed - 13_000) * EPISODES_PER_SEED + e
    return (training_seed - 15_000) * TEST_EPISODES_PER_SEED + e


def training_workload_seed(training_seed: int, episode: int) -> int:
    base = RANGES["workload_test" if run_kind(training_seed) == "test" else "workload_training"][0]
    return base + episode_offset(training_seed, episode)


def training_reset_seed(training_seed: int, episode: int) -> int:
    base = RANGES["reset_test" if run_kind(training_seed) == "test" else "reset_training"][0]
    return base + episode_offset(training_seed, episode)


def require_not_sealed(workload_seed: Any) -> int:
    """Training, validation and diagnostic paths refuse every sealed workload seed (AT3-SEED-1)."""
    seed = check_int("workload_seed", workload_seed)
    if in_range("workload_sealed", seed):
        raise ValueError(f"workload seed {seed} is in the sealed range; only the sealed evaluation may use it")
    return seed


def sealed_workload_seed(index: int) -> int:
    if not 0 <= check_int("index", index) < SEALED_COUNT:
        raise ValueError(f"sealed index must be in [0, {SEALED_COUNT})")
    return RANGES["workload_sealed"][0] + index


def training_streams(training_seed: int) -> tuple[np.random.SeedSequence, ...]:
    """Initialization, action sampling and minibatch order, as SPEC_03 Section 5.2 derives them."""
    run_kind(training_seed)
    return tuple(np.random.SeedSequence(int(training_seed)).spawn(3))
