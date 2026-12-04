"""The Gate 3B power calculation and N rule (SPEC_04 Section 5.5, S3-14).

Each power value is a Monte Carlo estimate from its own generator seeded 610_000_000, so
the value for one N does not depend on which other N were evaluated.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from rl.stats import t_quantile
from rl3.settings import ALPHA_ONE_SIDED, MARGIN, N_CANDIDATES, POWER_REPLICATES, POWER_SEED, POWER_TARGET
from rl3.settings import SIGMA_FLOOR


def power(n: int, sigma: float, true_difference: float = 0.0, margin: float = MARGIN,
          alpha: float = ALPHA_ONE_SIDED, replicates: int = POWER_REPLICATES, seed: int = POWER_SEED) -> float:
    """Fraction of replicates in which the one-sided test of Section 6.3 rejects ``mean d >= margin``."""
    if n < 2 or sigma <= 0:
        raise ValueError("power needs n >= 2 and sigma > 0")
    d = np.random.default_rng(seed).normal(true_difference, sigma, size=(replicates, n))
    t = (d.mean(axis=1) - margin) / (d.std(axis=1, ddof=1) / math.sqrt(n))
    return float(np.mean(t <= -t_quantile(1.0 - alpha, n - 1)))


def sigma_plan(scores: Sequence[float]) -> float:
    """``max(SD of the primary pair's three scores, 0.06)``."""
    return max(float(np.std(np.asarray(scores, dtype=np.float64), ddof=1)), SIGMA_FLOOR)


def choose_n(sigma: float, candidates: Sequence[int] = N_CANDIDATES) -> dict:
    """The smallest candidate N with step-1 power >= 0.80, or ``None``."""
    values = {int(n): power(int(n), sigma) for n in candidates}
    n = next((candidate for candidate in sorted(values) if values[candidate] >= POWER_TARGET), None)
    return {"n": n, "power": values}


def plan(scores: Sequence[float]) -> dict:
    sigma = sigma_plan(scores)
    chosen = choose_n(sigma)
    step2 = {n: power(n, sigma, true_difference=-MARGIN, margin=0.0) for n in chosen["power"]}
    return {"scores": [float(s) for s in scores], "sd": float(np.std(np.asarray(scores, dtype=np.float64), ddof=1)),
            "sigma_floor": SIGMA_FLOOR, "sigma_plan": sigma, "n": chosen["n"], "step1_power": chosen["power"],
            "step2_power": step2, "target": POWER_TARGET, "alpha_one_sided": ALPHA_ONE_SIDED, "margin": MARGIN,
            "replicates": POWER_REPLICATES, "seed": POWER_SEED,
            "stop": chosen["n"] is None}
