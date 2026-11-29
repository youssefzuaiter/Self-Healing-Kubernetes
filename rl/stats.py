"""Statistics of SPEC_03 Section 5.3, in NumPy and the standard library only.

The unit is the training seed. Primary family: exactly ``D^msg`` and ``D^rec``, two-sided
paired t-tests with Holm correction. Everything else is descriptive. The Stage 2 campaign
is exploratory: nothing here establishes power.
"""
from __future__ import annotations

import itertools
import math
from typing import Sequence

import numpy as np

from rl.seeds import BOOTSTRAP_SEED

ALPHA = 0.05
BOOTSTRAP_RESAMPLES = 10_000
COLLAPSE_LOG_RATIO = math.log(1.5)
COLLAPSE_ENTROPY = 0.05
COLLAPSE_ITERATIONS = 20


def log_cost_ratio_score(costs: Sequence[float], static_costs: Sequence[float]) -> float:
    """``S = mean_w ln(C_w / C_static,w)``; costs are ``-total_reward > 0``."""
    pairs = list(zip(costs, static_costs, strict=True))
    if not pairs or any(c <= 0 or s <= 0 for c, s in pairs):
        raise ValueError("costs must be positive and non-empty")
    return sum(math.log(c / s) for c, s in pairs) / len(pairs)


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    tiny, eps = 1e-300, 1e-15
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        step = d * c
        h *= step
        if abs(step - 1.0) < eps:
            return h
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must be in [0, 1]")
    if x in (0.0, 1.0):
        return x
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: int) -> float:
    """Exact two-sided p-value of Student's t with ``df`` degrees of freedom."""
    if df < 1:
        raise ValueError("df must be >= 1")
    if math.isinf(t):
        return 0.0
    return regularized_incomplete_beta(df / 2.0, 0.5, df / (df + t * t))


def t_quantile(probability: float, df: int) -> float:
    """``q`` with ``P(T <= q) = probability``, for ``probability`` in (0.5, 1), by bisection."""
    if not 0.5 < probability < 1.0:
        raise ValueError("probability must be in (0.5, 1)")
    target = 2.0 * (1.0 - probability)  # two-sided tail
    low, high = 0.0, 1.0
    while t_two_sided_p(high, df) > target:
        high *= 2.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if t_two_sided_p(middle, df) > target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def paired_t_test(differences: Sequence[float]) -> dict:
    """Two-sided paired t-test of per-seed differences, with the unadjusted 95% interval."""
    d = np.asarray(differences, dtype=np.float64)
    n = d.size
    if n < 2:
        raise ValueError("a paired t-test needs at least 2 seeds")
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t = math.copysign(math.inf, mean) if se == 0.0 and mean != 0.0 else (0.0 if se == 0.0 else mean / se)
    half = t_quantile(0.975, n - 1) * se
    return {"n": n, "mean": mean, "sd": sd, "t": t, "df": n - 1, "p": t_two_sided_p(t, n - 1),
            "ci95": (mean - half, mean + half), "values": d.tolist()}


def holm_two(p_first: float, p_second: float, alpha: float = ALPHA) -> dict:
    """Holm over exactly two p-values: reject the smaller at alpha/2, then the larger at alpha."""
    ordered = sorted([(p_first, 0), (p_second, 1)])
    (p1, i1), (p2, i2) = ordered
    adjusted = [0.0, 0.0]
    adjusted[i1] = min(1.0, 2.0 * p1)
    adjusted[i2] = max(adjusted[i1], p2)
    reject = [False, False]
    if p1 <= alpha / 2.0:
        reject[i1] = True
        reject[i2] = p2 <= alpha
    return {"adjusted": tuple(adjusted), "reject": tuple(reject)}


def sign_flip_test(differences: Sequence[float]) -> float:
    """Exact two-sided sign-flip permutation p-value of the mean difference."""
    d = np.asarray(differences, dtype=np.float64)
    observed = abs(d.mean())
    extreme = sum(abs(np.dot(signs, d)) / d.size >= observed - 1e-15
                  for signs in itertools.product((-1.0, 1.0), repeat=d.size))
    return extreme / 2 ** d.size


def bootstrap_ci(differences: Sequence[float], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                 level: float = 0.95) -> tuple[float, float]:
    """Paired percentile bootstrap interval of the mean over seeds."""
    d = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(resamples, d.size))].mean(axis=1)
    tail = (1.0 - level) / 2.0
    return float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail))


def one_sample_t_interval(differences: Sequence[float]) -> dict:
    """Baseline comparison: one-sample 95% t-interval of per-seed differences."""
    result = paired_t_test(differences)
    return {"n": result["n"], "mean": result["mean"], "ci95": result["ci95"]}


def run_status(numerical_failure: bool, final_score: float | None, entropies: Sequence[float]) -> str:
    """Section 5.5 labels. Labels never exclude a run."""
    if numerical_failure:
        return "numerical_failure"
    streak = longest = 0
    for entropy in entropies:
        streak = streak + 1 if entropy < COLLAPSE_ENTROPY else 0
        longest = max(longest, streak)
    if (final_score is not None and final_score > COLLAPSE_LOG_RATIO) or longest >= COLLAPSE_ITERATIONS:
        return "collapsed"
    return "completed"
