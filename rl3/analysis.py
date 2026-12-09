"""Gate 3C analysis (SPEC_04 Sections 6.3 to 6.5): the primary test, secondary intervals and guards.

Input is a list of rows, one per controller and trace, built from the sealed-evaluation
manifests (``row_from_manifest``). ``role`` is ``static``, ``baseline``, ``reference``,
``primary`` (selected checkpoints of the primary pair), ``primary_last``, ``other``,
``stage2`` or ``continuity``. The unit is the training seed: n = N, never seeds x traces.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from rl import stats
from rl3.settings import ALPHA_ONE_SIDED, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, G1_MAX_RATIO
from rl3.settings import G2_MAX_MEDIAN_OVERRIDES, G4_MAX_FAMILY_GAP, MARGIN

BASELINES = ("sim_hpa", "tuned_reactive_threshold")


def row_from_manifest(manifest: Mapping[str, Any], meta: Mapping[str, Any], trace_id: str, family: str) -> dict:
    metrics = manifest["metrics"]
    weighted = metrics["weighted_cost_sums"]
    return {**meta, "controller": manifest["controller"]["name"], "trace_id": trace_id,
            "trace_sha256": manifest["workload"]["sha256"], "family": family, "cost": -metrics["total_reward"],
            "slo_failure": weighted["slo_violation"] + weighted["failure_cost"],
            "overrides": metrics["shield_arbitration_override_count"],
            "fallbacks": metrics["shield_fallback_count"], "valid": metrics["shield_fallback_count"] == 0}


# ------------------------------------------------------------------------- scores
def static_cost_by_trace(rows: Sequence[Mapping]) -> dict[str, float]:
    return {row["trace_sha256"]: float(row["cost"]) for row in rows if row["role"] == "static"}


def log_ratios(rows: Sequence[Mapping], role: str) -> dict[str, dict[str, float]]:
    """Per controller of ``role``: trace SHA-256 -> ``ln(C / C_static)`` on the same trace."""
    static = static_cost_by_trace(rows)
    table: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        if row["role"] == role:
            if row["cost"] <= 0 or static[row["trace_sha256"]] <= 0:
                raise ValueError("costs must be positive")
            table[row["controller"]][row["trace_sha256"]] = math.log(row["cost"] / static[row["trace_sha256"]])
    for controller, ratios in table.items():
        if set(ratios) != set(static):
            raise ValueError(f"{controller} was not evaluated on exactly the suite's traces")
    return dict(table)


def seed_scores(rows: Sequence[Mapping], role: str) -> dict[int, float]:
    """``S_s = mean_w ln(C_s,w / C_static,w)`` per training seed of ``role``."""
    seed_of = {row["controller"]: int(row["training_seed"]) for row in rows if row["role"] == role}
    if len(set(seed_of.values())) != len(seed_of):
        raise ValueError(f"role {role} has two controllers for one training seed")
    return {seed_of[c]: float(np.mean(list(r.values()))) for c, r in log_ratios(rows, role).items()}


def baseline_scores(rows: Sequence[Mapping]) -> dict[str, float]:
    ratios = log_ratios(rows, "baseline")
    if set(ratios) != set(BASELINES):
        raise ValueError(f"need exactly the baselines {BASELINES}")
    return {b: float(np.mean(list(ratios[b].values()))) for b in BASELINES}


# ---------------------------------------------------------------- primary test
def one_sided_p(t: float, df: float) -> float:
    """``P(T <= t)`` for Student's t with ``df`` degrees of freedom."""
    if math.isinf(t):
        return 0.0 if t < 0 else 1.0
    two_sided = stats.t_two_sided_p(t, df)
    return two_sided / 2.0 if t <= 0 else 1.0 - two_sided / 2.0


def margin_test(differences: Sequence[float], margin: float, alpha: float = ALPHA_ONE_SIDED) -> dict:
    """One-sided one-sample t-test of ``H0: mean d >= margin``, with the two-sided 95% interval."""
    d = np.asarray(differences, dtype=np.float64)
    n = int(d.size)
    if n < 2:
        raise ValueError("the test needs at least 2 seeds")
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    shifted = mean - margin
    t = math.copysign(math.inf, shifted) if se == 0.0 and shifted != 0.0 else (0.0 if se == 0.0 else shifted / se)
    p = one_sided_p(t, n - 1)
    half = stats.t_quantile(1.0 - alpha, n - 1) * se
    return {"n": n, "df": n - 1, "margin": float(margin), "mean_d": mean, "sd": sd, "t": t, "p": p,
            "ci95": (mean - half, mean + half), "reject": p <= alpha, "values": d.tolist()}


def primary_test(seed_scores_: Mapping[int, float], baseline_scores_: Mapping[str, float], n: int) -> dict:
    """Section 6.3: step 1 (margin 0.05) must reject for both baselines; step 2 (margin 0) only after it."""
    if set(baseline_scores_) != set(BASELINES):
        raise ValueError(f"need exactly the baselines {BASELINES}")
    if len(seed_scores_) != n:
        raise ValueError(f"the primary test is fixed at N = {n} seeds, got {len(seed_scores_)}")
    seeds = sorted(seed_scores_)
    d = {b: [seed_scores_[s] - baseline_scores_[b] for s in seeds] for b in BASELINES}
    step1: dict[str, Any] = {b: margin_test(d[b], MARGIN) for b in BASELINES}
    step1["pass"] = all(step1[b]["reject"] for b in BASELINES)
    step2: Optional[dict[str, Any]] = None
    if step1["pass"]:
        step2 = {b: margin_test(d[b], 0.0) for b in BASELINES}
        step2["pass"] = all(step2[b]["reject"] for b in BASELINES)
    return {"n": n, "seeds": seeds, "seed_scores": [seed_scores_[s] for s in seeds],
            "baseline_scores": dict(baseline_scores_), "alpha_one_sided": ALPHA_ONE_SIDED, "step1": step1,
            "step2": step2}


# ---------------------------------------------------------------- secondary results
def one_sample_intervals(seed_scores_: Mapping[int, float], baseline_scores_: Mapping[str, float]) -> dict:
    out = {}
    for b in BASELINES:
        d = [seed_scores_[s] - baseline_scores_[b] for s in sorted(seed_scores_)]
        interval = stats.one_sample_t_interval(d)
        out[b] = {**interval, "bootstrap95": stats.bootstrap_ci(d, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)}
    return out


def paired_interval(a: Mapping[int, float], b: Mapping[int, float]) -> dict:
    """``a - b`` on the shared seeds: a paired 95% t-interval and a percentile bootstrap."""
    shared = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in shared]
    result = stats.paired_t_test(d)
    return {"n": result["n"], "seeds": shared, "mean": result["mean"], "ci95": result["ci95"],
            "bootstrap95": stats.bootstrap_ci(d, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED), "values": d}


def welch_interval(a: Sequence[float], b: Sequence[float]) -> dict:
    """``mean(a) - mean(b)`` for independent samples: Welch 95% interval."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.size < 2 or y.size < 2:
        raise ValueError("each sample needs at least 2 values")
    va, vb = float(x.var(ddof=1)) / x.size, float(y.var(ddof=1)) / y.size
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (x.size - 1) + vb ** 2 / (y.size - 1)) if se > 0 else float(x.size + y.size - 2)
    mean = float(x.mean() - y.mean())
    half = stats.t_quantile(0.975, df) * se
    return {"n_a": int(x.size), "n_b": int(y.size), "mean": mean, "df": df, "ci95": (mean - half, mean + half)}


def welch_bootstrap(a: Sequence[float], b: Sequence[float], resamples: int = BOOTSTRAP_RESAMPLES,
                    seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Percentile bootstrap of ``mean(a) - mean(b)``, each sample resampled on its own."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, (resamples, x.size))].mean(1) - y[rng.integers(0, y.size, (resamples, y.size))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def family_table(rows: Sequence[Mapping], role: str) -> dict[str, float]:
    """Per family: the mean over controllers (seeds) of each controller's mean log ratio in the family."""
    family_of = {row["trace_sha256"]: row["family"] for row in rows if row["role"] == "static"}
    per_family: dict[str, list[float]] = defaultdict(list)
    for ratios in log_ratios(rows, role).values():
        grouped: dict[str, list[float]] = defaultdict(list)
        for sha, value in ratios.items():
            grouped[family_of[sha]].append(value)
        for family, values in grouped.items():
            per_family[family].append(float(np.mean(values)))
    return {family: float(np.mean(values)) for family, values in sorted(per_family.items())}


def baseline_family_tables(rows: Sequence[Mapping]) -> dict[str, dict[str, float]]:
    return {b: family_table([r for r in rows if r["role"] != "baseline" or r["controller"] == b], "baseline")
            for b in BASELINES}


# ------------------------------------------------------------------------- guards
def guards(rows: Sequence[Mapping], role: str = "primary") -> dict:
    """Section 6.5, for the primary controller's selected checkpoints; reported, never tested."""
    primary = [row for row in rows if row["role"] == role]
    by_seed: dict[int, list[float]] = defaultdict(list)
    for row in primary:
        by_seed[int(row["training_seed"])].append(float(row["slo_failure"]))
    g1_primary = float(np.mean([np.mean(values) for values in by_seed.values()]))
    g1_baselines = {b: float(np.mean([row["slo_failure"] for row in rows
                                      if row["role"] == "baseline" and row["controller"] == b])) for b in BASELINES}
    bound = G1_MAX_RATIO * min(g1_baselines.values())
    overrides = [float(row["overrides"]) for row in primary]
    invalid = [(row["controller"], row["trace_id"]) for row in primary
               if row["fallbacks"] != 0 or not row["valid"]]
    ours = family_table(rows, role)
    theirs = baseline_family_tables(rows)
    families = {}
    for family, value in ours.items():
        best = min(theirs[b][family] for b in BASELINES)
        families[family] = {"primary": value, "baseline": best, "gap": value - best,
                            "pass": value - best <= G4_MAX_FAMILY_GAP}
    return {
        "G1": {"primary": g1_primary, "baselines": g1_baselines, "bound": bound, "pass": g1_primary <= bound},
        "G2": {"median": float(np.median(overrides)), "episodes": len(overrides),
               "pass": float(np.median(overrides)) <= G2_MAX_MEDIAN_OVERRIDES},
        "G3": {"invalid_episodes": invalid, "pass": not invalid},
        "G4": {"families": families, "failing_families": [f for f, v in families.items() if not v["pass"]],
               "pass": all(v["pass"] for v in families.values())},
    }


# ------------------------------------------------------------------------ report
def analyze(rows: Sequence[Mapping], n: int, stage2_seed_scores: Optional[Sequence[float]] = None) -> dict:
    """Everything of Sections 6.3 to 6.5 that the sealed rows support."""
    baselines = baseline_scores(rows)
    primary = seed_scores(rows, "primary")
    result = {"baseline_scores": baselines, "primary": primary_test(primary, baselines, n)}
    result["guards"] = guards(rows)
    result["stage4_entry"] = result["primary"]["step1"]["pass"] and all(g["pass"] for g in result["guards"].values())
    secondary: dict[str, Any] = {"family_table": {"primary": family_table(rows, "primary"),
                                                  **baseline_family_tables(rows)}}
    if any(row["role"] == "primary_last" for row in rows):
        secondary["primary_last_finite"] = one_sample_intervals(seed_scores(rows, "primary_last"), baselines)
    if any(row["role"] == "other" for row in rows):
        other = seed_scores(rows, "other")
        secondary["other_model"] = one_sample_intervals(other, baselines)
        secondary["primary_minus_other_shared_seeds"] = paired_interval(primary, other)
    if stage2_seed_scores is not None:
        values = list(primary.values())
        secondary["fix_minus_no_fix"] = {**welch_interval(values, stage2_seed_scores),
                                         "bootstrap95": welch_bootstrap(values, stage2_seed_scores)}
    result["secondary"] = secondary
    return result
