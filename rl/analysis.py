"""Held-out analysis (SPEC_03 Sections 1.2, 1.10, 5.3 and 5.4, RL-33, RL-34).

    python -B -m rl.analysis --heldout-dir DIR --out FILE

The unit is the training seed: ``n`` is the number of seeds, never seeds × workloads. Per
model and seed, the endpoint on the canonical suite is ``S = mean_w ln(C_w / C_static,w)``.

- **Primary family, exactly two contrasts:** ``D^msg = S_M3 − S_M3-self-loop`` and
  ``D^rec = S_M4 − S_M3``, two-sided paired t-tests, Holm over these two p-values and
  nothing else, with unadjusted 95% t-intervals, the exact sign-flip test and bootstrap
  intervals.
- **Everything else is descriptive:** the four secondary contrasts of claim 3 as intervals
  only, the claim-4 baseline table, the generalization suite, the last finite checkpoints,
  ``TRUNC-BOOT`` and ``GAMMA-1`` (never mixed into primary results), `CONST-QUOTA`, and the
  Section 5.4 metrics.

Nothing here states that one model beats another. Stage 2 is exploratory.
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Optional, Sequence

from rl import stats
from rl.final import FINAL_MODELS, FINAL_SEEDS, GAMMA_1_SEEDS, TRUNC_BOOT_MODELS
from rl.settings import PRIMARY_MODELS, SPEC_VERSION

CANONICAL, GENERALIZATION = "CANON-", "GEN-"
PRIMARY = (("D_msg", "m3_gatv2_w8", "m3_gatv2_w8_selfloop"), ("D_rec", "m4_gatv2_gru", "m3_gatv2_w8"))
SECONDARY = (("M3 vs M3-complete", "m3_gatv2_w8", "m3_gatv2_w8_complete"),
             ("M3-self-loop vs M2", "m3_gatv2_w8_selfloop", "m2_mlp_w8"),
             ("M2 vs M3", "m2_mlp_w8", "m3_gatv2_w8"), ("M1 vs M2", "m1_mlp_w1", "m2_mlp_w8"))
BASELINES = ("static", "sim_hpa", "tuned_reactive_threshold")
METRIC_PATHS = ("total_reward", "weighted_cost_sums.slo_violation", "weighted_cost_sums.failure_cost",
                "weighted_cost_sums.resource_cost", "weighted_cost_sums.scaling_cost",
                "weighted_cost_sums.total_cost", "substep_latency_proxy_ms.p95", "substep_latency_proxy_ms.p99",
                "substep_latency_proxy_ms.max", "slo_violation_substeps", "mean_e2e_failure_proxy",
                "total_pod_seconds", "total_scaling_events", "shield_arbitration_override_count",
                "shield_fallback_count")


def suite_ids(rows: Sequence[dict], prefix: str) -> list[str]:
    ids = sorted({row["trace_id"] for row in rows if row["trace_id"].startswith(prefix)})
    if not ids:
        raise ValueError(f"no trace with prefix {prefix!r}")
    return ids


def static_costs(rows: Sequence[dict]) -> dict[str, float]:
    return {row["trace_id"]: row["cost"] for row in rows if row.get("baseline") == "static"}


def learned_endpoints(rows: Sequence[dict], prefix: str, variant: str = "primary",
                      role: str = "selected") -> dict[str, dict[int, float]]:
    """``S[model][seed]`` over every trace of the suite; a missing episode is an error, never skipped."""
    ids, static = suite_ids(rows, prefix), static_costs(rows)
    costs: dict[tuple[str, int], dict[str, float]] = {}
    for row in rows:
        if row.get("variant") == variant and row.get("role") == role and row["trace_id"] in ids:
            costs.setdefault((row["model_id"], row["training_seed"]), {})[row["trace_id"]] = row["cost"]
    endpoints: dict[str, dict[int, float]] = {}
    for (model_id, seed), by_trace in costs.items():
        if set(by_trace) != set(ids):
            raise ValueError(f"{model_id} seed {seed} ({variant}, {role}) is missing episodes of {prefix}")
        endpoints.setdefault(model_id, {})[seed] = stats.log_cost_ratio_score([by_trace[w] for w in ids],
                                                                               [static[w] for w in ids])
    return endpoints


def baseline_endpoints(rows: Sequence[dict], prefix: str) -> dict[str, float]:
    ids, static = suite_ids(rows, prefix), static_costs(rows)
    result = {}
    for name in BASELINES:
        by_trace = {row["trace_id"]: row["cost"] for row in rows if row.get("baseline") == name}
        result[name] = stats.log_cost_ratio_score([by_trace[w] for w in ids], [static[w] for w in ids])
    return result


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def contrast(label: str, a: str, b: str, endpoints: dict[str, dict[int, float]], seeds: Sequence[int],
             primary: bool = False) -> tuple[dict, float]:
    """Per-seed paired differences ``S_a − S_b``; ``n`` is the number of seeds."""
    d = [endpoints[a][s] - endpoints[b][s] for s in seeds]
    if len(d) != len(seeds):
        raise ValueError(f"{label}: n must be the number of seeds (Section 5.3), got {len(d)} values")
    test = stats.paired_t_test(d)
    row = {"contrast": label, "a": a, "b": b, "n": test["n"], "mean": test["mean"], "sd": test["sd"],
           "ci95": list(test["ci95"]), "bootstrap_ci95": list(stats.bootstrap_ci(d)),
           "per_seed": {str(s): value for s, value in zip(seeds, d)}}
    if primary:
        row.update(t=test["t"], df=test["df"], p=test["p"], sign_flip_p=stats.sign_flip_test(d))
    return row, test["p"]


def per_model_table(endpoints: dict[str, dict[int, float]], seeds: Sequence[int]) -> dict:
    return {model_id: {"per_seed": {str(s): by_seed[s] for s in seeds if s in by_seed},
                       "mean": sum(by_seed[s] for s in seeds if s in by_seed) / max(1, sum(s in by_seed for s in seeds))}
            for model_id, by_seed in sorted(endpoints.items())}


def metric(metrics: dict, path: str) -> Any:
    value: Any = metrics
    for key in path.split("."):
        value = value[key]
    return value


def analyze(rows: Sequence[dict], const_quota: Sequence[dict] = (), seeds: Sequence[int] = FINAL_SEEDS,
            gamma_seeds: Sequence[int] = GAMMA_1_SEEDS) -> dict:
    seeds, gamma_seeds = list(seeds), list(gamma_seeds)
    S = learned_endpoints(rows, CANONICAL)

    primary, primary_p = [], []
    for label, a, b in PRIMARY:
        row, p = contrast(label, a, b, S, seeds, primary=True)
        primary.append(row)
        primary_p.append(p)
    secondary, secondary_p = [], []
    for label, a, b in SECONDARY:
        row, p = contrast(label, a, b, S, seeds)
        secondary.append(row)
        secondary_p.append(p)  # kept out of every output: claim 3 is intervals only
    adjusted = holm_adjust(primary_p)
    reject = stats.holm_two(*primary_p)["reject"]
    for row, adj, rej in zip(primary, adjusted, reject):
        row.update(holm_adjusted_p=adj, holm_reject=rej)

    base = baseline_endpoints(rows, CANONICAL)
    claim4 = []
    for model_id in FINAL_MODELS:
        for name in BASELINES:
            interval = stats.one_sample_t_interval([S[model_id][s] - base[name] for s in seeds])
            claim4.append({"model": model_id, "baseline": name, "n": interval["n"], "mean": interval["mean"],
                           "ci95": list(interval["ci95"])})

    result = {
        "spec_version": SPEC_VERSION, "unit": "training seed", "n": len(seeds), "seeds": seeds,
        "exploratory": True, "canonical_trace_ids": suite_ids(rows, CANONICAL),
        "endpoints_canonical": per_model_table(S, seeds), "baseline_endpoints_canonical": base,
        "primary_family": primary, "secondary_contrasts": secondary, "baseline_comparison": claim4,
        "endpoints_generalization": per_model_table(learned_endpoints(rows, GENERALIZATION), seeds),
        "baseline_endpoints_generalization": baseline_endpoints(rows, GENERALIZATION),
        "last_finite_canonical": per_model_table(learned_endpoints(rows, CANONICAL, role="last_finite"), seeds),
    }
    tb = learned_endpoints(rows, CANONICAL, variant="trunc_boot")
    if tb:
        result["trunc_boot"] = {
            "never_mixed_into_primary_results": True, "endpoints": per_model_table(tb, seeds),
            "D_rec_trunc_boot": contrast("D_rec under TRUNC-BOOT", "m4_gatv2_gru", "m3_gatv2_w8", tb, seeds)[0],
            "minus_primary": [{**contrast(f"{m} TRUNC-BOOT minus primary", "tb", "primary",
                                          {"tb": tb[m], "primary": S[m]}, seeds)[0], "model": m}
                              for m in TRUNC_BOOT_MODELS]}
    g1 = learned_endpoints(rows, CANONICAL, variant="gamma_1")
    if g1:
        result["gamma_1"] = {
            "never_mixed_into_primary_results": True, "endpoints": per_model_table(g1, gamma_seeds),
            "minus_primary": [{**contrast(f"{m} GAMMA-1 minus primary", "g1", "primary",
                                          {"g1": g1[m], "primary": S[m]}, gamma_seeds)[0], "model": m}
                              for m in PRIMARY_MODELS]}
    result["const_quota"] = [{key: entry[key] for key in entry if key != "rows"} for entry in const_quota]
    result["metrics"] = [{"controller": row["controller"], "trace_id": row["trace_id"],
                          **{path: metric(row["metrics"], path) for path in METRIC_PATHS}}
                         for row in rows if "metrics" in row]
    result["invalid_episodes"] = [(row["controller"], row["trace_id"]) for row in rows
                                  if row.get("metrics") and metric(row["metrics"], "shield_fallback_count") != 0]
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    from pathlib import Path

    from rl import checkpoint
    from rl.heldout import RESULTS_FILE
    from rl.train import require_outside_repo

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heldout-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    heldout = json.loads((Path(args.heldout_dir) / RESULTS_FILE).read_text(encoding="utf-8"))
    result = analyze(heldout["rows"], heldout["const_quota"])
    checkpoint.write_json_new(require_outside_repo(args.out), result)
    print(json.dumps({row["contrast"]: {"mean": row["mean"], "holm_adjusted_p": row["holm_adjusted_p"]}
                      for row in result["primary_family"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
