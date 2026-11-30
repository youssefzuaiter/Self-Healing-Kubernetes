"""Held-out analysis and evaluation guards (SPEC_03 Sections 4.3, 5.3, 5.4, RL-33, RL-34).

The analysis is checked on synthetic costs. No test asserts that one model beats another,
and no test runs a policy on a held-out trace: ``evaluate_suite`` gets test-range traces.
"""
from __future__ import annotations

import math
import random

import pytest

from rl import stats
from rl.analysis import (BASELINES, PRIMARY, SECONDARY, analyze, holm_adjust, learned_endpoints)
from rl.final import FINAL_MODELS, FINAL_SEEDS, GAMMA_1_SEEDS, TRUNC_BOOT_MODELS
from rl.heldout import evaluate_suite, require_test_open
from rl.settings import PRIMARY_MODELS
from rl.tests.helpers import smoke_traces

CANON = [f"CANON-{i}" for i in range(7)]
GEN = [f"GEN-{i:02d}" for i in range(1, 4)]


def cost(*keys) -> float:
    """A deterministic positive cost per key, so endpoints differ across models and seeds."""
    return 100.0 + (sum(map(ord, "|".join(map(str, keys)))) % 97)


def synthetic_rows() -> list[dict]:
    rows = []
    for trace_id in CANON + GEN:
        for name in BASELINES:
            rows.append({"controller": name, "baseline": name, "trace_id": trace_id, "cost": cost(name, trace_id)})
    groups = [("primary", FINAL_MODELS, FINAL_SEEDS), ("trunc_boot", TRUNC_BOOT_MODELS, FINAL_SEEDS),
              ("gamma_1", PRIMARY_MODELS, GAMMA_1_SEEDS)]
    for variant, models, seeds in groups:
        for model_id in models:
            for seed in seeds:
                for role in ("selected", "last_finite"):
                    for trace_id in CANON + GEN:
                        rows.append({"controller": f"rl_{model_id}_s{seed}_{variant}_{role}", "model_id": model_id,
                                     "variant": variant, "training_seed": seed, "role": role, "trace_id": trace_id,
                                     "cost": cost(model_id, seed, variant, role, trace_id)})
    return rows


@pytest.fixture(scope="module")
def result():
    return analyze(synthetic_rows())


def test_the_unit_is_the_seed_n_is_the_number_of_seeds(result):
    assert result["n"] == 10 and result["unit"] == "training seed"
    for row in result["primary_family"] + result["secondary_contrasts"]:
        assert row["n"] == len(FINAL_SEEDS) and sorted(row["per_seed"]) == [str(s) for s in FINAL_SEEDS]
    assert all(row["n"] == 10 for row in result["baseline_comparison"])


def test_endpoint_is_the_mean_log_cost_ratio_to_static_over_the_canonical_traces(result):
    S = learned_endpoints(synthetic_rows(), "CANON-")
    expected = sum(math.log(cost("m3_gatv2_w8", 10_003, "primary", "selected", w) / cost("static", w))
                   for w in CANON) / 7
    assert S["m3_gatv2_w8"][10_003] == pytest.approx(expected, rel=0, abs=1e-15)
    d = [S["m3_gatv2_w8"][s] - S["m3_gatv2_w8_selfloop"][s] for s in FINAL_SEEDS]
    msg = next(row for row in result["primary_family"] if row["contrast"] == "D_msg")
    assert msg["mean"] == pytest.approx(sum(d) / len(d), abs=1e-15)


def separated_rows() -> list[dict]:
    """Model 3 costs a near-constant fraction of Model 3-self-loop's, so ``D^msg`` has a tiny p-value
    and a Holm family of more than two p-values would change its adjusted value."""
    rows = synthetic_rows()
    for row in rows:
        if row.get("variant") == "primary" and row.get("role") == "selected" and row["trace_id"] in CANON:
            k = FINAL_SEEDS.index(row["training_seed"]) if row.get("training_seed") in FINAL_SEEDS else 0
            if row["model_id"] == "m3_gatv2_w8":
                row["cost"] = cost("base", row["trace_id"]) * 0.8 * (1.0 + 0.001 * k)
            elif row["model_id"] == "m3_gatv2_w8_selfloop":
                row["cost"] = cost("base", row["trace_id"])
    return rows


@pytest.mark.parametrize("rows", [synthetic_rows, separated_rows])
def test_holm_covers_exactly_the_two_primary_p_values(rows):
    result = analyze(rows())
    assert [row["contrast"] for row in result["primary_family"]] == [label for label, _, _ in PRIMARY]
    p = [row["p"] for row in result["primary_family"]]
    expected = stats.holm_two(*p)
    # Exact: both apply the same floating-point operations to the same two p-values.
    assert [row["holm_adjusted_p"] for row in result["primary_family"]] == list(expected["adjusted"])
    assert [row["holm_reject"] for row in result["primary_family"]] == list(expected["reject"])
    for row in result["primary_family"]:
        assert 0.0 <= row["sign_flip_p"] <= 1.0 and len(row["bootstrap_ci95"]) == 2


def test_secondary_contrasts_are_intervals_only(result):
    assert [row["contrast"] for row in result["secondary_contrasts"]] == [label for label, _, _ in SECONDARY]
    for row in result["secondary_contrasts"]:
        assert not {"p", "t", "holm_adjusted_p", "holm_reject", "sign_flip_p"} & set(row)
        assert len(row["ci95"]) == 2 and len(row["bootstrap_ci95"]) == 2


def test_holm_adjust_matches_holm_two_for_two_p_values():
    rng = random.Random(0)
    for _ in range(200):
        p = [rng.random(), rng.random()]
        assert holm_adjust(p) == list(stats.holm_two(*p)["adjusted"])


def test_baseline_table_secondary_analyses_and_last_finite_are_kept_apart(result):
    assert {(row["model"], row["baseline"]) for row in result["baseline_comparison"]} == \
        {(m, b) for m in FINAL_MODELS for b in BASELINES}
    assert result["baseline_endpoints_canonical"]["static"] == 0.0
    assert result["trunc_boot"]["never_mixed_into_primary_results"]
    assert sorted(result["trunc_boot"]["endpoints"]) == sorted(TRUNC_BOOT_MODELS)
    assert result["gamma_1"]["never_mixed_into_primary_results"]
    assert all(row["n"] == len(GAMMA_1_SEEDS) for row in result["gamma_1"]["minus_primary"])
    assert sorted(result["last_finite_canonical"]) == sorted(FINAL_MODELS)
    assert sorted(result["endpoints_generalization"]) == sorted(FINAL_MODELS)


def test_a_missing_episode_is_an_error_never_skipped():
    rows = [row for row in synthetic_rows()
            if not (row.get("model_id") == "m2_mlp_w8" and row.get("training_seed") == 10_004
                    and row["trace_id"] == "CANON-3" and row.get("role") == "selected")]
    with pytest.raises(ValueError):
        analyze(rows)


# ------------------------------------------------------------------------ held-out guards
def test_held_out_evaluation_refuses_without_a_committed_test_open_manifest():
    with pytest.raises(RuntimeError):
        require_test_open()


def test_evaluate_suite_runs_baselines_and_the_reference_once(tmp_path):
    suite = [(f"T{i}", trace) for i, trace in enumerate(smoke_traces(2))]
    results = evaluate_suite(suite, [], tmp_path / "out")
    assert sorted({row["controller"] for row in results["rows"]}) == sorted([*BASELINES, "const_quota_reference"])
    assert len(results["rows"]) == 8 and len(list((tmp_path / "out" / "manifests").iterdir())) == 8
    assert results["invalid_episodes"] == []
    (reference,) = results["const_quota"]
    assert reference["matches_on_every_episode"] and reference["valid_episodes"] == 2
    with pytest.raises(FileExistsError):
        evaluate_suite(suite, [], tmp_path / "out")  # the suite runs once
