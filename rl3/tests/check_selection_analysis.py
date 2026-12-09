"""AT3-SEL-1..3, AT3-POW-1, AT3-ANA-1 and AT3-ANA-2, on synthetic data only (SPEC_04 Sections 5 and 6)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from rl import stats
from rl3 import analysis, power, selection
from rl3.settings import ARMS, MODELS

M4, M3 = "m4_gatv2_gru", "m3_gatv2_w8_selfloop"
BASELINES = ("sim_hpa", "tuned_reactive_threshold")


# ------------------------------------------------------------------------ AT3-SEL-1
def records(scores):
    return [{"iteration": 20 * i, "validation_score": score} for i, score in enumerate(scores)]


def test_at3_sel_1_within_run_selection_takes_the_lowest_score_and_ties_go_to_the_earliest():
    assert selection.select_checkpoint(records([0.3, 0.1, 0.2, 0.1, 0.4]))["iteration"] == 20
    assert selection.select_checkpoint(records([0.5, 0.5, 0.5]))["iteration"] == 0
    assert selection.select_checkpoint(records([0.2, 0.3, -0.1]))["iteration"] == 40
    assert selection.select_checkpoint([{"iteration": 0, "validation_score": None}]) is None


# ------------------------------------------------------------------------ AT3-SEL-2
def grid(values):
    """{(model, arm): [three seed scores]}, every arm of both models."""
    return {(model, arm.arm_id): list(values.get((model, arm.arm_id), (1.0, 1.0, 1.0)))
            for model in MODELS for arm in ARMS}


def test_at3_sel_2_each_model_takes_the_arm_with_the_lowest_mean_over_three_seeds():
    scores = grid({(M4, "F12"): (0.0, 0.1, -0.4), (M4, "F2"): (-0.3, 0.6, 0.0),  # means -0.1 and 0.1
                   (M3, "F1"): (0.2, 0.2, 0.2), (M3, "F123"): (0.1, 0.4, 0.0)})  # 0.2 and 0.1667
    chosen = selection.select_arms(scores)
    assert chosen[M4]["arm"] == "F12" and chosen[M4]["mean"] == pytest.approx(-0.1)
    assert chosen[M3]["arm"] == "F123"


def test_at3_sel_2_arm_ties_go_to_the_earlier_arm_and_pair_ties_go_to_m4():
    # Means of exactly 0.125 in binary floating point, so the ties are exact.
    scores = grid({(M4, "F2"): (0.125, 0.125, 0.125), (M4, "F123"): (0.125, 0.125, 0.125),
                   (M3, "F12"): (0.125, 0.125, 0.125), (M3, "F1"): (0.375, -0.125, 0.125)})
    chosen = selection.select_arms(scores)
    assert chosen[M4]["arm"] == "F2" and chosen[M3]["arm"] == "F1"  # F1 comes before F12
    pair = selection.select_primary(chosen)
    assert pair["model_id"] == M4 and pair["arm"] == "F2" and pair["other_model"] == M3
    assert pair["other_arm"] == "F1"
    better_m3 = selection.select_primary({**chosen, M3: {**chosen[M3], "mean": 0.05}})
    assert better_m3["model_id"] == M3 and better_m3["other_model"] == M4 and better_m3["other_arm"] == "F2"


def test_at3_sel_2_selection_refuses_a_missing_or_padded_grid():
    scores = grid({})
    with pytest.raises(ValueError):
        selection.select_arms({key: value for key, value in scores.items() if key != (M4, "F0")})
    with pytest.raises(ValueError):
        selection.select_arms({**scores, (M4, "F3"): [0.0, 0.0, 0.0]})
    with pytest.raises(ValueError):
        selection.select_arms({**scores, (M4, "F0"): [0.0, 0.0]})  # three seeds each


# ------------------------------------------------------------------------ AT3-SEL-3
def test_at3_sel_3_the_exit_threshold_is_the_better_baseline_plus_0_05():
    baselines = {"sim_hpa": -0.10, "tuned_reactive_threshold": 0.02}
    assert selection.exit_threshold(baselines) == pytest.approx(-0.05)
    assert selection.exit_rule(-0.06, baselines)["continue"] is True
    assert selection.exit_rule(-0.05, baselines)["continue"] is False  # strictly below
    assert selection.exit_rule(0.0, baselines)["continue"] is False  # would continue under max + 0.05
    with pytest.raises(ValueError):
        selection.exit_threshold({"sim_hpa": -0.1})  # both adaptive baselines are required


# ------------------------------------------------------------------------- AT3-POW-1
def test_at3_pow_1_power_is_deterministic_and_reproduces_the_planning_values():
    first = power.power(15, 0.06)
    assert first == power.power(15, 0.06)
    assert first == pytest.approx(0.85, abs=0.01)
    assert power.power(25, 0.08) == pytest.approx(0.85, abs=0.01)
    assert power.power(12, 0.06) < 0.80 and power.power(20, 0.08) < 0.80


def test_at3_pow_1_the_n_rule_and_the_sigma_floor():
    assert power.sigma_plan([0.10, 0.11, 0.12]) == 0.06  # SD 0.01 is below the floor
    assert power.sigma_plan([0.0, 0.08, 0.16]) == pytest.approx(0.08)
    assert power.choose_n(0.06)["n"] == 15
    assert power.choose_n(0.08)["n"] == 25
    too_noisy = power.choose_n(0.2)
    assert too_noisy["n"] is None and len(too_noisy["power"]) == 5
    assert set(power.choose_n(0.06)["power"]) == {10, 12, 15, 20, 25}


def test_at3_pow_1_step_two_power_is_reported_for_a_true_difference_of_minus_0_05():
    plan = power.plan([0.0, 0.06, 0.12])
    assert plan["sigma_plan"] == pytest.approx(0.06) and plan["n"] == 15
    assert plan["step2_power"][15] == pytest.approx(power.power(15, 0.06, true_difference=-0.05, margin=0.0))
    assert plan["step2_power"][15] == pytest.approx(plan["step1_power"][15], abs=0.01)  # same noncentrality


# ------------------------------------------------------------------------- AT3-ANA-1
def scores_with(mean_d: float, spread: float, n: int, baseline: float = 0.0, seed: int = 3) -> dict[int, float]:
    noise = np.random.default_rng(seed).normal(0.0, 1.0, n)
    noise = (noise - noise.mean()) / noise.std(ddof=1)
    return {14_000 + i: baseline + mean_d + spread * float(noise[i]) for i in range(n)}


def test_at3_ana_1_one_sided_p_matches_t_quantile():
    for df in (9, 14, 24):
        q = stats.t_quantile(0.975, df)
        assert analysis.one_sided_p(-q, df) == pytest.approx(0.025, abs=1e-9)
        assert analysis.one_sided_p(q, df) == pytest.approx(0.975, abs=1e-9)
        assert analysis.one_sided_p(0.0, df) == pytest.approx(0.5)


def test_at3_ana_1_step_one_is_no_worse_by_0_05_and_needs_both_baselines():
    seeds = scores_with(0.0, 0.03, 15)
    both = analysis.primary_test(seeds, {"sim_hpa": 0.0, "tuned_reactive_threshold": 0.0}, n=15)
    assert both["step1"]["pass"] is True
    for b in BASELINES:
        assert both["step1"][b]["mean_d"] == pytest.approx(0.0, abs=1e-12)
        assert both["step1"][b]["t"] == pytest.approx(-0.05 / (0.03 / math.sqrt(15)))
    one = analysis.primary_test(seeds, {"sim_hpa": 0.0, "tuned_reactive_threshold": -0.08}, n=15)
    assert one["step1"]["sim_hpa"]["reject"] is True and one["step1"]["tuned_reactive_threshold"]["reject"] is False
    assert one["step1"]["pass"] is False


def test_at3_ana_1_the_margin_has_the_right_sign():
    within = analysis.primary_test(scores_with(0.04, 0.001, 10), dict.fromkeys(BASELINES, 0.0), n=10)
    beyond = analysis.primary_test(scores_with(0.06, 0.001, 10), dict.fromkeys(BASELINES, 0.0), n=10)
    assert within["step1"]["pass"] is True and beyond["step1"]["pass"] is False
    assert within["step2"]["pass"] is False  # 0.04 worse is not cheaper


def test_at3_ana_1_step_two_runs_only_after_step_one_passes():
    failed = analysis.primary_test(scores_with(0.2, 0.01, 12), dict.fromkeys(BASELINES, 0.0), n=12)
    assert failed["step1"]["pass"] is False and failed["step2"] is None
    cheaper = analysis.primary_test(scores_with(-0.1, 0.02, 12), dict.fromkeys(BASELINES, 0.0), n=12)
    assert cheaper["step1"]["pass"] is True and cheaper["step2"]["pass"] is True
    assert cheaper["step2"]["sim_hpa"]["margin"] == 0.0


def test_at3_ana_1_the_interval_form_agrees_with_the_p_value_form():
    rng = np.random.default_rng(11)
    for _ in range(300):
        n = int(rng.choice([10, 15, 25]))
        d = rng.normal(rng.uniform(-0.1, 0.1), rng.uniform(0.01, 0.1), n)
        for margin in (0.05, 0.0):
            result = analysis.margin_test(d, margin)
            if abs(result["ci95"][1] - margin) > 1e-9:
                assert (result["p"] <= 0.025) == (result["ci95"][1] < margin) == result["reject"]


def test_at3_ana_1_n_is_the_number_of_seeds_not_seeds_times_traces():
    rows = synthetic_rows(n_seeds=10)
    seeds = analysis.seed_scores(rows, "primary")
    assert len(seeds) == 10
    result = analysis.primary_test(seeds, analysis.baseline_scores(rows), n=10)
    assert result["n"] == 10 and result["step1"]["sim_hpa"]["df"] == 9
    with pytest.raises(ValueError):
        analysis.primary_test(seeds, analysis.baseline_scores(rows), n=15)  # N is fixed at Gate 3B


# ------------------------------------------------------------------------- AT3-ANA-2
FAMILIES = ("constant", "diurnal", "flash_crowd", "ramp", "step", "periodic", "noisy")


def synthetic_rows(n_seeds: int = 3) -> list[dict]:
    """28 traces, 4 per family; static cost 100 everywhere; costs chosen so every value is hand-checkable."""
    rows = []
    for i in range(28):
        family = FAMILIES[i % 7]
        common = {"trace_id": f"T-{i:02d}", "trace_sha256": f"{i:064x}", "family": family, "fallbacks": 0,
                  "valid": True}
        rows.append({**common, "controller": "static", "role": "static", "cost": 100.0, "slo_failure": 9.0,
                     "overrides": 0})
        rows.append({**common, "controller": "sim_hpa", "role": "baseline", "cost": 90.0, "slo_failure": 10.0,
                     "overrides": 100})
        rows.append({**common, "controller": "tuned_reactive_threshold", "role": "baseline",
                     "cost": 110.0 if family == "constant" else 80.0, "slo_failure": 20.0, "overrides": 50})
        for s in range(n_seeds):
            rows.append({**common, "controller": f"rl3_m4_gatv2_gru_F12_s{14_000 + s}_sel", "role": "primary",
                         "training_seed": 14_000 + s, "cost": 85.0 + s, "slo_failure": 10.0 + s,
                         "overrides": 100 + 10 * (i % 4) + s})
    return rows


def test_at3_ana_2_guards_match_hand_computed_values():
    rows = synthetic_rows(n_seeds=3)
    g = analysis.guards(rows)
    # G1: primary seeds have per-episode means 10, 11, 12 -> 11; baselines 10 and 20 -> bound 1.02 * 10.
    assert g["G1"]["primary"] == pytest.approx(11.0) and g["G1"]["bound"] == pytest.approx(10.2)
    assert g["G1"]["pass"] is False
    # G2: overrides 100 + 10 * (i mod 4) + s over 3 x 28 episodes -> median 116.
    assert g["G2"]["median"] == pytest.approx(116.0) and g["G2"]["pass"] is True
    assert g["G3"]["pass"] is True and g["G3"]["invalid_episodes"] == []
    # G4: per family, the seeds' mean log ratio is mean_s ln((85 + s) / 100); the better baseline is
    # ln(0.8) except for constant, where sim_hpa's ln(0.9) is better.
    primary = float(np.mean([math.log((85 + s) / 100) for s in range(3)]))
    assert g["G4"]["families"]["constant"]["primary"] == pytest.approx(primary)
    assert g["G4"]["families"]["constant"]["baseline"] == pytest.approx(math.log(0.9))
    assert g["G4"]["families"]["ramp"]["baseline"] == pytest.approx(math.log(0.8))
    assert g["G4"]["families"]["ramp"]["gap"] == pytest.approx(primary - math.log(0.8))
    assert g["G4"]["pass"] is True  # the largest gap, ln(0.86 / 0.8) = 0.072, is below 0.10


def test_at3_ana_2_g3_flags_any_fallback_and_g4_flags_one_bad_family():
    rows = synthetic_rows(n_seeds=2)
    for row in rows:
        if row["role"] == "primary" and row["family"] == "flash_crowd":
            row["cost"] = 120.0  # ln(1.2) - ln(0.8) = 0.405 above the better baseline
    rows[-1]["fallbacks"], rows[-1]["valid"] = 1, False
    g = analysis.guards(rows)
    assert g["G3"]["pass"] is False and g["G3"]["invalid_episodes"] == [(rows[-1]["controller"], rows[-1]["trace_id"])]
    assert g["G4"]["pass"] is False and g["G4"]["failing_families"] == ["flash_crowd"]


def test_at3_ana_2_seed_scores_and_baseline_scores_use_the_static_cost_of_the_same_trace():
    rows = synthetic_rows(n_seeds=2)
    seeds = analysis.seed_scores(rows, "primary")
    assert seeds == {14_000: pytest.approx(math.log(0.85)), 14_001: pytest.approx(math.log(0.86))}
    baselines = analysis.baseline_scores(rows)
    assert baselines["sim_hpa"] == pytest.approx(math.log(0.9))
    assert baselines["tuned_reactive_threshold"] == pytest.approx((4 * math.log(1.1) + 24 * math.log(0.8)) / 28)


def test_secondary_intervals_have_no_test_and_use_the_right_unit():
    a = scores_with(0.01, 0.03, 10)
    b = {seed: value + 0.02 for seed, value in a.items()}
    paired = analysis.paired_interval(a, b)
    assert paired["n"] == 10 and paired["mean"] == pytest.approx(-0.02) and "p" not in paired
    assert paired["ci95"][0] == pytest.approx(-0.02) and paired["ci95"][1] == pytest.approx(-0.02)
    welch = analysis.welch_interval([0.0, 0.1, 0.2, 0.3], [0.5, 0.6, 0.7])
    va, vb = np.var([0.0, 0.1, 0.2, 0.3], ddof=1) / 4, np.var([0.5, 0.6, 0.7], ddof=1) / 3
    df = (va + vb) ** 2 / (va ** 2 / 3 + vb ** 2 / 2)
    assert welch["df"] == pytest.approx(df) and welch["mean"] == pytest.approx(-0.45)
    assert welch["ci95"][1] - welch["mean"] == pytest.approx(stats.t_quantile(0.975, df) * math.sqrt(va + vb))
    assert "p" not in welch
    boot = analysis.welch_bootstrap([0.0, 0.1, 0.2, 0.3], [0.5, 0.6, 0.7])
    assert boot == analysis.welch_bootstrap([0.0, 0.1, 0.2, 0.3], [0.5, 0.6, 0.7]) and boot[0] < -0.45 < boot[1]
