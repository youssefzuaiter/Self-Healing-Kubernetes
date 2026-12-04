"""Gate 2C final runs: plan, variants, final checkpoint selection and the CONST-QUOTA summary
(SPEC_03 Sections 1.9, 3.2, 3.3, 4.2, 5.5, RL-32 to RL-34).

The launch test runs real 1-iteration trainings on the test seed range (Section 4.4).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rl.final import (FINAL_MODELS, FINAL_SEEDS, GAMMA_1_SEEDS, SELECTED_CONFIGS, TRUNC_BOOT_MODELS,
                      const_quota_targets, plan, run_record, summarize_const_quota, trace_sequences_identical)
from rl.settings import FINAL, PRIMARY_MODELS, PPOSettings, check_variant, variant_settings
from rl.tune import RUNS, RunSpec, incomplete_reason, launch

TEST_SEED = 12_000


def fake_summary(spec: RunSpec, best: float, last: float) -> dict:
    """A final-run summary as ``rl.train`` writes it, with the best checkpoint before the last."""
    records = [{"iteration": 0, "validation_score": 1.0}, {"iteration": 20, "validation_score": best},
               {"iteration": 40, "validation_score": last}]
    for record in records:
        record.update(checkpoint_sha256=f"sha-{spec.name}-{record['iteration']}",
                      parameters_sha256=f"p-{record['iteration']}", weights=f"/w/{spec.name}/{record['iteration']}.pt")
    selected = min(records, key=lambda r: (r["validation_score"], r["iteration"]))
    return {"model_id": spec.model_id, "training_seed": spec.training_seed, "config_id": spec.config_id,
            "variant": spec.variant, "horizon_mode": "terminal", "gamma": 0.99, "status": "completed",
            "iterations_completed": 40, "train_git_commit": "abc", "checkpoints": records,
            "selected_checkpoint": selected, "last_finite_checkpoint": records[-1], "final_parameters_sha256": "f",
            "torch_runtime_start": {}, "torch_runtime_end": {}, "timings": {"wall": 1.0}, "trace_log": []}


# -------------------------------------------------------------------- final selection
def test_final_selection_records_the_best_checkpoint_and_the_last_finite_one_separately():
    spec = RunSpec("m3_gatv2_w8", 10_000, "H8", 40)
    record = run_record(spec, fake_summary(spec, best=-0.3, last=0.2))
    assert record["selected"]["iteration"] == 20 and record["selected"]["validation_score"] == -0.3
    assert record["last_finite"]["iteration"] == 40 and record["last_finite"]["validation_score"] == 0.2
    assert record["validation_scores"] == [1.0, -0.3, 0.2] and record["variant"] == "primary"


def test_const_quota_summary_counts_seeds_matching_on_every_episode_per_model_variant_and_role():
    runs = []
    for seed in (10_000, 10_001):
        spec = RunSpec("m4_gatv2_gru", seed, "H1", 40)
        runs.append(run_record(spec, fake_summary(spec, best=-0.3, last=0.2)))
    by_sha = {}
    for run in runs:
        for role in ("selected", "last_finite"):
            matches = run["training_seed"] == 10_000 and role == "selected"
            by_sha[run[role]["checkpoint_sha256"]] = {"validation_score": 0.0, "episodes": 21, "valid_episodes": 21,
                                                      "matching_episodes": 21 if matches else 3,
                                                      "matches_on_every_episode": matches, "invalid_episodes": []}
    summary = summarize_const_quota({"runs": runs}, by_sha)
    counts = {(row["model_id"], row["variant"], row["role"]): (row["seeds"], row["seeds_matching_on_every_episode"])
              for row in summary["per_model"]}
    assert counts == {("m4_gatv2_gru", "primary", "selected"): (2, 1),
                      ("m4_gatv2_gru", "primary", "last_finite"): (2, 0)}
    assert len(const_quota_targets({"runs": runs})) == 4  # selected and last finite, once per file


def test_trace_sequences_must_match_across_models_and_variants_of_a_seed():
    log = [{"episode": e, "reset_seed": e, "workload_seed": e, "attempt": 0, "sha256": str(e)} for e in range(4)]
    same = [{"training_seed": 10_000, "trace_log": log}, {"training_seed": 10_000, "trace_log": log[:2]}]
    assert trace_sequences_identical(same) == {"10000": True}
    changed = [dict(entry) for entry in log]
    changed[1]["sha256"] = "x"
    assert trace_sequences_identical(same + [{"training_seed": 10_000, "trace_log": changed}]) == {"10000": False}


# ---------------------------------------------------------------------------- the plan
def test_selected_configurations_are_rl_32():
    assert SELECTED_CONFIGS == {"m1_mlp_w1": "H7", "m2_mlp_w8": "H6", "m3_gatv2_w8": "H8",
                                "m3_gatv2_w8_selfloop": "H4", "m4_gatv2_gru": "H1", "m3_gatv2_w8_complete": "H8"}


def test_plan_is_the_105_gate_2c_runs_final_first_then_trunc_boot_then_gamma_1():
    specs = plan()
    assert len(specs) == 105 and len({spec.name for spec in specs}) == 105
    variants = [spec.variant for spec in specs]
    assert variants == ["primary"] * 60 + ["trunc_boot"] * 20 + ["gamma_1"] * 25
    assert all(spec.iterations == FINAL.iterations == 360 for spec in specs)
    assert all(spec.config_id == SELECTED_CONFIGS[spec.model_id] for spec in specs)
    primary = [(spec.model_id, spec.training_seed) for spec in specs[:60]]
    assert primary == [(m, s) for m in FINAL_MODELS for s in FINAL_SEEDS]
    assert FINAL_SEEDS == tuple(range(10_000, 10_010)) and GAMMA_1_SEEDS == tuple(range(10_000, 10_005))
    assert [(spec.model_id, spec.training_seed) for spec in specs[60:80]] == [(m, s) for m in TRUNC_BOOT_MODELS
                                                                               for s in FINAL_SEEDS]
    assert sorted(TRUNC_BOOT_MODELS) == ["m3_gatv2_w8", "m4_gatv2_gru"]
    assert sorted({spec.model_id for spec in specs[80:]}) == sorted(PRIMARY_MODELS)
    assert {spec.training_seed for spec in specs[80:]} == set(GAMMA_1_SEEDS)
    assert specs[60].name == "rl_m4_gatv2_gru_s10000_H1_tb" and specs[80].name == "rl_m4_gatv2_gru_s10000_H1_g1"


@pytest.mark.parametrize("kwargs", [{"iterations": 361}, {"iterations": 0}, {"iterations": True},
                                    {"training_seeds": (12_000,)}, {"training_seeds": (11_000,)},
                                    {"models": ("m9",)}, {"variants": ("ovp",)}, {"variants": ()},
                                    {"variants": ("trunc_boot",), "models": ("m1_mlp_w1",)}])
def test_plan_refuses_anything_outside_rl_34(kwargs):
    with pytest.raises(ValueError):
        plan(**kwargs)


def test_variants_change_exactly_one_setting_and_name_their_runs():
    assert variant_settings("primary") == PPOSettings()
    assert variant_settings("trunc_boot") == PPOSettings(horizon_mode="trunc_boot")
    assert variant_settings("gamma_1") == PPOSettings(gamma=1.0)
    with pytest.raises(ValueError):
        variant_settings("gamma_1", gamma=0.995)
    with pytest.raises(ValueError):
        variant_settings("ovp")
    with pytest.raises(ValueError):
        check_variant("trunc_boot", PPOSettings())
    check_variant("primary", PPOSettings(n_envs=2))
    primary = RunSpec("m1_mlp_w1", 10_000, "H7", 360)
    assert primary.name == "rl_m1_mlp_w1_s10000_H7" and "--variant" not in primary.command(Path("/r"))
    tb = RunSpec("m3_gatv2_w8", 10_000, "H8", 360, "trunc_boot")
    assert tb.name.endswith("_tb") and tb.command(Path("/r"))[-2:] == ["--variant", "trunc_boot"]
    with pytest.raises(ValueError):
        RunSpec("m1_mlp_w1", 10_000, "H7", 360, "ovp")


def test_run_verification_checks_the_variant(tmp_path):
    spec = RunSpec("m3_gatv2_w8", 10_000, "H8", 360, "trunc_boot")
    run_dir = tmp_path / spec.name
    run_dir.mkdir()
    summary = {"model_id": spec.model_id, "training_seed": spec.training_seed, "config_id": spec.config_id,
               "iterations_requested": spec.iterations, "variant": "primary"}
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    assert "variant" in incomplete_reason(run_dir, spec)


# ----------------------------------------------------------------------------- launch
def test_variant_runs_launch_record_their_settings_and_differ_from_primary(tmp_path):
    specs = [RunSpec("m1_mlp_w1", TEST_SEED, "H7", 1), RunSpec("m1_mlp_w1", TEST_SEED, "H7", 1, "gamma_1"),
             RunSpec("m3_gatv2_w8", TEST_SEED, "H8", 1, "trunc_boot")]
    outcome = launch(specs, tmp_path, 3, require_clean=False)
    assert sorted(outcome["finished"]) == sorted(spec.name for spec in specs) and outcome["failed"] == []
    summaries = {spec.variant: json.loads((tmp_path / RUNS / spec.name / "summary.json").read_text())
                 for spec in specs}
    assert (summaries["primary"]["horizon_mode"], summaries["primary"]["gamma"]) == ("terminal", 0.99)
    assert (summaries["gamma_1"]["horizon_mode"], summaries["gamma_1"]["gamma"]) == ("terminal", 1.0)
    assert (summaries["trunc_boot"]["horizon_mode"], summaries["trunc_boot"]["gamma"]) == ("trunc_boot", 0.99)
    for summary in summaries.values():
        assert summary["status"] == "completed" and summary["iterations_completed"] == 1
    # The same model, seed and configuration: only gamma differs, and the trained parameters with it.
    assert summaries["primary"]["final_parameters_sha256"] != summaries["gamma_1"]["final_parameters_sha256"]
    params = json.loads(Path(summaries["gamma_1"]["checkpoints"][0]["weights"]).with_suffix(".json").read_text())
    assert params["params"]["gamma"] == 1.0
