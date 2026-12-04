"""Gate 2B launcher and RL-31 selection (SPEC_03 Sections 1.9, 4.2, 5.5).

Selection tests come first so that a mutant in the selection rule fails fast. The launch
test runs real 1-iteration trainings through ``python -B -m rl.train run``.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rl import checkpoint
from rl.settings import GRID_BY_ID, PRIMARY_MODELS, TUNING
from rl.tests.helpers import ROOT
from rl.tune import (CAMPAIGN_LOG, INCOMPLETE, LONGEST_FIRST, RUNS, TUNING_SEEDS, RunSpec, incomplete_reason,
                     launch, plan, prepare, require_clean_commit, select, trace_sequences_identical)

S0, S1 = TUNING_SEEDS


def fake_summary(model_id: str, seed: int, config_id: str, best: float, last: float | None = None,
                 status: str = "completed") -> dict:
    """A run summary as ``rl.train`` writes it, reduced to what selection reads."""
    last = best if last is None else last
    if status == "numerical_failure":
        checkpoints = [{"iteration": 0, "validation_score": best + 1.0}, {"iteration": 20, "validation_score": best}]
        selected, completed = checkpoints[1], 25
    else:
        checkpoints = [{"iteration": 0, "validation_score": max(best, last) + 1.0},
                       {"iteration": 60, "validation_score": best}, {"iteration": 120, "validation_score": last}]
        selected = checkpoints[2] if last < best else checkpoints[1]
        completed = TUNING.iterations
    trace_log = [{"episode": e, "reset_seed": 400 + e, "workload_seed": 100 + e, "attempt": 0, "sha256": f"{seed}:{e}"}
                 for e in range(completed * 8)]
    return {"model_id": model_id, "training_seed": seed, "config_id": config_id, "status": status,
            "iterations_completed": completed, "checkpoints": checkpoints, "selected_checkpoint": selected,
            "trace_log": trace_log}


def grid(overrides: dict | None = None) -> list[dict]:
    """All 80 runs at score 0.5, except ``{(model, config, seed): kwargs}`` overrides."""
    overrides = overrides or {}
    return [fake_summary(model_id, seed, config_id, **overrides.get((model_id, config_id, seed), {"best": 0.5}))
            for model_id in PRIMARY_MODELS for config_id in GRID_BY_ID for seed in TUNING_SEEDS]


# --------------------------------------------------------------------------- selection
def test_selection_uses_the_mean_over_both_tuning_seeds():
    # Seed 11_000 alone would pick H2 (0.0); the mean over both seeds picks H1 (0.1 < 0.15).
    summaries = grid({("m1_mlp_w1", "H1", S0): {"best": 0.1}, ("m1_mlp_w1", "H1", S1): {"best": 0.1},
                      ("m1_mlp_w1", "H2", S0): {"best": 0.0}, ("m1_mlp_w1", "H2", S1): {"best": 0.3}})
    entry = select(summaries)["models"]["m1_mlp_w1"]
    assert entry["selected"] == "H1"
    assert entry["mean_score"] == pytest.approx(0.1) and entry["means"]["H2"] == pytest.approx(0.15)
    assert entry["runner_up"] == "H2" and entry["margin"] == pytest.approx(0.05)
    assert entry["scores"]["H2"] == {str(S0): 0.0, str(S1): 0.3}


def test_selection_scores_a_run_by_its_selected_checkpoint_not_its_last():
    # H1's best checkpoints (0.2) win; its last checkpoints (0.9) would lose to H2 (0.3).
    summaries = grid({("m2_mlp_w8", "H1", S0): {"best": 0.2, "last": 0.9},
                      ("m2_mlp_w8", "H1", S1): {"best": 0.2, "last": 0.9},
                      ("m2_mlp_w8", "H2", S0): {"best": 0.3}, ("m2_mlp_w8", "H2", S1): {"best": 0.3}})
    assert select(summaries)["models"]["m2_mlp_w8"]["selected"] == "H1"


def test_selection_ties_go_to_the_lowest_configuration_id():
    summaries = grid({("m4_gatv2_gru", "H5", S0): {"best": 0.2}, ("m4_gatv2_gru", "H5", S1): {"best": 0.2},
                      ("m4_gatv2_gru", "H3", S0): {"best": 0.2}, ("m4_gatv2_gru", "H3", S1): {"best": 0.2}})
    entry = select(summaries)["models"]["m4_gatv2_gru"]
    assert entry["selected"] == "H3" and entry["runner_up"] == "H5" and entry["margin"] == 0.0
    # Every other model ties across all eight configurations: H1 wins.
    assert select(summaries)["models"]["m1_mlp_w1"]["selected"] == "H1"


def test_selection_counts_failed_and_collapsed_runs_with_their_best_finite_checkpoint():
    model = "m3_gatv2_w8_selfloop"
    summaries = grid({(model, "H8", S0): {"best": 0.05, "status": "collapsed"},
                      (model, "H8", S1): {"best": 0.05, "status": "numerical_failure"}})
    entry = select(summaries)["models"][model]
    assert entry["selected"] == "H8" and entry["mean_score"] == pytest.approx(0.05)
    assert entry["statuses"]["H8"] == {str(S0): "collapsed", str(S1): "numerical_failure"}


def test_model_3_complete_inherits_model_3_and_is_not_tuned():
    summaries = grid({("m3_gatv2_w8", "H6", S0): {"best": 0.1}, ("m3_gatv2_w8", "H6", S1): {"best": 0.1}})
    models = select(summaries)["models"]
    assert models["m3_gatv2_w8"]["selected"] == "H6"
    assert models["m3_gatv2_w8_complete"] == {"selected": "H6", "inherited_from": "m3_gatv2_w8"}


def test_selection_refuses_an_incomplete_or_padded_grid():
    summaries = grid()
    with pytest.raises(ValueError):
        select(summaries[1:])
    with pytest.raises(ValueError):
        select(summaries + [summaries[0]])
    with pytest.raises(ValueError):
        select(summaries + [fake_summary("m3_gatv2_w8_complete", S0, "H1", best=0.1)])


def test_selection_output_is_strict_json():
    selection = select(grid())
    assert json.loads(json.dumps(checkpoint.json_safe(selection))) == checkpoint.json_safe(selection)


def test_trace_sequences_must_match_across_runs_of_a_seed():
    summaries = grid({("m1_mlp_w1", "H1", S1): {"best": 0.5, "status": "numerical_failure"}})
    assert trace_sequences_identical(summaries) == {str(S0): True, str(S1): True}  # a prefix is fine
    summaries[0]["trace_log"][3] = {**summaries[0]["trace_log"][3], "sha256": "different"}
    assert trace_sequences_identical(summaries) == {str(S0): False, str(S1): True}


# -------------------------------------------------------------------------------- plan
def test_plan_is_the_80_gate_2b_runs_longest_first():
    runs = plan()
    assert len(runs) == 80 == len({(r.model_id, r.training_seed, r.config_id) for r in runs})
    assert {r.model_id for r in runs} == set(PRIMARY_MODELS) and {r.training_seed for r in runs} == set(TUNING_SEEDS)
    assert {r.config_id for r in runs} == set(GRID_BY_ID) and {r.iterations for r in runs} == {120}
    assert [r.model_id for r in runs[::16]] == list(LONGEST_FIRST)
    assert runs[0] == RunSpec("m4_gatv2_gru", S0, "H1", 120) and runs[1] == RunSpec("m4_gatv2_gru", S1, "H1", 120)


@pytest.mark.parametrize("kwargs", [
    {"training_seeds": (12_000,)}, {"training_seeds": (10_000,)}, {"training_seeds": (S0, S0)},
    {"training_seeds": ("11000",)}, {"configs": ("H9",)}, {"configs": ("H1", "H1")}, {"configs": ()},
    {"models": ("m3_gatv2_w8_complete",)}, {"iterations": 121}, {"iterations": 0}, {"iterations": True},
])
def test_plan_refuses_anything_outside_the_search(kwargs):
    with pytest.raises(ValueError):
        plan(**kwargs)


def test_launch_refuses_outputs_inside_the_repository_and_a_dirty_tree():
    with pytest.raises(ValueError):
        prepare(plan(models=("m1_mlp_w1",), configs=("H1",)), ROOT / "rl" / "tune_out", lambda record: None)
    assert not (ROOT / "rl" / "tune_out").exists()
    with pytest.raises(ValueError):
        launch([], "/tmp/unused-gate2b", 0, require_clean=False)
    for commit in ("0123abc-dirty", "unavailable"):
        with pytest.raises(RuntimeError):
            require_clean_commit(commit)
    assert require_clean_commit("0123abc") == "0123abc"


# ------------------------------------------------------------------------------ resume
def write_run(runs_root: Path, spec: RunSpec, tamper: bool = False, finished: bool = True) -> Path:
    """A finished run directory with real checkpoint files and hashes, as ``rl.train`` leaves it."""
    run_dir = runs_root / spec.name
    run_dir.mkdir(parents=True)
    records = []
    for iteration in (0, spec.iterations):
        weights = run_dir / f"ckpt_it{iteration:04d}.pt"
        weights.write_bytes(f"weights {iteration}".encode())
        checkpoint.sidecar_path(weights).write_text("{}", encoding="utf-8")
        records.append({"iteration": iteration, "weights": str(weights), "validation_score": 0.5,
                        "checkpoint_sha256": checkpoint.file_sha256(weights)})
    if tamper:
        Path(records[-1]["weights"]).write_bytes(b"changed")
    if finished:
        summary = {"model_id": spec.model_id, "training_seed": spec.training_seed, "config_id": spec.config_id,
                   "iterations_requested": spec.iterations, "iterations_completed": spec.iterations,
                   "status": "completed", "checkpoints": records, "selected_checkpoint": records[0]}
        (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run_dir


def test_resume_skips_complete_runs_and_restarts_incomplete_ones(tmp_path):
    specs = plan(models=("m1_mlp_w1",), configs=("H1", "H2", "H3"), training_seeds=(S0,), iterations=1) + \
        plan(models=("m2_mlp_w8",), configs=("H1",), training_seeds=(S0,), iterations=1)
    complete, tampered, unfinished, fresh = specs
    runs_root = tmp_path / RUNS
    write_run(runs_root, complete)
    write_run(runs_root, tampered, tamper=True)
    write_run(runs_root, unfinished, finished=False)
    assert incomplete_reason(runs_root / complete.name, complete) is None
    assert "SHA-256" in incomplete_reason(runs_root / tampered.name, tampered)
    assert "did not finish" in incomplete_reason(runs_root / unfinished.name, unfinished)
    wrong_plan = RunSpec(complete.model_id, complete.training_seed, complete.config_id, 2)
    assert "iterations_requested" in incomplete_reason(runs_root / complete.name, wrong_plan)

    events: list[dict] = []
    pending, done = prepare(specs, tmp_path, events.append)
    assert done == [complete] and pending == [tampered, unfinished, fresh]
    assert (runs_root / complete.name / "summary.json").is_file()
    for spec in (tampered, unfinished):  # moved aside, never deleted
        assert not (runs_root / spec.name).exists()
        assert (tmp_path / INCOMPLETE / f"{spec.name}.attempt1" / "ckpt_it0000.pt").is_file()
    incidents = [e for e in events if e["event"] == "infrastructure_incident"]
    assert [e["run"] for e in incidents] == [tampered.name, unfinished.name]
    assert all("Section 5.5" in e["action"] for e in incidents)

    write_run(runs_root, tampered, finished=False)  # a second failure gets the next attempt number
    prepare([tampered], tmp_path, events.append)
    assert (tmp_path / INCOMPLETE / f"{tampered.name}.attempt2").is_dir()


# ------------------------------------------------------------------------------ launch
def summary_of(root: Path, spec: RunSpec) -> dict:
    return json.loads((root / RUNS / spec.name / "summary.json").read_text(encoding="utf-8"))


def test_launched_runs_match_the_cli_and_do_not_depend_on_processes_or_order(tmp_path):
    specs = plan(models=("m1_mlp_w1",), configs=("H1", "H5"), training_seeds=(S0,), iterations=1)
    parallel = launch(specs, tmp_path / "parallel", 2, require_clean=False)
    serial = launch(list(reversed(specs)), tmp_path / "serial", 1, require_clean=False)
    for outcome in (parallel, serial):
        assert sorted(outcome["finished"]) == sorted(spec.name for spec in specs)
        assert outcome["failed"] == [] and outcome["not_started"] == [] and outcome["skipped_complete"] == []
    cli = subprocess.run([sys.executable, "-B", "-m", "rl.train", "run", "--model", "m1_mlp_w1", "--seed", str(S0),
                          "--config", "H5", "--iterations", "1", "--output-dir", str(tmp_path / "cli" / RUNS)],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert cli.returncode == 0, cli.stdout + cli.stderr

    first, second = (summary_of(tmp_path / "parallel", spec) for spec in specs)
    assert first["final_parameters_sha256"] != second["final_parameters_sha256"]  # the configuration matters
    for spec in specs:
        expected = summary_of(tmp_path / "parallel", spec)["final_parameters_sha256"]
        assert summary_of(tmp_path / "serial", spec)["final_parameters_sha256"] == expected
    assert summary_of(tmp_path / "cli", specs[1])["final_parameters_sha256"] == second["final_parameters_sha256"]

    events = [json.loads(line) for line in (tmp_path / "parallel" / CAMPAIGN_LOG).read_text().splitlines()]
    finishes = [e for e in events if e["event"] == "finish"]
    assert len(finishes) == 2 and all(e["exit_code"] == 0 and e["problem"] is None for e in finishes)
    assert all(e["peak_rss_bytes"] > 0 for e in finishes)
    assert events[0]["event"] == "start" and events[0]["processes"] == 2 and events[-1]["event"] == "end"

    again = launch(specs, tmp_path / "parallel", 2, require_clean=False)  # a rerun skips complete runs
    assert sorted(again["skipped_complete"]) == sorted(spec.name for spec in specs) and again["finished"] == []
