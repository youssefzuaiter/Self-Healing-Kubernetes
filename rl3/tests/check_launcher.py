"""The Gate 3B and 3C launchers keep the Gate 2C guarantees (SPEC_04 Sections 5 and 6.1).

Plans are checked without running them. Launches use training seeds from the test range
(15_000+) and 1 iteration only: no screening or final seed is ever trained here.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rl import checkpoint
from rl3 import launcher, reward, workloads
from rl3.launcher import RunSpec3
from rl3.settings import ARMS, MODELS
from rl3.tests.helpers import ROOT, TEST_SEED, write_run

M4, M3 = "m4_gatv2_gru", "m3_gatv2_w8_selfloop"


# ------------------------------------------------------------------------------- plans
def test_the_screening_plan_is_30_full_runs_longest_first():
    specs = launcher.screening_plan()
    assert len(specs) == 30 and len(set(specs)) == 30
    assert all(spec.iterations == 360 for spec in specs)
    assert [spec.model_id for spec in specs] == [M4] * 15 + [M3] * 15
    assert {(s.model_id, s.arm_id, s.training_seed) for s in specs} == \
        {(m, a.arm_id, s) for m in MODELS for a in ARMS for s in (13_000, 13_001, 13_002)}
    assert specs[0].name == "rl3_m4_gatv2_gru_F0_s13000"


@pytest.mark.parametrize("kwargs", [dict(iterations=361), dict(iterations=0), dict(seeds=(13_003,)),
                                    dict(seeds=(14_000,)), dict(arms=("F3",)), dict(models=("m1_mlp_w1",)),
                                    dict(seeds=(13_000, 13_000))])
def test_the_screening_plan_refuses_anything_outside_section_5_1(kwargs):
    with pytest.raises(ValueError):
        launcher.screening_plan(**kwargs)


def test_the_final_plan_is_n_primary_seeds_and_10_other_seeds_longest_first():
    specs = launcher.final_plan(M3, "F12", "F1", 15)
    primary = [s for s in specs if s.model_id == M3]
    other = [s for s in specs if s.model_id == M4]
    assert [s.training_seed for s in primary] == list(range(14_000, 14_015))
    assert {s.arm_id for s in primary} == {"F12"} and {s.arm_id for s in other} == {"F1"}
    assert [s.training_seed for s in other] == list(range(14_000, 14_010))
    assert specs[:10] == other  # Model 4 runs are the longest
    small = launcher.final_plan(M4, "F0", "F2", 10)
    assert len(small) == 20 and small[0].model_id == M4
    for bad in (dict(n=11), dict(n=30), dict(primary_arm="F3"), dict(other_model=M4)):
        args = dict(primary_model=M4, primary_arm="F0", other_arm="F2", n=10)
        if "other_model" in bad:
            with pytest.raises(TypeError):
                launcher.final_plan(**args, **bad)
            continue
        args.update(bad)
        with pytest.raises(ValueError):
            launcher.final_plan(**args)


def test_run_specs_refuse_unknown_arms_models_and_seeds():
    for bad in [(M4, "F3", TEST_SEED, 1), ("m1_mlp_w1", "F0", TEST_SEED, 1), (M4, "F0", 12_000, 1),
                (M4, "F0", TEST_SEED, 361), (M4, "F0", TEST_SEED, -1)]:
        with pytest.raises(ValueError):
            RunSpec3(*bad)
    spec = RunSpec3(M3, "F2", TEST_SEED, 1)
    command = spec.command(Path("/out/runs"), Path("/out/static_costs.json"))
    assert command[1:4] == ["-B", "-m", "rl3.train"] and "--static-cache" in command
    assert "--static-cache" not in RunSpec3(M3, "F1", TEST_SEED, 1).command(Path("/r"), Path("/c.json"))


def test_launch_refuses_outputs_inside_the_repository_a_dirty_tree_and_bad_process_counts():
    with pytest.raises(ValueError):
        launcher.prepare([RunSpec3(M3, "F0", TEST_SEED, 1)], ROOT / "rl3" / "launch_out", lambda record: None)
    assert not (ROOT / "rl3" / "launch_out").exists()
    with pytest.raises(ValueError):
        launcher.launch([], "/tmp/unused-gate3", 0, require_clean=False)
    for commit in ("0123abc-dirty", "unavailable"):
        with pytest.raises(RuntimeError):
            launcher.require_clean_commit(commit)


# ------------------------------------------------------------------------------ resume
def test_resume_skips_complete_runs_and_moves_incomplete_ones_aside(tmp_path):
    specs = [RunSpec3(M3, arm, TEST_SEED, 1) for arm in ("F0", "F1", "F2", "F12")]
    complete, tampered, unfinished, fresh = specs
    runs_root = tmp_path / launcher.RUNS
    write_run(runs_root, complete)
    write_run(runs_root, tampered, tamper=True)
    write_run(runs_root, unfinished, finished=False)
    assert launcher.incomplete_reason(runs_root / complete.name, complete) is None
    assert "SHA-256" in launcher.incomplete_reason(runs_root / tampered.name, tampered)
    assert "did not finish" in launcher.incomplete_reason(runs_root / unfinished.name, unfinished)
    assert "iterations_requested" in launcher.incomplete_reason(runs_root / complete.name,
                                                                RunSpec3(M3, "F0", TEST_SEED, 2))

    events: list[dict] = []
    pending, done = launcher.prepare(specs, tmp_path, events.append)
    assert done == [complete] and pending == [tampered, unfinished, fresh]
    for spec in (tampered, unfinished):  # moved aside, never deleted
        assert not (runs_root / spec.name).exists()
        assert (tmp_path / launcher.INCOMPLETE / f"{spec.name}.attempt1" / "ckpt_it0000.pt").is_file()
    incidents = [e for e in events if e["event"] == "infrastructure_incident"]
    assert [e["run"] for e in incidents] == [tampered.name, unfinished.name]
    write_run(runs_root, tampered, finished=False)  # a second failure gets the next attempt number
    launcher.prepare([tampered], tmp_path, events.append)
    assert (tmp_path / launcher.INCOMPLETE / f"{tampered.name}.attempt2").is_dir()


@pytest.mark.parametrize("override, words", [({"arm": "F1"}, "arm"), ({"scheme": "STAGE2"}, "scheme"),
                                             ({"spec_version": "1.0.5"}, "spec_version"),
                                             ({"status": "mystery"}, "status"),
                                             ({"iterations_completed": 0}, "completed 0")])
def test_a_summary_from_another_arm_scheme_or_spec_is_incomplete(tmp_path, override, words):
    spec = RunSpec3(M4, "F0", TEST_SEED, 1)
    write_run(tmp_path, spec, **override)
    assert words in launcher.incomplete_reason(tmp_path / spec.name, spec)


# ------------------------------------------------------------------------------ launch
def summary_of(root: Path, spec: RunSpec3) -> dict:
    return json.loads((root / launcher.RUNS / spec.name / "summary.json").read_text(encoding="utf-8"))


def test_launched_runs_match_the_cli_and_do_not_depend_on_processes_or_order(tmp_path):
    specs = [RunSpec3(M3, "F0", TEST_SEED, 1), RunSpec3(M3, "F12", TEST_SEED, 1)]
    parallel = launcher.launch(specs, tmp_path / "parallel", 2, require_clean=False)
    serial = launcher.launch(list(reversed(specs)), tmp_path / "serial", 1, require_clean=False)
    for outcome in (parallel, serial):
        assert sorted(outcome["finished"]) == sorted(spec.name for spec in specs)
        assert outcome["failed"] == [] and outcome["not_started"] == [] and outcome["skipped_complete"] == []
    cache = tmp_path / "parallel" / launcher.STATIC_CACHE  # precomputed before any run started
    entries = json.loads(cache.read_text())["entries"]
    assert sorted(entries) == sorted(workloads.training_episode(workloads.STAGE3, TEST_SEED, e)[0].sha256
                                     for e in range(8))
    assert summary_of(tmp_path / "parallel", specs[1])["static_cache"] == {"path": str(cache), "hits": 8,
                                                                            "computed": 0}
    cli = subprocess.run([sys.executable, "-B", "-m", "rl3.train", "run", "--model", M3, "--arm", "F12",
                          "--seed", str(TEST_SEED), "--iterations", "1", "--output-dir", str(tmp_path / "cli")],
                         cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert cli.returncode == 0, cli.stdout + cli.stderr
    first, second = (summary_of(tmp_path / "parallel", spec) for spec in specs)
    assert first["final_parameters_sha256"] != second["final_parameters_sha256"]  # the arm matters
    for spec in specs:
        expected = summary_of(tmp_path / "parallel", spec)["final_parameters_sha256"]
        assert summary_of(tmp_path / "serial", spec)["final_parameters_sha256"] == expected
    cli_summary = json.loads((tmp_path / "cli" / specs[1].name / "summary.json").read_text())
    assert cli_summary["final_parameters_sha256"] == second["final_parameters_sha256"]  # uncached F2 run agrees
    events = [json.loads(line) for line in (tmp_path / "parallel" / launcher.CAMPAIGN_LOG).read_text().splitlines()]
    assert events[0]["event"] == "start" and events[-1]["event"] == "end"
    assert [e["event"] for e in events].index("static_cache") < [e["event"] for e in events].index("launch")
    assert all(e["exit_code"] == 0 and e["problem"] is None and e["peak_rss_bytes"] > 0
               for e in events if e["event"] == "finish")
    again = launcher.launch(specs, tmp_path / "parallel", 2, require_clean=False)
    assert sorted(again["skipped_complete"]) == sorted(spec.name for spec in specs) and again["finished"] == []


class FailingSpec(RunSpec3):
    """A run whose process exits with an error before training anything."""

    def command(self, runs_root, static_cache=None):
        return [sys.executable, "-c", "raise SystemExit(3)"]


def test_a_failing_run_stops_the_campaign(tmp_path):
    specs = [FailingSpec(M3, "F0", TEST_SEED, 1), RunSpec3(M3, "F1", TEST_SEED, 1)]
    outcome = launcher.launch(specs, tmp_path, 1, require_clean=False)
    assert outcome["finished"] == [] and len(outcome["failed"]) == 1
    assert outcome["not_started"] == [specs[1].name]


# ------------------------------------------------------------------------- selection
def test_screening_selection_refuses_an_incomplete_campaign(tmp_path):
    specs = [RunSpec3(M3, "F0", TEST_SEED, 1)]
    with pytest.raises(RuntimeError):
        launcher.select_screening(tmp_path, specs=specs, baseline_scores={"sim_hpa": 0.0,
                                                                         "tuned_reactive_threshold": 0.0})


def test_screening_selection_records_pair_exit_rule_and_power(tmp_path):
    specs = [RunSpec3(m, a.arm_id, seed, 1) for m in MODELS for a in ARMS for seed in (15_000, 15_001, 15_002)]
    score = {(M4, "F12"): -0.30, (M3, "F2"): -0.20}
    for spec in specs:
        value = score.get((spec.model_id, spec.arm_id), 0.1) + 0.01 * (spec.training_seed - 15_001)
        run_dir = write_run(tmp_path / launcher.RUNS, spec, trace_log=[])
        summary = json.loads((run_dir / "summary.json").read_text())
        summary["checkpoints"][1]["validation_score"] = value
        summary["selected_checkpoint"] = summary["checkpoints"][1]
        summary["last_finite_checkpoint"] = summary["checkpoints"][1]
        (run_dir / "summary.json").write_text(json.dumps(summary))
    result = launcher.select_screening(tmp_path, specs=specs, seeds=(15_000, 15_001, 15_002),
                                       baseline_scores={"sim_hpa": -0.28, "tuned_reactive_threshold": -0.1})
    assert result["primary_pair"]["model_id"] == M4 and result["primary_pair"]["arm"] == "F12"
    assert result["primary_pair"]["other_arm"] == "F2"
    assert result["exit_rule"]["threshold"] == pytest.approx(-0.23) and result["exit_rule"]["continue"] is True
    assert result["power"]["sigma_plan"] == 0.06 and result["power"]["n"] == 15
    assert result["proceed_to_gate_3c"] is True
    assert json.loads((tmp_path / launcher.SCREENING_FILE).read_text())["power"]["n"] == 15
    with pytest.raises(FileExistsError):  # never overwritten
        launcher.select_screening(tmp_path, specs=specs, seeds=(15_000, 15_001, 15_002),
                                  baseline_scores={"sim_hpa": -0.28, "tuned_reactive_threshold": -0.1})


def test_precompute_is_resumable_and_reuses_entries(tmp_path):
    path = tmp_path / "static_costs.json"
    first = reward.precompute("STAGE3", [TEST_SEED], 2, path)
    second = reward.precompute("STAGE3", [TEST_SEED], 3, path)
    assert first["computed"] == 2 and second["computed"] == 1 and second["entries"] == 3
