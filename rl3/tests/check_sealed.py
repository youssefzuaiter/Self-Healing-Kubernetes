"""AT3-SEAL-1..3, AT3-EQ-2 through the evaluation path, and the Gate 3C selection and test-open manifest.

Nothing here runs a controller, baseline or replay on a sealed or Stage 2 held-out trace.
Every refusal test replaces the runner with a sentinel, so even a broken guard cannot reach
a closed trace: the sentinel raises before any episode starts.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from rl import checkpoint as checkpoint2
from rl import workloads as workloads2
from rl3 import analysis, final, reward, sealed, workloads
from rl3 import train as train3
from rl3.launcher import RunSpec3
from rl3.tests.helpers import ROOT, TEST_SEED, range_trace, write_run
from sim.runner import run_episode

M4, M3 = "m4_gatv2_gru", "m3_gatv2_w8_selfloop"


class ReachedTheRunner(AssertionError):
    """A sentinel: a guarded path got as far as running something."""


def sentinel(*args, **kwargs):
    raise ReachedTheRunner("a guard let a closed trace through")


@pytest.fixture(scope="module")
def sealed_list():
    return [{"id": i, "sha256": t.sha256, "regime": r.regime} for i, t, r in workloads.sealed_suite()]


# --------------------------------------------------------------------- Gate 3C selection
def gate3b_file(tmp_path: Path, proceed: bool = True) -> Path:
    path = tmp_path / "gate3b_selection.json"
    path.write_text(json.dumps({"proceed_to_gate_3c": proceed, "power": {"n": 10},
                                "primary_pair": {"model_id": M3, "arm": "F12", "mean": -0.3,
                                                 "other_model": M4, "other_arm": "F1"}}))
    return path


def final_specs():
    return [RunSpec3(M4, "F1", TEST_SEED, 1), RunSpec3(M3, "F12", TEST_SEED, 1), RunSpec3(M3, "F12", 15_001, 1)]


def test_final_selection_records_roles_once_and_refuses_an_incomplete_campaign(tmp_path):
    campaign = tmp_path / "campaign"
    for spec in final_specs():
        write_run(campaign / "runs", spec, trace_log=[], train_git_commit="abc")
    selection = final.select_final(campaign, gate3b_file(tmp_path), specs=final_specs())
    assert [(run["model_id"], run["role"]) for run in selection["runs"]] == \
        [(M4, "other"), (M3, "primary"), (M3, "primary")]
    assert selection["n"] == 10 and selection["trace_sequences_identical"] == {"15000": True, "15001": True}
    with pytest.raises(FileExistsError):
        final.select_final(campaign, gate3b_file(tmp_path), specs=final_specs())
    (campaign / "runs" / final_specs()[2].name / "summary.json").unlink()
    with pytest.raises(RuntimeError):
        final.select_final(tmp_path / "campaign", gate3b_file(tmp_path), specs=final_specs())
    with pytest.raises(RuntimeError):
        final.read_gate3b(gate3b_file(tmp_path, proceed=False))


def test_the_test_open_manifest_lists_checkpoints_pair_code_and_the_sealed_suite(tmp_path, sealed_list):
    campaign = tmp_path / "campaign"
    for spec in final_specs():
        write_run(campaign / "runs", spec, trace_log=[], train_git_commit="abc")
    final.select_final(campaign, gate3b_file(tmp_path), specs=final_specs())
    manifest = final.test_open_manifest(campaign)
    assert manifest["n"] == 10 and manifest["primary_pair"] == {"model_id": M3, "arm": "F12"}
    assert manifest["other"] == {"model_id": M4, "arm": "F1"}
    assert manifest["sealed_suite"] == sealed_list and len(sealed_list) == 28
    assert set(manifest["analysis_code_sha256"]) == set(final.analysis_modules())
    for run in manifest["runs"]:
        summary = json.loads((campaign / "runs" / run["run"] / "summary.json").read_text())
        assert run["selected"]["checkpoint_sha256"] == summary["selected_checkpoint"]["checkpoint_sha256"]
    assert manifest["selection_sha256"] == checkpoint2.file_sha256(campaign / final.FINAL_FILE)


def test_the_pinned_analysis_code_covers_every_rl3_module_the_analysis_imports():
    pinned = set(final.analysis_modules())
    assert {"rl3/settings.py", "rl3/analysis.py", "rl3/sealed.py", "rl3/controllers.py", "rl3/arms.py",
            "rl3/workloads.py"} <= pinned
    for path in pinned:
        assert final.rl3_imports(path) <= pinned, path
    assert not any("/tests/" in path or path.endswith(("diagnostics.py", "mutation_check.py")) for path in pinned)


# ------------------------------------------------------------------------- AT3-SEAL-1
def commit_all(repo: Path, message: str) -> None:
    for args in (["add", "-A"], ["-c", "user.name=test", "-c", "user.email=test@example.invalid",
                                 "-c", "commit.gpgsign=false", "commit", "-q", "-m", message]):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_at3_seal_1_the_test_open_checks_refuse_every_unsafe_state(tmp_path, sealed_list):
    repo = tmp_path / "repo"
    (repo / "rl3").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    code = repo / "rl3" / "analysis.py"
    code.write_text("ANSWER = 1\n")
    commit_all(repo, "code")

    def write_manifest(**changes):
        manifest = {"analysis_code_sha256": {"rl3/analysis.py": checkpoint2.file_sha256(code)},
                    "sealed_suite": sealed_list, **changes}
        (repo / final.MANIFEST_RELATIVE).write_text(json.dumps(manifest))

    def refused(words):
        with pytest.raises(sealed.SealedAccessError, match=words):
            sealed.require_test_open(repo)

    refused("no test-open manifest")
    write_manifest()
    refused("not committed")
    commit_all(repo, "manifest")
    (repo / "stray.txt").write_text("untracked")
    refused("clean")
    (repo / "stray.txt").unlink()
    code.write_text("ANSWER = 2\n")
    commit_all(repo, "changed code")
    refused("differs from the test-open manifest")
    write_manifest(sealed_suite=sealed_list[:27])
    commit_all(repo, "short suite")
    refused("sealed suite differs")
    write_manifest()
    commit_all(repo, "manifest again")
    opened = sealed.require_test_open(repo)
    assert isinstance(opened, sealed.OpenedSuite)
    assert opened.manifest_sha256 == checkpoint2.file_sha256(repo / final.MANIFEST_RELATIVE)


@pytest.fixture(scope="module")
def iteration0_run(tmp_path_factory):
    """A real iteration-0 F1 checkpoint from the test range (no training step)."""
    out = tmp_path_factory.mktemp("iteration0")
    result = train3.train3(M3, "F1", TEST_SEED, 0, out, validate=False)
    return out, result


def listing(result, sha: str) -> dict:
    return {"runs": [{"run": Path(result["run_dir"]).name, "model_id": M3, "arm": "F1",
                      "training_seed": TEST_SEED, "role": "primary", "status": "completed",
                      "selected": {"iteration": 0, "checkpoint_sha256": sha}, "last_finite": None}]}


def test_at3_seal_1_checkpoints_load_only_when_their_sha256_matches(iteration0_run):
    out, result = iteration0_run
    sha = result["checkpoints"][0]["checkpoint_sha256"]
    [(controller, meta)] = sealed.learned_controllers(listing(result, sha), out)
    assert controller.name == f"rl3_{M3}_F1_s{TEST_SEED}_sel" and meta["role"] == "primary"
    with pytest.raises(sealed.SealedAccessError):
        sealed.learned_controllers(listing(result, "0" * 64), out)


def test_at3_seal_1_the_real_repository_has_no_test_open_manifest_and_run_refuses(monkeypatch, tmp_path):
    assert not (ROOT / final.MANIFEST_RELATIVE).exists()
    monkeypatch.setattr(sealed, "learned_controllers", sentinel)
    monkeypatch.setattr(sealed, "evaluate", sentinel)
    with pytest.raises(sealed.SealedAccessError):
        sealed.run(tmp_path / "campaign", tmp_path / "out")
    assert not (tmp_path / "campaign").exists() and not (tmp_path / "out").exists()


# ------------------------------------------------------------------------- AT3-SEAL-2
def test_at3_seal_2_a_second_evaluation_needs_a_rerun_authorization_and_the_ledger_records_each(
        monkeypatch, tmp_path):
    opened = sealed.OpenedSuite({"n": 10, "runs": [], "primary_pair": {"model_id": M3}}, "f" * 64)
    calls = []
    monkeypatch.setattr(sealed, "require_test_open", lambda: opened)
    monkeypatch.setattr(sealed, "learned_controllers", lambda manifest, root: [])
    monkeypatch.setattr(sealed, "evaluate", lambda suite, learned, out, token: calls.append(token) or
                        {"rows": [], "const_quota": [], "invalid_episodes": []})
    monkeypatch.setattr(sealed, "continuity_scores", lambda rows: {})
    monkeypatch.setattr(analysis, "analyze", lambda rows, n, stage2: {"n": n})
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    sealed.run(campaign, tmp_path / "first")
    with pytest.raises(sealed.SealedAccessError, match="rerun"):
        sealed.run(campaign, tmp_path / "second")
    with pytest.raises(sealed.SealedAccessError, match="runs once"):
        sealed.run(campaign, tmp_path / "first", rerun_authorization="signed rerun")
    with pytest.raises(sealed.SealedAccessError, match="S3-19"):
        sealed.run(campaign, tmp_path / "third", rerun_authorization="signed rerun", stage2_runs_root=tmp_path)
    sealed.run(campaign, tmp_path / "second", rerun_authorization="signed rerun")
    ledger = [json.loads(line) for line in (campaign / sealed.LEDGER_FILE).read_text().splitlines()]
    assert [entry["rerun_authorization"] for entry in ledger] == [None, "signed rerun"]
    assert all(token is opened for token in calls) and len(calls) == 4  # sealed and continuity, twice


# ------------------------------------------------------------------------- AT3-SEAL-3
def test_at3_seal_3_evaluate_refuses_every_sealed_and_heldout_trace_without_the_test_open_proof(monkeypatch,
                                                                                             tmp_path):
    monkeypatch.setattr(sealed, "run_benchmark_suite", sentinel)
    closed = sealed.sealed_entries() + sealed.heldout_entries()
    assert len(closed) == 28 + 25
    for entry in closed:
        with pytest.raises(sealed.SealedAccessError):
            sealed.evaluate([entry], [], tmp_path / "never")
    fake = type("Fake", (), {"manifest": {}, "manifest_sha256": "0" * 64})()
    with pytest.raises(sealed.SealedAccessError):
        sealed.evaluate(closed[:1], [], tmp_path / "never", fake)
    assert not (tmp_path / "never").exists()


def test_at3_seal_3_the_static_cache_and_training_draws_refuse_closed_traces(monkeypatch, tmp_path):
    monkeypatch.setattr(reward, "episode_cost", sentinel)
    cache = reward.StaticCostCache(tmp_path / "cache.json")
    for trace in workloads.sealed_traces()[:7] + workloads.heldout_traces()[:7]:
        with pytest.raises(ValueError):
            cache.cost(trace)
        with pytest.raises(ValueError):
            reward.static_cost(trace)
    assert cache.computed == 0 and cache.entries == {}
    for i in (0, 27):
        with pytest.raises(ValueError):
            workloads.draw_training_trace(800_000_000 + i, "constant")


RUNNERS = re.compile(r"\b(run_episode|run_benchmark_suite|collect_rollout|episode_cost|evaluate_suite|"
                     r"check_entries|validate|replay_episode|static_costs)\s*\(")
# Every rl3 module that can run a controller or replay, and where its traces come from.
RUNNER_MODULES = {
    "rl3/train.py": "training draws (guarded, sealed seeds refused) and the validation suite",
    "rl3/reward.py": "require_open_trace before every static replay",
    "rl3/sealed.py": "require_open_trace, or the OpenedSuite proof after the test-open commit",
    "rl3/launcher.py": "the validation suite (D4 baseline scores)",
    "rl3/diagnostics.py": "test-range and validation traces, require_open_trace",
}


def test_at3_seal_3_no_other_rl3_module_runs_anything():
    found = set()
    for path in sorted((ROOT / "rl3").glob("*.py")):
        if path.name == "mutation_check.py":
            continue
        source = re.sub(r'"""[\s\S]*?"""', "", path.read_text(encoding="utf-8"))
        if RUNNERS.search(source):
            found.add(f"rl3/{path.name}")
    assert found <= set(RUNNER_MODULES), sorted(found - set(RUNNER_MODULES))
    assert {"rl3/train.py", "rl3/reward.py", "rl3/sealed.py"} <= found


# --------------------------------------------------------- AT3-EQ-2 through the evaluation path
def test_at3_eq_2_evaluation_manifests_equal_frozen_run_episode_output(iteration0_run, tmp_path):
    out, result = iteration0_run
    sha = result["checkpoints"][0]["checkpoint_sha256"]
    learned = sealed.learned_controllers(listing(result, sha), out)
    trace = range_trace(3)
    outcome = sealed.evaluate([("TEST-03", trace, "flash_crowd")], learned, tmp_path / "eval")
    assert [row["role"] for row in outcome["rows"]] == ["primary", "static", "baseline", "baseline", "reference"]
    files = sorted((tmp_path / "eval" / "manifests").glob("*.json"))
    assert len(files) == 5
    controller = learned[0][0]
    written = json.loads(next(f for f in files if f.name.startswith(controller.name)).read_text())
    direct = run_episode(controller, trace, seed=0)
    written.pop("git"), direct.pop("git")
    assert written == direct
    assert outcome["rows"][0]["cost"] == -direct["metrics"]["total_reward"]
    assert [entry["role"] for entry in outcome["const_quota"]] == ["primary", "reference"]
    assert outcome["invalid_episodes"] == []


def test_heldout_entries_group_canonical_and_generalization_traces():
    groups = [family for _, _, family in sealed.heldout_entries()]
    assert groups.count("CANON") == 7 and groups.count("GEN") == 18
    assert [i for i, _ in workloads2.heldout_suite()] == [i for i, _, _ in sealed.heldout_entries()]
