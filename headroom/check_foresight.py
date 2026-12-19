"""Tests for the second training attempt (PLAN_FORESIGHT.md Section 7). Same command as the others."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from headroom import fast, foresight as second, pilot, real_traffic as real, unfamiliar
from headroom.check_real_traffic import sources, square  # noqa: F401  (sources is a fixture)

KEEP, ADD = 0, 1


def jumps(one_in: int = 10) -> torch.Tensor:
    """Section 3's example. Adding a pod costs a little. Not adding one costs a lot, but rarely."""
    regret = torch.zeros((1, one_in, 1, 4), dtype=torch.float64)
    regret[0, :, 0, ADD] = 5e-4
    regret[0, 0, 0, KEEP], regret[0, 0, 0, ADD] = 2e-2, 0.0
    regret[0, :, 0, 2:] = 1e-2
    return regret


def learn(goal, regret: torch.Tensor, start) -> torch.Tensor:
    """The choice probabilities that a goal settles on when the network cannot tell the cases apart."""
    logits = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.05)
    for _ in range(3000):
        optimizer.zero_grad()
        goal(logits.expand(regret.shape), regret, pilot.Settings()).backward()
        optimizer.step()
    return torch.softmax(logits.detach(), -1)


# ------------------------------------------------------------------------------- the new goal
@pytest.mark.parametrize("start", [[0.0] * 4, [12.0, 0, 0, 0], [0, 0, 12.0, 0]],
                         ids=["undecided", "sure of keep", "sure of a bad one"])
def test_the_new_goal_learns_what_is_cheapest_on_average(start):
    regret = jumps()
    mean = regret.mean((0, 1, 2))
    assert mean.argmin() == ADD and mean[KEEP] > 4 * mean[ADD]
    assert learn(second.average_cost, regret, start).argmax() == ADD
    assert learn(pilot.loss_of, regret, start).argmax() == KEEP  # the problem it solves


def test_the_new_goal_is_the_formula_in_the_plan():
    rng = np.random.default_rng(0)
    logits = torch.from_numpy(rng.normal(size=(2, 5, 4, 4)))
    regret = torch.from_numpy(rng.random((2, 5, 4, 4)) * 1e-2)
    total = 0.0
    for episode in range(2):
        for step in range(5):
            for service in range(4):
                p = np.exp(logits[episode, step, service].numpy())
                p /= p.sum()
                total += (p * regret[episode, step, service].numpy()).sum() - 0.0002 * np.log(p).sum()
    assert second.average_cost(logits, regret, pilot.Settings()).item() == pytest.approx(360 * total / 10, rel=1e-12)


def test_the_new_goal_ranks_choices_by_their_average_cost():
    rng = np.random.default_rng(1)
    regret = torch.from_numpy(rng.exponential([3e-3, 1e-3, 6e-3, 2e-3], (1, 50, 1, 4)))
    learned = learn(second.average_cost, regret, [0.0] * 4)
    assert learned.argsort(descending=True).tolist() == regret.mean((0, 1, 2)).argsort().tolist()


def test_equal_costs_give_no_preference():
    learned = learn(second.average_cost, torch.full((1, 5, 1, 4), 3e-3, dtype=torch.float64), [3.0, 0, 0, -2.0])
    assert learned.tolist() == pytest.approx([0.25] * 4, abs=1e-6)


# ------------------------------------------------------------------------------- the trials
@pytest.fixture()
def small(monkeypatch):
    monkeypatch.setattr(real, "ROUNDS", 2)
    monkeypatch.setattr(real, "MIX", (2, 1, 1))
    monkeypatch.setattr(real, "EPOCHS", 1)


def test_the_settings_are_those_of_the_plan():
    assert second.SETTINGS == {"B": ("B", pilot.loss_of), "C": ("C", pilot.loss_of), "F": ("C", second.average_cost)}
    assert real.SETTINGS["B"] == ("steady", True) and real.SETTINGS["C"] == ("future", True)
    assert (real.ROUNDS, real.MIX, real.EPOCHS) == (12, (42, 21, 21), 4)
    assert pilot.Settings().learning_rate == 1e-3 and pilot.Settings().model_id == "m4_gatv2_gru"
    assert second.TRIAL_RUNS == (0, 1, 2) and second.FINAL_RUNS == tuple(range(10, 20))
    assert [real.round_episodes("B", 1, i) for i in range(12)] == [real.round_episodes("C", 1, i) for i in range(12)]


def test_the_settings_differ_only_in_what_the_plan_says(sources, small, tmp_path):  # noqa: F811
    trained = {s: second.train(s, 0, tmp_path / f"{s}.pt", processes=False)[0] for s in "BCF"}
    for setting in "BC":  # exactly the old code
        plain, _ = real.train(setting, 0, second.UNUSED, tmp_path / f"plain-{setting}.pt", processes=False)
        assert pilot.parameters_sha256(plain) == pilot.parameters_sha256(trained[setting])
    assert len({pilot.parameters_sha256(agent) for agent in trained.values()}) == 3
    saved = {s: torch.load(tmp_path / f"{s}.pt", weights_only=False) for s in "BCF"}
    for e in range(4):  # round 0: the HPA rule drives, so every setting sees the same states
        assert np.array_equal(saved["B"]["obs"][e], saved["C"]["obs"][e])
        assert np.array_equal(saved["F"]["obs"][e], saved["C"]["obs"][e])
        assert np.array_equal(saved["F"]["regret"][e], saved["C"]["regret"][e])
    assert any(not np.array_equal(saved["B"]["regret"][e], saved["C"]["regret"][e]) for e in range(4))


def test_the_goal_is_put_back_even_after_an_error(sources, small, tmp_path, monkeypatch):  # noqa: F811
    old = pilot.loss_of
    second.train("F", 0, tmp_path / "fine.pt", processes=False)
    assert pilot.loss_of is old
    monkeypatch.setattr(real, "train", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        second.train("F", 0, tmp_path / "broken.pt", processes=False)
    assert pilot.loss_of is old


def test_an_interrupted_run_ends_in_the_same_network(sources, small, tmp_path, monkeypatch):  # noqa: F811
    whole, _ = second.train("F", 0, tmp_path / "whole.pt", processes=False)
    monkeypatch.setattr(real, "ROUNDS", 1)
    second.train("F", 0, tmp_path / "part.pt", processes=False, schedule=2)
    monkeypatch.setattr(real, "ROUNDS", 2)
    resumed, _ = second.train("F", 0, tmp_path / "part.pt", processes=False)
    assert pilot.parameters_sha256(whole) == pilot.parameters_sha256(resumed)


def test_saved_runs_say_what_they_are(sources, small, tmp_path):  # noqa: F811
    second.train_and_save("F", 0, tmp_path, processes=False)
    agent, record = pilot.load_run(tmp_path, 0)
    assert (record["setting"], record["run"]) == ("F", 0) and len(record["history"]) == 2
    assert record["parameters_sha256"] == pilot.parameters_sha256(agent)
    with pytest.raises(FileExistsError):
        second.train_and_save("F", 0, tmp_path, processes=False)


@pytest.mark.parametrize("k", [1, 40, 200])
def test_the_network_never_sees_the_future(k):
    agent = pilot.build_agent("m4_gatv2_gru", torch.Generator().manual_seed(0))
    values = square()
    changed = values.copy()
    changed[k * 5:] = np.random.default_rng(0).uniform(0, 600, 1800 - k * 5)
    before, after = pilot.roll(agent, values), pilot.roll(agent, changed)
    assert np.array_equal(before.obs[:k + 1], after.obs[:k + 1])
    assert np.array_equal(before.proposals[:k + 1], after.proposals[:k + 1])
    assert not np.array_equal(before.obs, after.obs)


# ------------------------------------------------------------------------------- the stopping point
RECORDS = [{"source": s, "unit": u} for s, u in (("azure", "a"), ("azure", "a"), ("azure", "b"), ("world_cup", "1"))]


def scores(azure, world_cup) -> np.ndarray:
    """Three networks that score the same within each recording."""
    return np.tile([azure, azure, azure, world_cup], (3, 1)).astype(float)


def decide(**by_setting) -> dict:
    flat = {s: scores(-0.1, -0.1) for s in "ABCF"} | by_setting
    return second.stopping_point(flat, np.array([-0.6] * 4), RECORDS)


def test_it_goes_on_only_with_both_conditions():
    good = decide(F=scores(-0.62, -0.62))
    assert good["passed"] and good["chosen"] == "F"
    assert good["lead"] == pytest.approx(0.02) and good["lead_azure"] == pytest.approx(0.02)
    assert not decide(F=scores(-0.6199, -0.6199))["passed"]
    assert not decide(F=scores(-0.60, -0.70))["passed"]   # level on Azure, far ahead on the World Cup
    assert not decide(F=scores(-0.59, -0.70))["passed"]
    assert decide(F=scores(-0.601, -0.70))["passed"]


def test_the_choice_uses_the_mean_of_the_networks_and_never_the_old_ones():
    lucky = scores(-0.61, -0.61)
    lucky[0] = -0.90
    lucky[1:] = -0.40
    result = decide(A=scores(-0.9, -0.9), B=lucky, C=scores(-0.63, -0.63))
    assert result["chosen"] == "C" and result["passed"]
    assert result["mean"]["B"] == pytest.approx((-0.90 - 0.40 * 2) / 3)
    assert not decide(A=scores(-0.9, -0.9))["passed"]


def test_windows_count_once_per_owner_and_recording():
    uneven = np.tile([-0.8, -0.8, -0.6, -0.5], (3, 1))
    assert decide(F=uneven)["mean"]["F"] == pytest.approx(((-0.8 - 0.6) / 2 - 0.5) / 2)
    assert decide(F=uneven)["azure"]["F"] == pytest.approx(-0.7)


def test_the_trials_are_scored_in_the_frozen_simulator(sources, tmp_path, monkeypatch):  # noqa: F811
    """Untrained networks on a few made-up windows, so it says nothing about the real trials."""
    for run in range(12):
        agent = pilot.build_agent("m4_gatv2_gru", torch.Generator().manual_seed(run))
        torch.save(agent.state_dict(), tmp_path / f"run{run}.pt")
        (tmp_path / f"run{run}.json").write_text(json.dumps({
            "settings": {"model_id": "m4_gatv2_gru"}, "parameters_sha256": pilot.parameters_sha256(agent)}))
    records, values = real.windows("development")
    few = [0, 1, 3, 300, 310]
    records, values = [records[i] for i in few], [values[i] for i in few]
    networks = {s: [(tmp_path, 3 * i + run) for run in range(3)] for i, s in enumerate("ABCF")}
    opponent = {"kind": "rule", "setting": [[0.62] * 4, 0.15]}
    rows = second.measure(networks, opponent, values, workers=2)
    assert rows["F"].shape == (3, 5, len(unfamiliar.COLUMNS)) and rows["opponent"].shape == rows["static"].shape
    assert rows["C"][1][2][0] == pilot.roll(pilot.load_run(tmp_path, 7)[0], values[2]).cost
    assert rows["opponent"][0][4][0] == pytest.approx(fast.hpa(values[4], [0.62] * 4, 0.15).cost, rel=1e-9)
    report = second.analyse(rows, records)
    log = {name: np.log(r[:, :, 0] / rows["static"][:, :, 0]) for name, r in rows.items()}
    assert report["decision"] == second.stopping_point({s: log[s] for s in "ABCF"}, log["opponent"][0], records)
    assert set(report["comparisons"]) == {"A - opponent", "B - opponent", "C - opponent", "F - opponent", "B - A",
                                          "C - B", "F - C"}
    gap = report["comparisons"]["F - C"]["difference"]
    assert gap == pytest.approx(report["decision"]["mean"]["F"] - report["decision"]["mean"]["C"])
    assert len(report["by_window"]) == 5 and report["by_window"][0]["sha256"] == records[0]["sha256"]
    assert report["means_per_window"]["F"]["pod_seconds"] == pytest.approx(rows["F"][:, :, 4].mean())
    json.dumps(report, allow_nan=False)


# ------------------------------------------------------------------------------- nothing runs too early
@pytest.fixture()
def homes(tmp_path, monkeypatch):
    monkeypatch.setattr(second, "HOME", tmp_path / "second")
    monkeypatch.setattr(real, "HOME", tmp_path / "first")
    monkeypatch.setattr(real, "TEST", tmp_path / "first" / "test")
    monkeypatch.setattr(real, "NETWORKS_FILE", tmp_path / "networks.json")
    (tmp_path / "second").mkdir()
    (tmp_path / "first").mkdir()
    return tmp_path


def choice(homes, passed: bool, chosen: str = "F") -> None:
    (homes / "second" / "choice.json").write_text(json.dumps({"decision": {"passed": passed, "chosen": chosen}}))


def test_final_training_waits_for_the_stopping_point(homes, monkeypatch):
    calls = []
    monkeypatch.setattr(second, "train_and_save", lambda *a, **k: calls.append(a))
    with pytest.raises(FileNotFoundError):
        second.final(10)
    choice(homes, passed=False)
    for step in (lambda: second.final(10), second.freeze):
        with pytest.raises(RuntimeError, match="stopped"):
            step()
    assert not calls
    choice(homes, passed=True)
    second.final(10)
    assert calls == [("F", 10, homes / "first" / "final")]
    for run in (2, 20):
        with pytest.raises(ValueError):
            second.final(run)


def test_the_download_waits_for_the_published_networks(homes, monkeypatch):
    asked = []
    monkeypatch.setattr(real, "download", lambda url, path: asked.append(url))
    (homes / "first" / "final").mkdir()
    for run in second.FINAL_RUNS:
        for end in ("pt", "json"):
            (homes / "first" / "final" / f"run{run}.{end}").write_bytes(b"x")
    choice(homes, passed=True)
    real.NETWORKS_FILE.write_text(json.dumps({"sha256": unfamiliar.hashes(real.network_files())}))
    monkeypatch.setattr(real, "published", lambda path: None)
    with pytest.raises(RuntimeError, match="not on GitHub's main"):
        second.fetch()
    monkeypatch.setattr(real, "published", lambda path: path.read_bytes())
    choice(homes, passed=False)
    with pytest.raises(RuntimeError, match="stopped"):
        second.fetch()
    assert not asked
    choice(homes, passed=True)
    second.fetch()
    assert len(asked) == 2
    assert real.TEST.is_dir() and homes in real.TEST.parents  # not the real folder


def test_choosing_happens_once(homes):
    choice(homes, passed=False)
    with pytest.raises(FileExistsError):
        second.choose(workers=1)


def test_trials_are_the_nine_of_the_plan(homes, monkeypatch):
    calls = []
    monkeypatch.setattr(second, "train_and_save", lambda *a, **k: calls.append(a))
    for setting in "BCF":
        for run in range(3):
            second.trial(setting, run)
    assert calls == [(s, run, homes / "second" / "trials" / s) for s in "BCF" for run in range(3)]
    for wrong in (("A", 0), ("D", 0), ("F", 3), ("F", 10)):
        with pytest.raises((KeyError, ValueError)):
            second.trial(*wrong)
    assert len(calls) == 9 and math.isclose(second.LEAD, 0.02)
