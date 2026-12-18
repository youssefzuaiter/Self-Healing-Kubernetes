"""Tests for training on recorded traffic (PLAN_REAL_TRAFFIC.md Section 9). Same command as the others."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest
import torch

from headroom import fast, finetune, pilot, real_traffic as real, recordings, retrain, unfamiliar
from rl import evaluate, seeds as seeds2
from rl.workloads import REGIMES
from rl3 import seeds as seeds3
from rl3 import workloads as workloads3
from sim.baselines import SimHPABaseline, TunedReactiveThresholdController
from sim.config import SimulatorConfig
from sim.env import MicroserviceMeshEnv
from sim.workloads import WorkloadTrace

MOVES = real.Moves(targets=(0.9,) * 4)
STEPS, LOOKAHEAD = 360, MOVES.lookahead


def square(low: float = 80.0, high: float = 320.0, half_period: int = 45) -> np.ndarray:
    return np.where(np.arange(1800) // half_period % 2, high, low).astype(float)


def visited(values, seed: int = 0) -> np.ndarray:
    """Proposals that take the simulator through many different states."""
    return np.random.default_rng(seed).integers(-1, 3, (STEPS, 4)).astype(np.int32)


# ------------------------------------------------------------------------------- the new teacher
def test_steady_futures_give_the_old_prices_exactly():
    values = np.full(1800, 160.0)
    proposals = visited(values)
    old = pilot.teach(values, proposals, pilot.Teacher(LOOKAHEAD, 0.9, False))
    new = real.teach(values, proposals, MOVES, real.stretches(np.random.default_rng(1), STEPS, MOVES))
    assert np.array_equal(old[0], new[0]) and np.array_equal(old[1], new[1])
    assert old[1].max() > 0


def test_prices_do_not_depend_on_what_really_comes_next():
    values, k = square(), 100
    proposals = visited(values)
    starts = real.stretches(np.random.default_rng(1), STEPS, MOVES)
    changed = values.copy()
    changed[k * 5:(k + LOOKAHEAD) * 5] = 200.0
    before, after = (real.teach(v, proposals, MOVES, starts) for v in (values, changed))
    assert np.array_equal(before[0][k], after[0][k]) and np.array_equal(before[1][k], after[1][k])
    informed = [pilot.teach(v, proposals, pilot.Teacher(LOOKAHEAD, 0.9, True))[1][k] for v in (values, changed)]
    assert not np.array_equal(*informed)


def test_stretches_come_from_other_moments():
    starts = real.stretches(np.random.default_rng(3), STEPS, MOVES)
    assert starts.shape == (STEPS, MOVES.futures) and starts.dtype == np.int32
    assert starts.min() >= 1 and starts.max() + LOOKAHEAD <= STEPS
    now = np.arange(STEPS)[:, None]
    assert ((starts + LOOKAHEAD <= now) | (starts - 1 >= now + LOOKAHEAD)).all()  # and the step before each one
    assert len(np.unique(starts)) > 250
    with pytest.raises(ValueError, match="too short"):
        real.stretches(np.random.default_rng(3), 60, MOVES)


@pytest.mark.parametrize("k", [57, 72])  # a quiet moment, and a busy one where some futures hit the cap
def test_prices_are_the_average_over_the_futures(k):
    """Recomputed in the frozen simulator, one future at a time."""
    values = square(90, 260, 70)
    proposals = visited(values, 4)
    starts = real.stretches(np.random.default_rng(5), STEPS, MOVES)
    best, regret = real.teach(values, proposals, MOVES, starts)

    def price(action) -> float:
        costs = []
        for j in starts[k]:
            scale = values[(k - 1) * 5:k * 5].mean() / values[(j - 1) * 5:j * 5].mean()
            future = np.minimum(values[j * 5:(j + LOOKAHEAD) * 5] * scale, values.max())
            costs.append(then_follow_the_rule(values[:k * 5], future, proposals, action, k))
        return float(np.mean(costs))

    lowest = price(best[k])
    for service in range(4):
        for choice in range(4):
            action = best[k].copy()
            action[service] = choice - 1
            assert regret[k, service, choice] == pytest.approx(price(action) - lowest, abs=1e-9)
    assert regret[k].max() > 0 and regret[k].min() >= 0


def then_follow_the_rule(past, future, proposals, action, k) -> float:
    """Cost of steps k to k + LOOKAHEAD: the given action, then the HPA rule at 0.9."""
    trace = np.zeros(1800)
    trace[:len(past) + len(future)] = np.concatenate([past, future])
    env, rule, cost = MicroserviceMeshEnv(traffic_trace=trace), SimHPABaseline(0.9), 0.0
    observation, _ = env.reset(seed=0)
    for step in range(k + LOOKAHEAD):
        chosen = proposals[step] if step < k else action if step == k else \
            rule.propose(observation, SimulatorConfig(), step)
        observation, reward, _, _, _ = env.step(env.shield.approve(tuple(int(v) for v in chosen)))
        cost -= reward if step >= k else 0.0
    return cost


def test_the_new_teacher_keeps_spare_pods_only_when_traffic_moves():
    rng = np.random.default_rng(0)
    jumpy, steady = square(), np.full(1800, 160.0)
    old, new = fast.planner(jumpy, False, LOOKAHEAD, 0.9), real.drive(jumpy, MOVES, rng)
    assert new.ready.sum() > 1.05 * old.ready.sum() and new.cost < old.cost
    assert np.array_equal(fast.planner(steady, False, LOOKAHEAD, 0.9).approved, real.drive(steady, MOVES, rng).approved)


def test_driving_and_teaching_choose_the_same_actions():
    values, starts = square(), real.stretches(np.random.default_rng(2), STEPS, MOVES)
    run = real.drive(values, MOVES, np.random.default_rng(2))
    assert np.array_equal(real.teach(values, run.approved, MOVES, starts)[0], run.approved)
    assert fast.replay(values, run.approved).cost == run.cost


def test_silence_breaks_nothing():
    values = np.zeros(1800)
    values[900:960] = 500.0
    for trace in (values, np.zeros(1800)):
        run = real.drive(trace, MOVES, np.random.default_rng(0))
        assert np.isfinite(run.cost)
        assert np.isfinite(real.teach(trace, visited(trace), MOVES,
                                      real.stretches(np.random.default_rng(0), STEPS, MOVES))[1]).all()


# ------------------------------------------------------------------------------- made-up sources
@pytest.fixture()
def sources(monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    owners = [f"owner-{i:03d}" for i in range(348)]
    rows = {}
    for i, owner in enumerate(owners):
        for function in range(1 + i % 2):
            row = rng.poisson(150, 1440).astype(float)
            row[:700] = 20  # only the rest of the day is busy enough
            rows[owner, f"f{function}", 1 + i % 3] = row
    counts = {day: rng.poisson(20, 6000).astype(float) for day in recordings.WORLD_CUP_DAYS}
    made = real.Sources(rows, counts, spent=tuple(owners[:165]))
    monkeypatch.setattr(real, "sources", lambda: made)
    real.groups.cache_clear(), real.windows.cache_clear()
    yield made
    real.groups.cache_clear(), real.windows.cache_clear()


def test_groups_have_the_planned_sizes_and_never_mix(sources):
    groups = real.groups()
    train, dev = groups["training"], groups["development"]
    assert (len(train["azure"]), len(dev["azure"])) == (248, 100)
    assert (len(train["world_cup"]), len(dev["world_cup"])) == (23, 10)
    for source in ("azure", "world_cup"):
        assert not set(train[source]) & set(dev[source])
    assert set(sources.spent) <= set(train["azure"])
    for which, group in (("tuning", train), ("development", dev)):
        records, _ = real.windows(which)
        for source in group:
            assert {r["unit"] for r in records if r["source"] == source} == set(map(str, group[source]))
    drawn = [real.training_window(0, e)[0] for e in range(300)]
    assert {r["source"] for r in drawn[::2]} == {"azure"} and {r["source"] for r in drawn[1::2]} == {"world_cup"}
    assert all(r["unit"] in set(map(str, train[r["source"]])) for r in drawn)


def test_windows_are_the_same_when_built_again(sources):
    first = real.windows("development")
    real.windows.cache_clear()
    second = real.windows("development")
    assert first[0] == second[0] and all(np.array_equal(a, b) for a, b in zip(first[1], second[1]))
    assert len(first[0]) == 100 * 3 + 10 * 10
    a, b = real.training_window(1, 7), real.training_window(1, 7)
    assert a[0] == b[0] and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[1], real.training_window(2, 7)[1])


def test_recorded_windows_follow_the_recipe(sources):
    for e in range(60):
        record, values = real.training_window(0, e)
        assert values.shape == (1800,) and 100 <= record["peak"] <= 800
        assert np.array_equal(values, np.round(values))
        if record["source"] == "azure":
            assert record["start"] >= 675  # quieter starts average under 100 calls a minute
            assert retrain.sustained_peak(values) == pytest.approx(record["peak"], rel=0.1)


# ------------------------------------------------------------------------------- made-up Huawei files
def write_huawei(path, folder: str, days: dict, step: int) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for day, table in days.items():
            names = list(table)
            lines = ["day,time," + ",".join(names)]
            for slot in range(86_400 // step):
                cells = [table[name][slot] for name in names]
                if all(c is None for c in cells):
                    continue  # a missing row
                lines.append(",".join([str(day), str(day * 86_400 + slot * step),
                                       *("" if c is None else f"{c:g}" for c in cells)]))
            archive.writestr(f"datasets/{folder}/day_{day:03d}.csv", "\n".join(lines) + "\n")
        archive.writestr(f"datasets/{folder}/notes.txt", "ignored")


@pytest.fixture(scope="module")
def huawei(tmp_path_factory):
    out, rng = tmp_path_factory.mktemp("huawei"), np.random.default_rng(0)
    second, minute = np.arange(86_400), np.arange(1440)
    wave = 4 + 2 * np.sin(second / 900)
    holes = [float(v) if 36_000 <= i < 39_600 else None for i, v in enumerate(np.full(86_400, 5.0))]
    quiet = np.full(86_400, 1.0)  # 60 a minute
    write_huawei(out / real.PRIVATE, "requests_second",
                 {d: {"0": rng.poisson(wave), "7": quiet, "12": holes, "time2": quiet} for d in (0, 1, 2, 5)}, 1)
    late = [None if i < 1380 else 600.0 for i in minute]
    write_huawei(out / real.PUBLIC, "requests_minute",
                 {d: {"3": 200 + 100 * np.sin(minute / 90), "4": np.full(1440, 99.0), "5": late,
                      **{str(100 + i): np.full(1440, 150.0 + i) for i in range(6)}} for d in (0, 1)}, 60)
    return out


def test_huawei_windows_follow_the_rules(huawei):
    records, values = real.huawei_windows(huawei, public_functions=5)
    private = [r for r in records if r["source"] == "huawei_private"]
    public = [r for r in records if r["source"] == "huawei_public"]
    by_unit = {u: [r for r in private if r["unit"] == u] for u in {r["unit"] for r in private}}
    assert set(by_unit) == {"0", "12"}  # 7 is too quiet, and time2 is not a function
    assert all(len(rows) == 3 and len({r["day"] for r in rows}) == 3 for rows in by_unit.values())
    assert all(600 <= r["start"] <= 630 for r in by_unit["12"])  # only 10:00 to 11:00 was recorded
    assert len({r["unit"] for r in public}) == 5 and "4" not in {r["unit"] for r in public}
    assert all(len({r["day"] for r in public if r["unit"] == u}) == 2 for u in {r["unit"] for r in public})
    for record, trace in zip(records, values):
        assert trace.shape == (1800,) and real.as_trace(record, trace).sha256 == record["sha256"]
        assert retrain.sustained_peak(trace) == pytest.approx(record["peak"], rel=0.12)
    again = real.huawei_windows(huawei, public_functions=5)
    assert again[0] == records and all(np.array_equal(a, b) for a, b in zip(values, again[1]))


def test_huawei_shape_survives_the_reading(huawei):
    records, values = real.huawei_windows(huawei, public_functions=5)
    for record, trace in zip(records, values):
        if record["source"] == "huawei_private" and record["unit"] == "0":
            seconds = record["start"] * 60 + np.arange(1800)
            shape = 4 + 2 * np.sin(seconds / 900)
            expected = shape * trace.mean() / shape.mean()
            got, want = trace.reshape(6, 300).mean(1), expected.reshape(6, 300).mean(1)
            assert got == pytest.approx(want, rel=0.12)


def test_too_few_functions_stop_the_test():
    made = lambda private, public: [{"source": "huawei_private", "unit": str(i)} for i in range(private)] + \
        [{"source": "huawei_public", "unit": str(i)} for i in range(public)]
    assert real.enough(made(60, 100)) == {"huawei_private": 60, "huawei_public": 100}
    for private, public in ((59, 300), (200, 99)):
        with pytest.raises(RuntimeError, match="too few"):
            real.enough(made(private, public))


# ------------------------------------------------------------------------------- rules and the opponent
def test_the_grid_holds_the_planned_settings():
    grid = real.rule_grid()
    hpa, threshold = [w for k, w in grid if k == "rule"], [w for k, w in grid if k == "threshold"]
    assert (len(hpa), len(threshold)) == (2760, 231)
    assert len(set(hpa)) == 2748  # 12 single targets are also in the grid of separate targets
    assert ((0.7,) * 4, 0.10) in hpa and fast.THRESHOLD_DEFAULT in threshold
    for what in threshold:
        TunedReactiveThresholdController(*what)


def test_rule_costs_match_the_frozen_simulator():
    trace = WorkloadTrace("square", {}, square())
    for kind, what in (("rule", ((0.65, 0.55, 0.75, 0.85), 0.05)), ("threshold", (0.8, 0.6, 0.3, 0.25, 0.10))):
        assert real.episode(kind, what, trace)[0] == pytest.approx(real.rule_cost(kind, what, trace.values), rel=1e-9)


def test_the_opponent_is_tuned_on_training_and_chosen_on_development():
    grid = [("rule", "a"), ("rule", "b"), ("threshold", "c"), ("threshold", "d")]
    training, development = np.array([-0.5, -0.6, -0.7, -0.4]), np.array([-0.9, -0.5, -0.4, -0.8])
    chosen = real.pick_opponent(grid, training, development)
    assert chosen["best_hpa"]["setting"] == "b" and chosen["best_threshold"]["setting"] == "c"
    assert chosen["opponent"] == {"kind": "rule", "setting": "b", "training": -0.6, "development": -0.5}


# ------------------------------------------------------------------------------- trials and training
def test_every_setting_has_the_planned_teacher_and_mix():
    assert real.SETTINGS == {"B": ("steady", True), "C": ("future", True), "D": ("moves", True), "E": ("moves", False)}
    for setting, (_, recorded) in real.SETTINGS.items():
        plan = [real.round_episodes(setting, 1, i) for i in range(12)]
        assert all(len(episodes) == 84 for episodes in plan)
        refs = [ref for episodes in plan for ref in episodes]
        assert len(set(refs)) == len(refs)
        for episodes in plan:
            kinds = [kind for kind, *_ in episodes]
            near = [r for r in episodes if r[0] == "generated" and r[1] in real.NEAR_SEEDS]
            usual = [r for r in episodes if r[0] == "generated" and r[1] in real.USUAL_SEEDS]
            assert (kinds.count("recorded"), len(usual), len(near)) == ((42, 21, 21) if recorded else (0, 42, 42))
    first = {ref for i in range(12) for ref in real.round_episodes("D", 1, i)}
    other = {ref for i in range(12) for ref in real.round_episodes("D", 2, i)}
    assert not first & other


def test_training_learns_resumes_and_repeats(sources, tmp_path, monkeypatch):
    monkeypatch.setattr(real, "ROUNDS", 2)
    monkeypatch.setattr(real, "MIX", (2, 1, 1))
    monkeypatch.setattr(real, "EPOCHS", 1)
    moves = real.Moves(futures=2, lookahead=4, targets=(0.8,) * 4)
    whole, history = real.train("D", 0, moves, tmp_path / "whole.pt", processes=False)
    assert [h["episodes"] for h in history] == [4, 8]
    monkeypatch.setattr(real, "ROUNDS", 1)
    real.train("D", 0, moves, tmp_path / "part.pt", processes=False, schedule=2)
    monkeypatch.setattr(real, "ROUNDS", 2)
    resumed, _ = real.train("D", 0, moves, tmp_path / "part.pt", processes=False)
    assert pilot.parameters_sha256(whole) == pilot.parameters_sha256(resumed)
    with pytest.raises(ValueError, match="different run"):
        real.train("B", 0, moves, tmp_path / "part.pt", processes=False)


def test_the_teacher_gets_the_right_labels(sources):
    ref = real.round_episodes("D", 0, 0)[0]
    values = real.episode_values(ref)
    proposals = visited(values)
    assert np.array_equal(real.label("steady", MOVES, ref, values, proposals),
                          pilot.teach(values, proposals, pilot.Teacher(24, 0.9, False))[1])
    assert np.array_equal(real.label("future", MOVES, ref, values, proposals),
                          pilot.teach(values, proposals, pilot.Teacher(24, 0.9, True))[1])
    moves = real.label("moves", MOVES, ref, values, proposals)
    assert np.array_equal(moves, real.label("moves", MOVES, ref, values, proposals))
    assert not np.array_equal(moves, real.label("steady", MOVES, ref, values, proposals))


# ------------------------------------------------------------------------------- stopping points
def test_the_first_stopping_point():
    assert real.teacher_passes(-0.6301, -0.60) and real.teacher_passes(-0.63, -0.60)
    assert not real.teacher_passes(-0.6299, -0.60) and not real.teacher_passes(-0.5, -0.60)


def test_the_second_stopping_point_uses_the_mean_of_the_runs():
    scores = {"A": [-0.50, -0.50, -0.50], "B": [-0.60, -0.60, -0.60], "C": [-0.80, -0.40, -0.40],
              "D": [-0.62, -0.60, -0.61], "E": [-0.55, -0.55, -0.55]}
    result = real.choose_setting(scores, opponent=-0.595)
    assert result["chosen"] == "D" and result["mean"]["D"] == pytest.approx(-0.61) and result["passed"]
    assert not real.choose_setting(scores, opponent=-0.605)["passed"]
    best_is_old = {**scores, "A": [-0.9] * 3}
    assert real.choose_setting(best_is_old, opponent=-0.595)["chosen"] == "D"  # A is there for comparison only


def test_later_steps_refuse_to_start_before_the_stopping_points(tmp_path):
    with pytest.raises(FileNotFoundError):
        real.require_passed(tmp_path / "teacher.json")
    (tmp_path / "teacher.json").write_text(json.dumps({"passed": False}))
    with pytest.raises(RuntimeError, match="stopped"):
        real.require_passed(tmp_path / "teacher.json")
    (tmp_path / "teacher.json").write_text(json.dumps({"passed": True, "x": 1}))
    assert real.require_passed(tmp_path / "teacher.json")["x"] == 1


def test_nothing_is_downloaded_before_the_networks_are_published(tmp_path, monkeypatch):
    monkeypatch.setattr(real, "NETWORKS_FILE", tmp_path / "networks.json")
    monkeypatch.setattr(real, "published", lambda path: None)
    monkeypatch.setattr(real, "download", lambda *a: pytest.fail("a download started"))
    (tmp_path / "networks.json").write_text(json.dumps({"sha256": {}}))
    with pytest.raises(RuntimeError, match="not on GitHub's main"):
        real.fetch(tmp_path, files={})


def test_scoring_needs_the_published_lock_and_runs_once(tmp_path, monkeypatch):
    target = tmp_path / "code.py"
    target.write_text("as locked")
    lock, result, files = tmp_path / "lock.json", tmp_path / "result.json", {"code.py": target}
    ready = lambda published: unfamiliar.require_ready(lock, result, files, published)
    monkeypatch.setattr(real, "LOCK", lock), monkeypatch.setattr(real, "RESULT", result)
    monkeypatch.setattr(real, "locked_files", lambda: files)
    monkeypatch.setattr(real, "published", lambda path: None)
    monkeypatch.setattr(real, "measure", lambda *a: pytest.fail("scoring started"))
    with pytest.raises(FileNotFoundError):
        real.score()
    lock.write_text(json.dumps({"sha256": unfamiliar.hashes(files)}))
    with pytest.raises(RuntimeError, match="not on GitHub's main"):
        real.score()
    ready(lock.read_bytes())
    monkeypatch.setattr(real, "published", lambda path: lock.read_bytes())
    target.write_text("as locked.")
    with pytest.raises(RuntimeError, match="code.py"):
        real.score()
    target.write_text("as locked")
    result.write_text("{}")
    with pytest.raises(FileExistsError):
        real.score()


# ------------------------------------------------------------------------------- the analysis
def test_known_costs_give_the_known_answer():
    records = [{"source": "a", "unit": u, "steadiness": s} for u, s in (("1", 1.0), ("1", 2.0), ("2", 1.0))] + \
        [{"source": "b", "unit": u, "steadiness": 2.0} for u in ("1", "2")]
    static = np.full((1, 5, 6), 1.0)
    gap = np.array([-0.3, -0.1, -0.4, 0.2, 0.0])  # unit means: a -0.2, -0.4; b 0.2, 0.0
    cost = lambda values: np.repeat(np.exp(np.atleast_2d(values))[:, :, None], 6, 2)
    rows = {"networks": cost([gap - 0.05, gap + 0.05]), "opponent": cost(np.zeros(5)), "static": static,
            "old_networks": cost([gap + 0.2, gap + 0.3])}
    report = real.analyse(rows, records)
    primary = report["against_opponent"]
    assert primary["difference"] == pytest.approx((-0.3 + 0.1) / 2)
    expected = ((0.02 / 2 + 0.02 / 2) / 4 + 0.005 / 2) ** 0.5
    assert primary["standard_error"] == pytest.approx(expected)
    assert primary["verdict"] == "not shown"
    assert report["against_old_networks"]["difference"] == pytest.approx(-0.25)
    assert report["windows_over_10_percent"] == {"more": 1, "less": 2}
    assert report["by_steadiness"]["steady"]["windows"] == 2
    assert json.loads(json.dumps(report)) == report


@pytest.mark.parametrize("interval, text", [
    ([-0.3, -0.1], "the networks beat the tuned rule on these two recordings"), ([-0.3, 0.1], "not shown"),
    ([0.1, 0.3], "the tuned rule is better on these recordings")])
def test_verdicts_follow_the_plan(interval, text):
    assert real.verdict(interval) == text


def test_rehearsal_of_the_whole_scoring(tmp_path, huawei):
    """Untrained networks on made-up recordings, so it says nothing about the real test."""
    for run in (1, 2):
        agent = pilot.build_agent("m4_gatv2_gru", torch.Generator().manual_seed(run))
        torch.save(agent.state_dict(), tmp_path / f"run{run}.pt")
        (tmp_path / f"run{run}.json").write_text(json.dumps({
            "settings": {"model_id": "m4_gatv2_gru"}, "parameters_sha256": pilot.parameters_sha256(agent)}))
    records, values = real.huawei_windows(huawei, public_functions=2)
    traces = [real.as_trace(r, v) for r, v in zip(records, values)]
    runs = [(tmp_path, 1), (tmp_path, 2)]
    rows = real.measure(traces, runs, runs[::-1], {"kind": "threshold", "setting": [0.8, 0.6, 0.3, 0.25, 0.1]})
    assert rows["networks"].shape == (2, len(traces), 6)
    assert np.array_equal(rows["networks"], rows["old_networks"][::-1])
    direct = unfamiliar.episode(unfamiliar.Unaware(pilot.controller(pilot.load_run(tmp_path, 2)[0], 2)), traces[1],
                                "unchanged")
    assert rows["networks"][1][1].tolist() == direct
    report = real.analyse(rows, records)
    assert set(report["scores"]) == {"networks", "old_networks", "opponent", "old_opponent", "sim_hpa",
                                     "tuned_reactive_threshold", "static"}
    assert {"cost", "slo_failure", "pod_seconds"} <= set(report["totals"]["networks"]["huawei_public"])
    assert len(report["by_network"]) == 2 and report["against_old_networks"]["difference"] == pytest.approx(0)


# ------------------------------------------------------------------------------- seeds
def test_new_seeds_are_unused():
    mine = [range(real.SEED, real.SEED + 1), real.USUAL_SEEDS, real.NEAR_SEEDS, real.CHECK_SEEDS]
    assert all(960_000_000 <= block.start and block.stop <= 970_000_000 for block in mine)
    blocks = [pilot.TRAIN_SEEDS, pilot.DEV_SEEDS, pilot.TEST_SEEDS, retrain.DEV_SEEDS, retrain.CHECK_SEEDS,
              retrain.NEAR_SEEDS, range(recordings.SEED, recordings.SEED + 1), unfamiliar.SHIFT_SEEDS, *mine]
    taken = [(low, high) for table in (seeds2.RANGES, seeds3.RANGES) for low, high in table.values()]
    for i, block in enumerate(blocks):
        assert all(block.stop <= low or block.start > high for low, high in taken)
        assert all(block.stop <= other.start or other.stop <= block.start for other in blocks[:i])


def test_generated_check_traces_are_balanced_and_new():
    traces = real.generated_traces()
    assert len(traces) == 420 and all(sum(t.name == name for t in traces) == 60 for name in REGIMES)
    hashes = {t.sha256 for t in traces}
    earlier = {t.sha256 for t in (*retrain.traces("check"), *retrain.traces("dev"), *pilot.dev_traces(),
                                  *unfamiliar.shift_traces())}
    closed = workloads3.closed_sha256() | {t.sha256 for t, _ in evaluate.validation_entries()}
    assert len(hashes) == 420 and not hashes & (earlier | closed)
