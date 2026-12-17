"""Tests for the unfamiliar-conditions test (PLAN_UNFAMILIAR.md Section 8). Same command as the others."""
from __future__ import annotations

import gzip
import io
import json
import struct
import tarfile

import numpy as np
import pytest
import torch

from headroom import fast, finetune, pilot, recordings, retrain, unfamiliar
from rl import evaluate, seeds as seeds2
from rl.workloads import REGIMES
from rl3 import seeds as seeds3
from rl3 import workloads as workloads3
from sim import workloads
from sim.baselines import SimHPABaseline, StaticBaseline
from sim.config import SimulatorConfig
from sim.env import MicroserviceMeshEnv

DAYS = {46: 2, 47: 1, 48: 1}


# ------------------------------------------------------------------------------- made-up recordings
def write_world_cup(path, first: int, counts) -> None:
    """The site's format: big-endian, four 32-bit and four 8-bit fields per request."""
    times = first + np.repeat(np.arange(len(counts)), counts)
    path.write_bytes(gzip.compress(b"".join(struct.pack(">IIIIBBBB", t, 7, 8, 9, 0, 2, 1, 3) for t in times), 1))


def write_azure(path, rows_by_day) -> None:
    header = "HashOwner,HashApp,HashFunction,Trigger," + ",".join(map(str, range(1, 1441)))
    with tarfile.open(path, "w:xz", preset=0) as archive:
        for day, rows in rows_by_day.items():
            text = "\n".join([header] + [",".join([*key, *values]) for key, values in rows]) + "\n"
            info = tarfile.TarInfo(f"invocations_per_function_md.anon.d{day:02d}.csv")
            info.size = len(text.encode())
            archive.addfile(info, io.BytesIO(text.encode()))
        other = tarfile.TarInfo("function_durations_percentiles.anon.d01.csv")
        archive.addfile(other, io.BytesIO(b""))


def minutes(values) -> list[str]:
    return [str(int(v)) for v in np.broadcast_to(values, 1440)]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("recordings")
    rng = np.random.default_rng(1)
    write_world_cup(out / "wc_day46_1.gz", 897_000_000, rng.poisson(30, 1200))  # under 30 minutes: never used
    long = rng.poisson(40, 9000)
    long[4000:4100] = 0  # a gap
    write_world_cup(out / "wc_day46_2.gz", 897_010_000, long)
    write_world_cup(out / "wc_day47_1.gz", 897_100_000, rng.poisson(20, 2500))
    write_world_cup(out / "wc_day48_1.gz", 897_200_000, rng.poisson(20, 12_000))
    daily = 300 + 200 * np.sin(np.arange(1440) / 200)
    holes = [value if 600 <= i < 660 else "" for i, value in enumerate(minutes(daily))]
    rows = {1: [(("owner-a", "app", "busy", "http"), minutes(daily)), (("owner-a", "app", "small", "http"), minutes(150)),
                (("owner-a", "app", "cron", "timer"), minutes(9000)), (("owner-b", "app", "quiet", "http"), minutes(99)),
                (("owner-c", "app", "holes", "http"), holes)],
            2: [(("owner-a", "app", "busy", "http"), minutes(50)), (("owner-d", "app", "late", "http"), minutes(120)),
                (("owner-e", "app", "queue", "queue"), minutes(5000))]}
    write_azure(out / recordings.AZURE_FILE, rows)
    return out


@pytest.fixture(scope="module")
def built(folder):
    return recordings.build(folder, DAYS, owners=10)


def test_windows_are_the_same_when_built_again(folder, built):
    records, values = recordings.build(folder, DAYS, owners=10)
    assert records == built[0]
    assert all(np.array_equal(a, b) for a, b in zip(values, built[1]))
    assert json.loads(json.dumps(records)) == records


def test_world_cup_windows_do_not_overlap_or_cross_a_gap(folder, built):
    chosen = [r for r in built[0] if r["source"] == "world_cup"]
    by_day = {day: [r for r in chosen if r["unit"] == str(day)] for day in DAYS}
    assert {r["file"] for r in by_day[46]} == {"wc_day46_2.gz"}
    assert len(by_day[47]) == 1 and 1 <= len(by_day[46]) <= 3 and 1 <= len(by_day[48]) <= 3
    for day, records in by_day.items():
        counts = recordings.read_world_cup(folder / records[0]["file"])[1]
        starts = sorted(r["start"] for r in records)
        assert all(b - a >= recordings.WINDOW for a, b in zip(starts, starts[1:]))
        for start in starts:
            window = counts[start:start + recordings.WINDOW]
            assert len(window) == recordings.WINDOW and window.reshape(30, 60).sum(1).min() > 0


def test_world_cup_files_are_read_as_documented(tmp_path):
    counts = np.array([5, 0, 3, 2, 0, 0, 7, 4])
    write_world_cup(tmp_path / "day.gz", 897_000_000, counts)
    first, found = recordings.read_world_cup(tmp_path / "day.gz")
    assert first == 897_000_001 and found.tolist() == [0, 3, 2, 0, 0, 7]


def test_a_file_with_impossible_times_is_refused(tmp_path):
    rows = [struct.pack(">IIIIBBBB", t, 7, 8, 9, 0, 2, 1, 3) for t in (897_000_000, 897_000_001, 897_400_000)]
    (tmp_path / "day.gz").write_bytes(gzip.compress(b"".join(rows)))
    with pytest.raises(ValueError, match="more than two days"):
        recordings.read_world_cup(tmp_path / "day.gz")


def test_azure_windows_follow_the_rules(built):
    chosen = {r["unit"]: r for r in built[0] if r["source"] == "azure"}
    assert set(chosen) == {"owner-a", "owner-c", "owner-d"}  # b is too quiet, e has no http function
    assert chosen["owner-a"]["function"] == "busy" and chosen["owner-a"]["day"] == 1
    assert 600 <= chosen["owner-c"]["start"] <= 630  # only minutes 600 to 659 were recorded
    assert all(0 <= r["start"] <= 1410 for r in chosen.values())


def test_azure_stops_at_the_wanted_number_of_owners(folder):
    records, _ = recordings.build(folder, DAYS, owners=2)
    assert sum(r["source"] == "azure" for r in records) == 2


def test_a_known_shape_gives_the_expected_trace():
    rates = np.array([10.0, 10, 20, 40, 40, 20] * 5)  # one per minute
    curve = recordings.rate_curve(rates, 60, 500.0)
    assert curve.shape == (1800,) and retrain.sustained_peak(curve) == pytest.approx(500.0)
    centres = np.arange(30) * 60 + 30
    assert np.allclose(curve[centres] / curve[centres[0]], np.interp(centres + 0.5, centres, rates) / 10.0, rtol=1e-3)
    draws = np.array([recordings.draw_counts(curve, np.random.default_rng(i)) for i in range(400)])
    assert np.array_equal(draws, np.round(draws)) and draws.min() >= 0
    assert draws.mean(0) == pytest.approx(curve, rel=0.12)
    assert draws.var(0).mean() == pytest.approx(curve.mean(), rel=0.03)


def test_levels_cover_the_planned_range(built):
    assert all(100 <= r["peak"] <= 800 for r in built[0])
    peaks = [recordings.level(recordings.stream("world_cup", "46", i)) for i in range(2000)]
    assert min(peaks) < 110 and max(peaks) > 790 and np.mean(peaks) == pytest.approx(450, abs=15)


def test_every_window_is_recorded_with_its_hash(built):
    for record, values in zip(*built):
        trace = recordings.as_trace(record, values)
        assert trace.sha256 == record["sha256"] and trace.values.shape == (1800,)


# ------------------------------------------------------------------------------- changed simulator
def test_default_setting_gives_the_existing_costs_exactly():
    agent = pilot.build_agent("m4_gatv2_gru", torch.Generator().manual_seed(0))
    trace = retrain.traces("dev")[3]
    expected, metrics = evaluate.episode_cost(pilot.controller(agent, 0), trace, 0)
    row = unfamiliar.episode(unfamiliar.Unaware(pilot.controller(agent, 0)), trace, "unchanged")
    assert row[0] == expected and row[4] == metrics["total_pod_seconds"]


def test_each_setting_changes_one_field_and_the_planned_limit():
    default, limits = SimulatorConfig(), {}
    for name, config in unfamiliar.SETTINGS.items():
        changed = [f for f in vars(default) if getattr(default, f) != getattr(config, f)]
        assert len(changed) == (0 if name == "unchanged" else 1), name
        calls = config.call_multiplicity
        per_request = sum(calls[0][j] * calls[j][4] for j in (1, 2, 3))
        limits[name] = round(config.service_rate[4] * config.capacity_multiplier / per_request)
    assert limits == {"unchanged": 333, "slower_start": 333, "slower_pods": 267, "heavier_database": 267,
                      "lighter_database": 417}
    assert unfamiliar.SETTINGS["slower_start"].boot_seconds == (40,) * 5


def test_each_setting_changes_the_cost():
    trace = workloads.step_jump(base_rate=100.0, jump_rate=320.0)
    costs = {name: unfamiliar.episode(SimHPABaseline(), trace, name)[0] for name in unfamiliar.SETTINGS}
    assert len({round(cost, 6) for cost in costs.values()}) == len(costs)


def test_no_setting_changes_how_the_inputs_are_scaled():
    trace = workloads.constant(rate=150.0).values
    default = MicroserviceMeshEnv(traffic_trace=trace)
    for config in unfamiliar.SETTINGS.values():
        env = MicroserviceMeshEnv(traffic_trace=trace, config=config)
        for scale in ("_mu", "_r_max", "_q_max"):
            assert np.array_equal(getattr(env, scale), getattr(default, scale))
        assert config.cooldown_control_steps == SimulatorConfig().cooldown_control_steps


def test_networks_run_under_every_setting_without_being_told():
    agent = pilot.build_agent("m4_gatv2_gru", torch.Generator().manual_seed(0))
    trace = retrain.traces("dev")[0]
    with pytest.raises(ValueError, match="default"):
        unfamiliar.episode(pilot.controller(agent, 0), trace, "slower_start")
    seen = []

    class Spy(StaticBaseline):
        def propose(self, observation, config, step_index):
            seen.append(config)
            return super().propose(observation, config, step_index)

    for name in unfamiliar.SETTINGS:
        assert unfamiliar.episode(unfamiliar.Unaware(pilot.controller(agent, 0)), trace, name)[0] > 0
        unfamiliar.episode(unfamiliar.Unaware(Spy()), trace, name)
    assert set(seen) == {SimulatorConfig()}


def test_the_rule_matches_both_existing_versions():
    for i in (1, 6, 12):
        trace = retrain.traces("dev")[i]
        rule = unfamiliar.Rule((0.85, 0.75, 0.85, 0.85), 0.10)
        assert unfamiliar.episode(rule, trace, "unchanged")[0] == pytest.approx(
            fast.hpa(trace.values, (0.85, 0.75, 0.85, 0.85), 0.10).cost, rel=1e-9)
        for name in unfamiliar.SETTINGS:
            assert unfamiliar.episode(unfamiliar.Rule((0.7,) * 4, 0.10), trace, name) == \
                unfamiliar.episode(SimHPABaseline(0.7), trace, name)


# ------------------------------------------------------------------------------- analysis
def test_known_scores_give_the_known_answer():
    sources = ["a"] * 5 + ["b"] * 2
    units = ["a1", "a1", "a2", "a3", "a3", "b1", "b2"]
    one = np.array([-3.0, -1.0, -4.0, 0.0, 0.0, 2.0, 4.0])  # unit means: a -2, -4, 0; b 2, 4
    result = unfamiliar.estimate(np.array([one - 0.5, one + 0.5]), sources, units, 0.95)
    assert result["difference"] == pytest.approx((-2 + 3) / 2)
    traces = (4 / 3 + 2 / 2) / 4  # a quarter of the summed squared standard errors
    networks = 0.5 / 2
    assert result["standard_error"] == pytest.approx((traces + networks) ** 0.5)
    half = 1.959964 * result["standard_error"]
    assert result["interval"] == pytest.approx([0.5 - half, 0.5 + half], rel=1e-5)
    assert result["by_source"]["a"]["difference"] == pytest.approx(-2)


@pytest.mark.parametrize("interval, primary, secondary", [
    ([-0.3, -0.1], "the win holds on these two recordings", "ahead"),
    ([-0.3, 0.1], "not shown", "unclear"), ([-0.3, 0.0], "not shown", "unclear"),
    ([0.1, 0.3], "the win does not hold: the tuned rule is better on these recordings", "behind")])
def test_verdicts_follow_the_plan(interval, primary, secondary):
    assert unfamiliar.verdict(interval) == primary
    assert unfamiliar.verdict(interval, secondary=True) == secondary


def test_the_interval_covers_the_truth_about_95_percent_of_the_time():
    rng, hits = np.random.default_rng(0), 0
    sources = ["a"] * 99 + ["b"] * 165
    units = [f"a{i // 3}" for i in range(99)] + [f"b{i}" for i in range(165)]
    for _ in range(600):
        shared = np.concatenate([np.repeat(rng.normal(0, 0.05, 33), 3) + rng.normal(0, 0.03, 99),
                                 rng.normal(0, 0.06, 165)])
        low, high = unfamiliar.estimate(shared + rng.normal(0, 0.003, (10, 1)), sources, units, 0.95)["interval"]
        hits += low <= 0 <= high
    assert 0.92 <= hits / 600 <= 0.98


def test_retuning_never_scores_a_unit_with_a_rule_tuned_on_it():
    units = ["a1", "a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4"]
    sources = ["a"] * 5 + ["b"] * 4
    half = unfamiliar.halves(sources, units)
    assert all(len({half[i] for i, u in enumerate(units) if u == unit}) == 1 for unit in set(units))
    assert all({h for h, s in zip(half, sources) if s == source} == {0, 1} for source in "ab")
    scores = np.zeros((2, 9))
    scores[0] = np.where(np.array(half) == 0, -1.0, 5.0)  # setting 0 is best on half 0 and bad on half 1
    chosen, picked = unfamiliar.cross_tuned(scores, sources, units, half)
    assert picked == [1, 0] and np.array_equal(chosen, np.where(np.array(half) == 0, 0.0, 5.0))


def test_the_rule_grid_is_the_one_used_before():
    grid = unfamiliar.rule_grid()
    assert len(grid) == 1388
    traces = retrain.traces("dev")[:7]
    best = min((float(retrain.ratios(lambda v: fast.hpa(v, t, tol), traces).mean()), t, tol) for t, tol in grid)
    earlier = retrain.tune_rule(traces)
    assert (earlier["score"], earlier["targets"], earlier["tolerance"]) == (best[0], list(best[1]), best[2])


# ------------------------------------------------------------------------------- seeds and the lock
def test_new_seeds_and_runs_are_unused():
    blocks = [pilot.TRAIN_SEEDS, pilot.DEV_SEEDS, pilot.TEST_SEEDS, retrain.DEV_SEEDS, retrain.CHECK_SEEDS,
              retrain.NEAR_SEEDS, range(recordings.SEED, recordings.SEED + 1), unfamiliar.SHIFT_SEEDS]
    taken = [(low, high) for table in (seeds2.RANGES, seeds3.RANGES) for low, high in table.values()]
    for i, block in enumerate(blocks):
        assert all(block.stop <= low or block.start > high for low, high in taken)
        assert all(block.stop <= other.start or other.stop <= block.start for other in blocks[:i])
    assert unfamiliar.NETWORKS == (3, 4, 5, 6, 7, 8, 9, 11, 13, 14)
    episodes = lambda run: {s for i in range(12) for s, _ in retrain.round_episodes(retrain.Settings(), run, i)}
    earlier = {pilot.train_seed(run, e) for run in (0, 1, 2, 10) for e in range(672)} | episodes(12)
    earlier |= {finetune.episode_seed(run, i) for run in (0, 1, 2, 11) for i in range(1540)}
    for run in unfamiliar.NETWORKS:
        mine = episodes(run)
        assert len(mine) == 1008 and not mine & earlier
        earlier |= mine


def test_changed_simulator_traces_are_balanced_and_new():
    traces = unfamiliar.shift_traces()
    assert len(traces) == 140 and all(sum(t.name == name for t in traces) == 20 for name in REGIMES)
    hashes = {t.sha256 for t in traces}
    earlier = {t.sha256 for t in (*retrain.traces("check"), *retrain.traces("dev"), *pilot.dev_traces())}
    closed = workloads3.closed_sha256() | {t.sha256 for t, _ in evaluate.validation_entries()}
    assert len(hashes) == 140 and not hashes & (earlier | closed)


def test_scoring_needs_the_published_lock_and_runs_once(tmp_path):
    files = {"a.txt": tmp_path / "a.txt", "b.txt": tmp_path / "b.txt"}
    for path in files.values():
        path.write_text("as locked")
    lock, result = tmp_path / "lock.json", tmp_path / "result.json"
    ready = lambda published: unfamiliar.require_ready(lock, result, files, published)
    with pytest.raises(FileNotFoundError):
        ready(None)
    lock.write_text(json.dumps({"sha256": unfamiliar.hashes(files)}))
    with pytest.raises(RuntimeError, match="not on GitHub's main"):
        ready(None)
    with pytest.raises(RuntimeError, match="not on GitHub's main"):
        ready(lock.read_bytes() + b" ")
    ready(lock.read_bytes())
    files["b.txt"].write_text("as locked.")
    with pytest.raises(RuntimeError, match="b.txt"):
        ready(lock.read_bytes())
    files["b.txt"].write_text("as locked")
    with pytest.raises(RuntimeError, match="different files"):
        unfamiliar.require_ready(lock, result, {"a.txt": files["a.txt"]}, lock.read_bytes())
    result.write_text("{}")
    with pytest.raises(FileExistsError):
        ready(lock.read_bytes())


# ------------------------------------------------------------------------------- a full rehearsal
@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory, built):
    """The whole scoring on untrained networks and made-up recordings, so it says nothing about the real test."""
    out = tmp_path_factory.mktemp("networks")
    for run in (1, 2):
        agent = pilot.build_agent("m4_gatv2_gru", torch.Generator().manual_seed(run))
        torch.save(agent.state_dict(), out / f"run{run}.pt")
        (out / f"run{run}.json").write_text(json.dumps({
            "settings": {"model_id": "m4_gatv2_gru"}, "parameters_sha256": pilot.parameters_sha256(agent)}))
    records, values = built
    windows = [recordings.as_trace(r, v) for r, v in zip(records, values)]
    inputs = unfamiliar.Inputs(records, windows, unfamiliar.shift_traces()[:8], [(out, 1), (out, 2)], [],
                               grid=unfamiliar.rule_grid()[:5], single=unfamiliar.SINGLE_TARGETS[20:23])
    return inputs, unfamiliar.measure(inputs)


def test_rehearsal_scores_match_a_direct_run(rehearsal):
    inputs, rows = rehearsal
    folder, run = inputs.networks[1]
    controller = unfamiliar.Unaware(pilot.controller(pilot.load_run(folder, run)[0], run))
    assert rows["real"]["networks"][1][2].tolist() == unfamiliar.episode(controller, inputs.windows[2], "unchanged")
    assert rows["slower_pods"]["networks"][1][3].tolist() == \
        unfamiliar.episode(controller, inputs.shifted[3], "slower_pods")
    assert rows["lighter_database"]["static"][0][4].tolist() == \
        unfamiliar.episode(StaticBaseline(), inputs.shifted[4], "lighter_database")
    targets, tolerance = inputs.grid[3]
    trace = inputs.windows[1]
    direct = np.log(fast.hpa(trace.values, targets, tolerance).cost / fast.hold(trace.values).cost)
    assert rows["real"]["retuning"][3][1] == pytest.approx(direct, rel=1e-12)
    rule = unfamiliar.Rule((inputs.single[2],) * 4, 0.10)
    cost = unfamiliar.episode(rule, inputs.shifted[5], "slower_start")[0]
    static = unfamiliar.episode(StaticBaseline(), inputs.shifted[5], "slower_start")[0]
    assert rows["slower_start"]["retuning"][2][5] == pytest.approx(np.log(cost / static), rel=1e-12)


def test_rehearsal_report_holds_everything_the_plan_promises(rehearsal):
    inputs, rows = rehearsal
    report = unfamiliar.report(inputs, rows)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    primary = report["primary"]
    sources = [r["source"] for r in inputs.records]
    units = [r["unit"] for r in inputs.records]
    score = {name: np.log(rows["real"][name][:, :, 0] / rows["real"]["static"][:, :, 0])
             for name in ("networks", "tuned_rule")}
    expected = unfamiliar.estimate(score["networks"] - score["tuned_rule"], sources, units, 0.95)
    assert primary["against_tuned_rule"] == {**expected, "verdict": unfamiliar.verdict(expected["interval"])}
    assert set(primary["against_tuned_rule"]["by_source"]) == {"world_cup", "azure"}
    assert len(primary["by_network"]) == 2
    assert np.mean(primary["by_network"]) == pytest.approx(expected["difference"])
    assert set(primary["by_steadiness"]) == {"steady", "unsteady"}
    assert sum(part["windows"] for part in primary["by_steadiness"].values()) == len(inputs.records)
    for name in ("networks", "tuned_rule", "sim_hpa", "tuned_reactive_threshold", "static", "planner"):
        assert name in primary["scores"]
        assert {"cost", "slo_failure", "pod_seconds"} <= set(primary["totals"][name]["azure"])
    assert "against_retuned_rule" in primary and len(primary["retuned_rule"]) == 2
    assert set(report["secondary"]) == set(unfamiliar.SETTINGS)
    for name, part in report["secondary"].items():
        assert part["against_tuned_rule"]["level"] == (0.95 if name == "unchanged" else 0.9875)
        assert part["against_tuned_rule"]["verdict"] in ("ahead", "behind", "unclear")
        assert "against_retuned_rule" in part and "planner" not in part["scores"]


def test_long_silences_and_bursts_break_no_controller():
    values = np.zeros(1800)
    values[900:960], values[1500:] = 800.0, 5.0
    made_up = [workloads.WorkloadTrace("silence", {}, values), workloads.WorkloadTrace("nothing", {}, np.zeros(1800))]
    agent = pilot.build_agent("m4_gatv2_gru", torch.Generator().manual_seed(0))
    for trace in made_up:
        for name in unfamiliar.SETTINGS:
            for controller in (unfamiliar.Unaware(pilot.controller(agent, 0)), unfamiliar.Rule(*unfamiliar.TUNED),
                               *(unfamiliar.make(kind) for kind in ("static", "sim_hpa", "tuned_reactive_threshold"))):
                row = unfamiliar.episode(controller, trace, name)
                assert np.isfinite(row).all() and row[0] > 0
        job = ("planner", None, trace.name, trace.values, "unchanged")
        assert unfamiliar._run(job)[0] > 0
        assert np.isfinite(unfamiliar._tune_window((trace.values, unfamiliar.rule_grid()[::100]))).all()


def test_hidden_files_are_not_part_of_the_lock(tmp_path):
    for name in (".DS_Store", "wc_day46_1.gz", "windows.npz"):
        (tmp_path / name).write_text("x")
    assert set(unfamiliar.downloads(tmp_path)) == {"recordings/wc_day46_1.gz", "recordings/windows.npz"}
