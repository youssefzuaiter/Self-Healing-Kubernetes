"""Tests for the cluster test (PLAN_CLUSTER.md Section 9). None of them needs a running cluster.

    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B -m pytest -q -p no:cacheprovider cluster/check_cluster.py
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cluster import analyse, bridge, run
from headroom import unfamiliar
from rl.workloads import REGIMES
from sim.config import SimulatorConfig
from sim.env import MicroserviceMeshEnv
from sim.runner import run_episode
from sim.workloads import WorkloadTrace

CONFIG = SimulatorConfig()
HERE = Path(__file__).parent


def rough_trace(seed: int, high: float = 900.0, seconds: int = 1800) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.repeat(rng.uniform(50, high, seconds // 60), 60).round()


def as_rows(info: dict, first: int) -> list[dict]:
    """The simulator's seconds in the format of the collector."""
    s, ages, out = info["substeps"], np.arange(5.0), []
    for t in range(5):
        out.append({"Second": first + t, "DatabaseQueue": s["queue_start"][t, 4], "Missing": 0, "Services": {
            name: {"New": s["arrivals_new"][t, i], "Retry": s["arrivals_retry"][t, i], "Done": s["completed"][t, i],
                   "Overflow": s["overflow"][t, i], "Timeout": s["timeout"][t, i], "Queue": s["queue_end"][t, i],
                   "Wait": s["served_by_age"][t, i] @ ages, "Ready": int(s["ready"][t, i]),
                   "Pending": int(s["pending"][t, i]), "Terminating": int(s["terminating"][t, i])}
            for i, name in enumerate(bridge.NAMES)}})
    return out


def state_of(env: MicroserviceMeshEnv) -> dict:
    return {"Services": {name: {"Ready": int(env.ready[i]), "Pending": int(env.pending[i]),
                                "Terminating": int(env.terminating[i])} for i, name in enumerate(bridge.NAMES)}}


class SimulatedCluster:
    """The simulator behind the bridge's view of the cluster. Every scaling call takes effect at once."""

    def __init__(self, counts: np.ndarray, begin: int = 1000) -> None:
        self.env = MicroserviceMeshEnv(counts.astype(float))
        self.env.reset(seed=0)
        self.begin, self.targets, self.info, self.cost = begin, self.env.desired[:4], None, 0.0

    def rows(self, first: int, need: int) -> bridge.Reply:
        if need >= self.begin:  # the step decided last time has now passed
            change = self.targets - self.env.desired[:4]
            _, reward, _, _, self.info = self.env.step(self.env.shield.approve(tuple(change.tolist())))
            self.cost -= reward
        rows = [] if self.info is None else as_rows(self.info, need - 4)
        return bridge.Reply(float(need + 1), need, [r for r in rows if r["Second"] >= first], state_of(self.env))

    def clock(self) -> float:
        return float(self.begin + self.env.time)

    def wait_until(self, moment: float) -> None: pass

    def scale(self, targets: dict[str, int]) -> list[str]:
        for name, number in targets.items():  # one step may send two calls: first down, then up
            self.targets[bridge.NAMES.index(name)] = number
        return []


class SlowCollector:
    """Answers like the real collector: after a second at most, finished or not. Time is made up."""

    def __init__(self, begin: int, silent: range = range(0)) -> None:
        self.now, self.begin, self.silent = begin - 3.0, begin, silent

    def clock(self) -> float:
        return self.now

    def wait_until(self, moment: float) -> None:
        self.now = max(self.now, moment)

    def rows(self, first: int, need: int) -> bridge.Reply:
        self.now = min(self.now + 1.0, max(self.now, need + 1.1))
        if int(self.now) in self.silent:
            raise OSError("no answer")
        closed = int(self.now - 0.1) - 1
        services = {n: dict.fromkeys(("New", "Retry", "Done", "Overflow", "Timeout", "Queue", "Wait", "Pending",
                                      "Terminating"), 0) | {"Ready": 2} for n in bridge.NAMES}
        rows = [{"Second": s, "DatabaseQueue": 0, "Missing": 0, "Services": services} for s in range(first, closed + 1)]
        return bridge.Reply(self.now, closed, rows, {"Services": services})

    def scale(self, targets: dict[str, int]) -> list[str]:
        return []


# ------------------------------------------------------------------------------ 1 to 3: the bridge
def test_there_is_one_decision_every_five_seconds():
    records = bridge.drive(SlowCollector(1000), run.Listed({}), 1000, 12)
    assert [r["decided"] for r in records] == pytest.approx([1000.1 + 5 * k for k in range(12)])
    assert max(r["age"] for r in records) < 0.2


def test_a_silent_collector_delays_no_later_decision():
    records = bridge.drive(SlowCollector(1000, range(1015, 1022)), run.Listed({}), 1000, 12)
    assert [int(r["decided"]) for r in records] == [1000 + 5 * k for k in range(12)]
    assert [r["step"] for r in records if r["age"] > 1.5] == [3, 4]


@pytest.mark.parametrize("seed", range(4))
def test_counters_give_exactly_the_simulators_observation(seed):
    env, rng = MicroserviceMeshEnv(rough_trace(seed)), np.random.default_rng(seed)
    first, _ = env.reset(seed=0)
    desk = bridge.Desk()
    assert np.array_equal(desk.observe(None, state_of(env)), first["node_features"])
    seen = set()
    for k in range(360):
        token = env.shield.approve(tuple(int(v) for v in rng.integers(-1, 3, 4)))
        desk.record(token.deltas)
        observation, _, _, _, info = env.step(token)
        assert np.array_equal(desk.observe(as_rows(info, 5 * k), state_of(env)), observation["node_features"])
        seen |= {name for name in ("overflow", "timeout") if info["substeps"][name].any()}
    assert seen == {"overflow", "timeout"}  # the hard cases were part of the test


@pytest.mark.parametrize("seed", range(4))
def test_the_bridge_approves_what_the_simulators_shield_approves(seed):
    env, rng = MicroserviceMeshEnv(rough_trace(seed)), np.random.default_rng(100 + seed)
    env.reset(seed=0)
    desk, changed = bridge.Desk(), 0
    for _ in range(360):
        raw = rng.uniform(-3, 4, 4) if rng.random() < 0.9 else [math.nan] * 4
        desk.observe(None, state_of(env))
        token = env.shield.approve(raw)
        assert desk.decide(raw) == token.deltas
        changed += token.deltas != tuple(np.clip(np.round(np.nan_to_num(raw)), -1, 2).astype(int))
        env.step(token)
        assert np.array_equal(desk.desired, env.desired) and np.array_equal(desk.cooldown, env.cooldown)
    assert changed > 50  # limits, quota and cooldown were at work


def test_no_proposal_breaks_a_limit_even_when_the_cluster_lags():
    rng, wrong = np.random.default_rng(5), [None, "up", [1, 2], [True] * 4, [math.inf] * 4, [[1] * 4], {}, [None] * 4]
    desk, busy = bridge.Desk(), 0
    for k in range(20_000):
        ready = np.minimum(rng.integers(0, 11, 5), desk.desired + rng.integers(0, 2, 5))
        stopping = rng.integers(0, 3, 5) * (rng.random(5) < 0.3)
        desk.observe(None, {"Services": {name: {"Ready": int(ready[i]), "Pending": 0, "Terminating": int(stopping[i])}
                                         for i, name in enumerate(bridge.NAMES)}})
        before, cooldown = desk.desired.copy(), desk.cooldown.copy()
        raw = wrong[k % len(wrong)] if k % 10 == 0 else rng.choice([-1e9, -1, 0, 1, 2, 7, 1e300], 4)
        deltas = np.array(desk.decide(raw) + (0,))
        assert np.array_equal(desk.desired, before + deltas)
        assert np.all((desk.desired >= 1) & (desk.desired <= (10, 10, 10, 10, 1)))
        assert not np.any((deltas < 0) & (cooldown > 0))
        if deltas.max() > 0:
            busy += 1
            pending = np.maximum(before - ready, 0)
            cancelled = np.minimum(pending, np.maximum(-deltas, 0))
            assert (ready + pending - cancelled + stopping).sum() + deltas[deltas > 0].sum() <= 28
    assert busy > 1000


@pytest.mark.parametrize("name", ["rule", "ppo", "copying"])
def test_a_whole_episode_through_the_bridge_is_the_simulators_episode(name):
    counts = run.request_times(1, rough_trace(9, 500.0))[0]
    cluster = SimulatedCluster(counts)
    records = bridge.drive(cluster, run.controller(name), cluster.begin, 360)
    cluster.rows(0, cluster.begin + 1799)  # the last step
    metrics = run_episode(run.controller(name), WorkloadTrace("x", {}, counts.astype(float)))["metrics"]
    assert cluster.cost == pytest.approx(-metrics["total_reward"], rel=1e-12)
    assert sum(abs(v) for r in records for v in r["deltas"]) == metrics["total_scaling_events"] > 0
    assert max(r["age"] for r in records) == 0 and not any(r["errors"] for r in records)


# ------------------------------------------------------------------------------ 4: the cost
def test_the_cost_of_the_simulators_own_numbers_is_the_simulators_cost():
    env, rng = MicroserviceMeshEnv(rough_trace(3)), np.random.default_rng(3)
    env.reset(seed=0)
    total, parts, rows, deltas = 0.0, np.zeros(4), [], []
    for _ in range(360):
        token = env.shield.approve(tuple(int(v) for v in rng.integers(-1, 3, 4)))
        _, reward, _, _, info = env.step(token)
        total -= reward
        c = info["reward_components"]
        parts += (2 * c["slo_violation"], 5 * c["failure_cost"], 0.5 * c["resource_cost"], 0.2 * c["scaling_cost"])
        rows.append(info["substeps"])
        deltas.append(token.deltas)
    join = {key: np.concatenate([r[key] for r in rows]) for key in ("e2e_latency_ms", "e2e_failure", "occupancy")}
    got = analyse.cost(join["e2e_latency_ms"], join["e2e_failure"], join["occupancy"], np.array(deltas))
    assert got["total"] == pytest.approx(total, rel=1e-12)
    assert [got[k] for k in ("latency", "failure", "pods", "scaling")] == pytest.approx(parts.tolist(), rel=1e-12)
    # The simulator's formulas, applied to rows in the collector's format, give the same two series.
    seconds = [row for i, r in enumerate(rows) for row in as_rows({"substeps": r}, 5 * i)]
    latency, failure = analyse.formulas(bridge.substeps(seconds))
    assert np.allclose(latency, join["e2e_latency_ms"], rtol=1e-12)
    assert np.allclose(failure, join["e2e_failure"], rtol=0, atol=1e-12)


def test_requests_count_in_the_second_they_end():
    planned = np.array([0, 100_000, 900_000, 1_200_000, 2_000_000, 2_100_000, 4_900_000], dtype=np.uint32)
    latency = np.array([50_000, 150_000, 200_000, 100_000, 400_000, 500_000, 200_000], dtype=np.uint32)
    status = np.array([1, 1, 1, 4, 2, 5, 1], dtype=np.uint8)
    mean, failed = analyse.outcomes(planned, latency, status, 5)
    assert mean[:2].tolist() == [100.0, 200.0] and np.isnan(mean[2:]).all()  # the last one ends after the run
    assert failed.tolist() == [0.0, 0.5, 1.0, 0.0, 0.0]
    parts = analyse.cost(mean, failed, np.full(5, 28), np.array([(2, -1, 0, 1)]))
    assert parts["latency"] == pytest.approx(2 * 3 * 5 / 5)  # three seconds without a success are at the cap
    assert parts["failure"] == pytest.approx(5 * 1.5 / 5) and parts["pods"] == 0.5
    assert parts["scaling"] == pytest.approx(0.2 * 4 / 8)


# ------------------------------------------------------------------------------ 5 and 6: traffic
def test_requests_are_the_same_when_built_again():
    values = rough_trace(1)
    counts, times = run.request_times(980_000_123, values)
    again = run.request_times(980_000_123, values)
    other = run.request_times(980_000_124, values)
    assert np.array_equal(counts, again[0]) and np.array_equal(times, again[1]) and times.dtype == np.uint32
    assert not np.array_equal(counts, other[0])
    assert np.array_equal(np.bincount(times // 1_000_000, minlength=1800), counts) and np.all(np.diff(times) >= 0)
    assert abs(counts.sum() - values.sum()) < 5 * math.sqrt(values.sum())
    inside = (times % 1_000_000) / 1e6
    assert abs(inside.mean() - 0.5) < 0.005 and abs(inside.std() - 12 ** -0.5) < 0.005


def test_traces_are_chosen_by_the_rule_of_the_plan():
    asked = []

    def gap(seed, regime):
        asked.append(seed)
        assert regime == REGIMES[(seed - 980_000_000) % 7]
        return (0.0999, -0.10, 0.2)[(seed // 7) % 3]

    chosen = run.choose(gap)
    main, noise = chosen["main"], chosen["noise"]
    assert len(main) == 14 and all(sum(t["type"] == r for t in main) == 2 for r in REGIMES)
    assert all(abs(t["gap"]) >= 0.10 for t in main)
    assert [t["type"] for t in noise] == ["constant", "flash_crowd", "db_bottleneck", "seeded_bursty_poisson"]
    seeds = [t["seed"] for t in main + noise]
    assert len(set(seeds)) == 18 and min(seeds) >= 980_000_000
    assert min(t["seed"] for t in noise) > max(t["seed"] for t in main) == max(asked)
    for regime in REGIMES:  # no earlier seed of the type was passed over
        mine = [s for s in asked if REGIMES[(s - 980_000_000) % 7] == regime]
        assert [s for s in mine if abs((0.0999, -0.10, 0.2)[(s // 7) % 3]) >= 0.10] == [
            t["seed"] for t in main if t["type"] == regime]
    assert min(run.CHECK_SEEDS) > 980_100_000


# ------------------------------------------------------------------------------ 7: refusing to run
def test_runs_refuse_without_the_published_lock(tmp_path):
    files = {}
    for name in ("a", "b"):
        files[name] = tmp_path / name
        files[name].write_text(name * 50)
    lock = tmp_path / "lock.json"
    with pytest.raises(FileNotFoundError):
        run.require_lock(lock, files, None)
    lock.write_text(json.dumps({"sha256": unfamiliar.hashes(files), "versions": run.versions()}))
    with pytest.raises(RuntimeError, match="not on GitHub"):
        run.require_lock(lock, files, None)
    with pytest.raises(RuntimeError, match="not on GitHub"):
        run.require_lock(lock, files, lock.read_bytes() + b"\n")
    run.require_lock(lock, files, lock.read_bytes())
    files["b"].write_text("b" * 49 + "c")
    with pytest.raises(RuntimeError, match="changed since the lock.*b"):
        run.require_lock(lock, files, lock.read_bytes())


def test_runs_refuse_other_versions_than_the_locked_ones(tmp_path):
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"sha256": {}, "versions": run.versions() | {"torch": "2.16.0"}}))
    with pytest.raises(RuntimeError, match="torch.*2.16.0"):
        run.require_lock(lock, {}, lock.read_bytes())


@pytest.mark.parametrize("wrong, words", [({"passed": False}, "has not passed"), ({"image": "older"}, "older")])
def test_the_lock_needs_all_three_checks_with_the_present_image(tmp_path, monkeypatch, wrong, words):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    monkeypatch.setattr(run, "LOCK", tmp_path / "lock.json")
    monkeypatch.setattr(run, "choose", lambda gap: pytest.fail("the traces were chosen"))
    for number in (1, 2, 3):
        good = {"passed": True, "image": run.image_tag()}
        (tmp_path / f"check{number}.json").write_text(json.dumps(good | (wrong if number == 2 else {})))
    with pytest.raises(RuntimeError, match=words):
        run.make_lock()
    assert not run.LOCK.exists()


@pytest.mark.parametrize("action", ["noise", "main"])
def test_long_runs_first_bring_the_cluster_to_its_settings(monkeypatch, action):
    """After a restart of Docker the node has lost its connection setting, and nothing else would notice."""
    done = []
    cluster = WholeCluster()
    for name, value in (("on_power", lambda: True), ("wait_for_quiet", lambda: None), ("published_lock", lambda: b""),
                        ("require_lock", lambda *a: {}), ("locked_files", dict),
                        ("start", lambda c: done.append("start")), ("running_image", lambda c: done.append("image")),
                        ("noise_runs", lambda c, lock: done.append("noise")),
                        ("main_runs", lambda c, lock, hours: done.append("main"))):
        monkeypatch.setattr(run, name, value)
    monkeypatch.setattr(bridge, "Cluster", lambda: cluster)
    monkeypatch.setattr("sys.argv", ["run", action])
    assert run.main() == 0 and done == ["start", "image", action]


def kubeconfig(path: Path, name: str, server: str) -> Path:
    path.write_text(json.dumps({"apiVersion": "v1", "kind": "Config", "current-context": name,
                                "clusters": [{"name": name, "cluster": {"server": server}}], "users": [],
                                "contexts": [{"name": name, "context": {"cluster": name, "user": name}}]}))
    return path


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="needs kubectl")
def test_another_cluster_is_refused(tmp_path):
    good = kubeconfig(tmp_path / "good", "kind-autoscaler-test", "https://127.0.0.1:5000")
    bridge.Cluster(good).check_settings()
    for name, server in (("docker-desktop", "https://127.0.0.1:6443"), ("kind-other", "https://127.0.0.1:5000"),
                         ("kind-autoscaler-test", "https://example.com:6443")):
        with pytest.raises(RuntimeError, match="refus"):
            bridge.Cluster(kubeconfig(tmp_path / "bad", name, server)).check_settings()
    with pytest.raises(RuntimeError, match="refus"):
        bridge.Cluster(tmp_path / "missing").check_settings()
    command = bridge.Cluster(good).command("get", "pods")
    assert command[1:5] == ["--kubeconfig", str(good), "--context", "kind-autoscaler-test"]


# ------------------------------------------------------------------------------ 8 and 11: analysis and order
def made_up(agree: int, pods: float = 2.0, level: float = 1.0) -> list[dict]:
    rows = []
    for i in range(14):
        for name, cost, seconds in (("rule", 100.0, 1000.0), ("ppo", 125.0, 2000.0), ("copying", 98.0, 1000.0)):
            real = 100.0 * 100 / 125 if name == "ppo" and i >= agree else cost
            rows.append({"trace": i, "type": REGIMES[i % 7], "controller": name, "position": 0,
                         "predicted": {"total": cost, "latency": 1.0, "failure": 1.0, "pods": cost / 2, "scaling": 1.0,
                                       "pod_seconds": seconds},
                         "measured": {"total": real * level, "latency": 1.0, "failure": 1.0, "pods": cost / 2,
                                      "scaling": 1.0, "pod_seconds": seconds * (pods / 2 if name == "ppo" else 1)}})
    return rows


@pytest.mark.parametrize("agree, words", [(14, "hold"), (11, "hold"), (10, "Not shown"), (4, "Not shown"),
                                          (3, "wrong way"), (0, "wrong way")])
def test_the_verdict_on_order_follows_the_table(agree, words):
    result = analyse.report(made_up(agree))
    assert result["order"]["agree"] == agree and words in result["order"]["verdict"]


def test_the_three_verdicts_do_not_touch_each_other():
    for level, word in ((1.10, "close"), (1.25, "rough"), (1.4, "poor")):
        result = analyse.report(made_up(12, level=level))
        assert result["order"]["agree"] == 12 and result["level"]["verdict"] == word and result["pods"]["holds"]
    for pods, holds in ((1.62, True), (1.58, False), (2.48, True), (2.52, False)):
        result = analyse.report(made_up(12, pods))
        assert result["order"]["agree"] == 12 and result["pods"]["holds"] is holds
    lost = [r for r in made_up(14) if not (r["trace"] == 5 and r["controller"] == "ppo")]
    assert analyse.report(lost)["order"]["agree"] == 13  # a trace that failed three times does not agree


def test_every_controller_runs_in_each_position_equally_often():
    for seed in range(20):
        order = run.running_order(14, seed)
        assert order == run.running_order(14, seed) and all(sorted(o) == sorted(run.CONTROLLERS) for o in order)
        for position in range(3):
            assert {sum(o[position] == name for o in order) for name in run.CONTROLLERS} <= {4, 5}
    assert run.running_order(14, 0) != run.running_order(14, 1)


# ------------------------------------------------------------------------------ 9: the Go program
@pytest.mark.skipif(shutil.which("docker") is None, reason="needs Docker")
def test_the_stand_ins_pass_their_own_tests():
    done = subprocess.run(["docker", "run", "--rm", "--network", "none", "--pull", "never",
                           "-v", f"{HERE / 'mesh'}:/src:ro", "-w", "/src", "-e", "GOFLAGS=-mod=mod",
                           run.GO_IMAGE, "sh", "-c",
                           'test -z "$(gofmt -l .)" && go vet ./... && go test ./...'], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_stand_ins_have_the_simulators_settings():
    text = (HERE / "mesh.yaml").read_text()
    shared = dict(re.findall(r'^  ([A-Z_]+): "?([^"\n#]+?)"?(?:  #.*)?$', text, re.M))
    assert float(shared["TIMEOUT_SECONDS"]) == CONFIG.timeout_seconds[0] and len(set(CONFIG.timeout_seconds)) == 1
    assert float(shared["RETRY"]) == CONFIG.retry_coefficient
    assert float(shared["DATABASE_QUEUE"]) == CONFIG.queue_capacity[4]
    assert float(shared["THRESHOLD"]) == CONFIG.db_contention_threshold
    for i, name in enumerate(bridge.NAMES):
        block = next(b for b in text.split("---\n") if f"kind: Deployment\nmetadata: {{name: {name}," in b)
        own = dict(re.findall(r'\{name: ([A-Z_]+), value: "?([^"}]*)"?\}', block))
        assert own["SERVICE"] == name
        assert (float(own["RATE"]), float(own["BASE_MS"]), float(own["QUEUE"]), float(own["KAPPA"])) == (
            CONFIG.service_rate[i], CONFIG.base_latency_ms[i], CONFIG.queue_capacity[i], CONFIG.contention_kappa[i])
        calls = {to: float(share) for to, share in (pair.split("=") for pair in own["CALLS"].split())}
        assert calls == {bridge.NAMES[j]: m for j, m in enumerate(CONFIG.call_multiplicity[i]) if m}
        assert int(re.search(r"replicas: (\d+)", block)[1]) == CONFIG.initial_replicas[i]


# ------------------------------------------------------------------------------ 10: check 3
def pairs() -> dict:
    """The simulator's records on both sides, with separate copies."""
    out = {}
    for name in run.CALIBRATION:
        simulated = run.simulate_calibration(name)
        out[name] = (simulated.copy(), simulated)
    return out


@pytest.fixture(scope="module")
def equal():
    return pairs()


def failed(records) -> list[str]:
    return [row["what"] for row in analyse.calibration(records) if not row["passed"]]


def test_check_3_passes_on_equal_records(equal):
    rows = analyse.calibration(equal)
    assert failed(equal) == [] and len(rows) > 20
    # The plan's 120 per second hold once the queue has filled.
    assert equal["400"][1].timeouts[60:, 4].mean() == pytest.approx(120, rel=0.05)
    assert equal["300"][1].timeouts.sum() == equal["150"][1].timeouts.sum() == 0


@pytest.mark.parametrize("feature, factor", [(0, 0.8), (3, 0.85), (3, 1.2), (4, 0.9), (5, 0.5), (7, 0.5), (8, 0.5)])
def test_check_3_fails_when_an_input_is_rescaled(equal, feature, factor):
    records = {name: (a.copy(), b) for name, (a, b) in equal.items()}
    for a, _ in records.values():
        a.features[:, :, feature] *= factor
    assert failed(records)


@pytest.mark.parametrize("feature, late, passes", [(4, 1, True), (5, 1, True), (4, 2, False), (5, 2, False),
                                                   (8, 1, False)])
def test_check_3_fails_when_an_input_arrives_late(equal, feature, late, passes):
    records = {name: (a.copy(), b) for name, (a, b) in equal.items()}
    a = records["scaling"][0]
    a.features[late:, :, feature] = a.features[:-late, :, feature].copy()
    assert (failed(records) == []) is passes


def test_check_3_fails_on_old_counters_lost_work_and_wrong_retries(equal):
    def change(name, what):
        records = {key: (a.copy(), b) for key, (a, b) in equal.items()}
        what(records[name][0])
        return failed(records)

    def old(a): a.ages[7] = 1.6
    def slow(a): a.completed[:, 3] *= 0.94
    def drops(a): a.timeouts[:, 4] *= 0.84
    def retries(a): a.retries[:, 4] *= 0.9
    assert change("scaling", old) == ["age of the newest counter"]
    assert "work completed per second at 300: order" in change("300", slow)
    assert "database timeouts per second at 400" in change("400", drops)
    assert "share of timed-out calls sent again" in change("400", retries)


# ------------------------------------------------------------------------------ invalid runs
def good_run() -> dict:
    return {"slept": 0.1, "late_ms": np.full(1000, 0.4), "restarts": 0, "seconds": 100,
            "rows": [{"Second": s, "Missing": 0, "Stale": False,
                      "Services": {name: {"Timers": 100, "Late": 0} for name in bridge.NAMES}} for s in range(100)]}


def test_a_run_is_invalid_only_for_the_listed_reasons():
    assert analyse.invalid(good_run()) == []
    cases = {"slept": lambda r: r.update(slept=30.0), "sender": lambda r: r["late_ms"].__setitem__(slice(0, 11), 51.0),
             "crashed": lambda r: r.update(restarts=1), "collector": lambda r: r["rows"].__delitem__(slice(0, 2)),
             "timers": lambda r: [row["Services"]["order"].update(Late=2) for row in r["rows"]]}
    for word, spoil in cases.items():
        record = good_run()
        spoil(record)
        reasons = analyse.invalid(record)
        assert len(reasons) == 1 and word in reasons[0]
    record = good_run()
    for row in record["rows"][:2]:
        row["Missing"] = 1
    assert "collector" in analyse.invalid(record)[0]


# ------------------------------------------------------------------------------ the check commands
class PerfectPods:
    """A cluster on which check 2 passes: every pod works at its speed and is ready after 20 s."""

    def __init__(self, never_ready: str = "") -> None:
        self.never_ready, self.begin = never_ready, 1000

    def guard(self) -> None: pass
    def clock(self) -> float: return self.begin + 5.1
    def scale(self, targets: dict[str, int]) -> list[str]: return []
    def result(self, n: int) -> None: pass

    def play(self, times, seed, to="gateway", solo=False) -> int:
        self.to = to
        return self.begin

    def rows(self, first: int, need: int) -> bridge.Reply:
        done = {n: {"Done": round(s) if n == self.to else 0} for n, s in zip(bridge.NAMES, CONFIG.service_rate)}
        return bridge.Reply(need + 1.0, need, [{"Second": s, "Services": done} for s in range(first, need + 1)], {})

    def pods(self, begin: int) -> list[dict]:
        if self.to == self.never_ready:
            return [{"Service": self.to, "Seen": begin + 6, "Ready": 0, "Rows": []}] * 3
        return [{"Service": self.to, "Seen": begin + 6, "Ready": begin + 25,
                 "Rows": [{"Second": begin + 26, "New": 9}]}] * 3


@pytest.mark.parametrize("never_ready", ["", "order"])
def test_check_2_ends_with_a_saved_result(tmp_path, monkeypatch, never_ready):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    monkeypatch.setattr(run, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(run, "reset", lambda *a: None)
    out = run.check_2(PerfectPods(never_ready))
    run.write("check2.json", out)
    for saved in (tmp_path / "check2" / "check.json", tmp_path / "results" / "check2.json"):
        assert json.loads(saved.read_text())["passed"] is (never_ready == "")


@pytest.mark.parametrize("action", [["check", "2"], ["noise"], ["main"]])
def test_nothing_is_measured_on_battery(monkeypatch, action):
    monkeypatch.setattr(run, "on_power", lambda: False)
    monkeypatch.setattr(run, "require_lock", lambda *a: {})
    monkeypatch.setattr(run, "published_lock", lambda: b"")
    monkeypatch.setattr(run, "locked_files", dict)
    monkeypatch.setattr(bridge, "Cluster", lambda: pytest.fail("the cluster was used"))
    monkeypatch.setattr("sys.argv", ["run", *action])
    with pytest.raises(RuntimeError, match="not plugged in"):
        run.main()


class WholeCluster(SimulatedCluster):
    """The simulator behind everything a run uses, so that the commands can be tested from end to end."""

    def __init__(self) -> None:
        super().__init__(rough_trace(3))
        self.kept: list[dict] = []

    def guard(self) -> None: pass
    def pods(self, begin: int) -> list[dict]: return []

    def play(self, times, seed, to="gateway", solo=False) -> int:
        self.__init__()  # every run starts afresh
        return self.begin

    def result(self, n: int):
        return np.zeros(n, "<u4"), np.full(n, 100_000, "<u4"), np.ones(n, np.uint8)

    def rows(self, first: int, need: int) -> bridge.Reply:
        health = {"Restarts": 0, "Processor": 0.2, "FreeMemory": 1.5, "Stale": False}
        if need >= self.begin and need > self.begin + len(self.kept) - 1:
            for row in super().rows(need - 4, need).rows:
                for service in row["Services"].values():
                    service |= {"Timers": 100, "Late": 0}
                self.kept.append(row | health)
        return bridge.Reply(need + 1.0, need, [r for r in self.kept if r["Second"] >= first],
                            state_of(self.env) | health)


def test_noise_main_runs_and_report_from_end_to_end(tmp_path, monkeypatch):
    for name, value in (("RUNS", tmp_path / "runs"), ("RESULTS", tmp_path / "results"), ("on_power", lambda: True),
                        ("reset", lambda *a: None), ("wait_for_quiet", lambda: None),
                        ("locked_traffic", lambda trace: np.arange(0, 1_800_000_000, 50_000, dtype="<u4"))):
        monkeypatch.setattr(run, name, value)
    predicted = {"total": 100.0, "latency": 1.0, "failure": 1.0, "pods": 50.0, "scaling": 1.0, "pod_seconds": 1000.0}
    trace = {"seed": 1, "type": "constant", "order": ["ppo", "rule", "copying"],
             "predicted": dict.fromkeys(run.CONTROLLERS, predicted)}
    lock, cluster = {"traces": {"main": [trace, trace], "noise": [trace]}}, WholeCluster()
    run.noise_runs(cluster, lock)
    noise = json.loads((tmp_path / "results" / "check4.json").read_text())
    assert noise["passed"] is True and noise["typical_difference"] == 0  # the same run twice
    run.main_runs(cluster, lock, hours=0.4)
    assert not list((tmp_path / "runs").glob("main*"))  # no run is started that cannot end in time
    run.main_runs(cluster, lock, hours=9)
    assert len(list((tmp_path / "runs").glob("main*"))) == 6
    assert all(r["ready_after_s"] == [] and len(r["pods_by_minute"]) == 30 for r in map(
        run.over_time, map(run.load, (tmp_path / "runs").glob("main*"))))
    monkeypatch.setattr(run, "execute", lambda *a: pytest.fail("a finished run was repeated"))
    run.main_runs(cluster, lock, hours=9)
    run.make_report(lock)
    report = json.loads((tmp_path / "results" / "main.json").read_text())
    assert report["level"]["runs"] == len(report["runs"]) == 6 and report["repeated"] == []
    assert report["order"]["of"] == 14 and len(report["runs"][0]["pods_by_minute"]) == 30


def test_a_repeat_does_not_start_when_the_time_is_up(tmp_path, monkeypatch):
    started = []

    def execute(cluster, folder, times, seed, driver):
        folder.mkdir(parents=True)
        started.append(folder.name)
        return {}

    trace = {"seed": 1, "type": "constant", "order": ["rule"]}
    for name, value in (("RUNS", tmp_path), ("RESULTS", tmp_path), ("execute", execute), ("load", lambda folder: {}),
                        ("locked_traffic", lambda trace: None), ("controller", lambda who: None)):
        monkeypatch.setattr(run, name, value)
    monkeypatch.setattr(analyse, "invalid", lambda run: ["the Mac slept for 9 s"])
    (tmp_path / "check4.json").write_text('{"passed": true}')
    clock = iter([0, 0, 60 * 40, 60 * 40, *[60 * 40] * 20])  # the first attempt ends after 40 of 60 minutes
    monkeypatch.setattr(run.time, "time", lambda: next(clock))
    run.main_runs(None, {"traces": {"main": [trace]}}, hours=1)
    assert started == ["main00_rule_try1"]
    monkeypatch.setattr(run.time, "time", lambda: 0)
    run.main_runs(None, {"traces": {"main": [trace]}}, hours=9)  # the next night
    assert started == ["main00_rule_try1", "main00_rule_try2", "main00_rule_try3"]


def test_the_time_to_a_ready_pod_starts_at_the_decision_that_asked_for_it():
    decisions = [{"decided": 100.0 + 5 * k, "deltas": d} for k, d in enumerate(
        [(0, 0, 0, 0), (2, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 0), (0, 0, 0, 0), (1, 0, 0, -1)])]
    pods = [{"Service": name, "Seen": seen, "Ready": ready} for name, seen, ready in (
        ("gateway", 40, 60), ("gateway", 106, 124), ("gateway", 106, 125), ("order", 110, 130), ("gateway", 126, 145),
        ("gateway", 127, 0), ("database", 107, 126), ("auth", 107, 126))]  # not ready, and two nobody asked for
    row = {"Services": {n: {"Ready": 2, "Pending": 1, "Terminating": 0} for n in bridge.NAMES}}
    rows = [row | {"Second": 100 + s} for s in range(120)]
    rows[70:] = [r | {"Services": {n: {"Ready": 1, "Pending": 0, "Terminating": 0} for n in bridge.NAMES}}
                 for r in rows[70:]]
    out = run.over_time({"begin": 100, "seconds": 120, "decisions": decisions, "pods": pods, "rows": rows})
    assert out["ready_after_s"] == [19.0, 20.0, 20.0, 20.0]
    assert out["pods_by_minute"] == pytest.approx([15.0, (10 * 15 + 50 * 5) / 60], abs=0.01)


def test_the_second_calculation_agrees_and_skips_counters_that_came_late():
    cluster = WholeCluster()
    records = bridge.drive(cluster, run.controller("rule"), cluster.begin, 40)
    whole = {"begin": cluster.begin, "decisions": records, "rows": cluster.kept}
    assert run.recheck(whole, CONFIG) < 1e-9
    cluster.kept[52]["Services"]["order"]["Queue"] += 90  # a pod's numbers that came after decision 11
    cluster.kept[54]["Services"]["order"]["Queue"] += 90
    assert run.recheck(whole, CONFIG) > 0.01
    records[11]["missing"] = 1
    assert run.recheck(whole, CONFIG) < 1e-9


def test_waiting_survives_a_few_unanswered_requests(monkeypatch):
    monkeypatch.setattr(bridge.time, "sleep", lambda s: None)
    good, answers = bridge.Reply(12.0, 11, [], {}), [OSError("reset"), TimeoutError(), bridge.Reply(9.0, 8, [], {})]

    class Flaky:
        def rows(self, first: int, need: int) -> bridge.Reply:
            answer = answers.pop(0) if answers else good
            if isinstance(answer, Exception):
                raise answer
            return answer

    assert bridge.rows_until(Flaky(), 0, 11) is good
    answers = [OSError("gone")] * 1000
    with pytest.raises(OSError, match="gone"):
        bridge.rows_until(Flaky(), 0, 11)


def test_a_run_waits_until_the_mac_is_quiet(monkeypatch):
    slept = []
    monkeypatch.setattr(run.time, "sleep", slept.append)
    states = [(1, {"python": 190.0}), (4, {"python": 10.0}), (2, {"python": 60.0, "browser": 30.0})]
    monkeypatch.setattr(run, "other_work", lambda: states.pop(0))
    run.wait_for_quiet()
    assert len(slept) == 2 and not states  # first too much work, then too little memory, then quiet
    monkeypatch.setattr(run, "other_work", lambda: (1, {"python": 190.0}))
    with pytest.raises(RuntimeError, match="busy.*python"):
        run.wait_for_quiet()


def test_the_tests_own_programs_are_not_other_work(monkeypatch):
    listing = (" 11  1 80.0 /x/com.apple.Virtualization.VirtualMachine\n"
               " 12  1 20.0 /Applications/Docker.app/Contents/a b\n"
               f" 13  1 70.0 /x/Brave Browser\n {run.os.getpid()}  1 55.0 /x/Python\n 15 13  9.5 /y/Brave Browser\n")
    monkeypatch.setattr(run, "shell", lambda *a, **k: listing if a[0] == "ps" else "2\n")
    assert run.other_work() == (2, {"Brave Browser": 79.5})


def test_other_programs_are_recorded_during_a_run(monkeypatch):
    states = [(2, {"python": 30.0, "browser": 5.0}), (4, {"python": 170.0, "browser": 20.0, "a": 1.0, "b": 2.0})]
    monkeypatch.setattr(run, "other_work", lambda: states.pop(0) if states else (2, {"python": 10.0}))
    with run.OtherWork(every=0.01) as others:
        while len(others.samples) < 3:
            run.time.sleep(0.01)
    kept = len(others.samples)
    run.time.sleep(0.05)
    assert len(others.samples) == kept  # the recording ends with the run
    first, second = others.samples[:2]
    assert first["percent"] == 35 and second["percent"] == 193 and second["pressure"] == 4
    assert second["most"] == {"python": 170, "browser": 20, "b": 2}
    out = run.others({"others": others.samples})
    assert out["highest_percent"] == 193 and out["at_the_highest"] == second["most"] and out["samples"] == kept


def test_recording_other_programs_never_breaks_a_run(monkeypatch):
    def broken():
        raise RuntimeError("ps failed")

    monkeypatch.setattr(run, "other_work", broken)
    with run.OtherWork(every=0.01) as others:
        run.time.sleep(0.05)
    assert others.samples == [] and run.others({"others": []}) == {"samples": 0}


def test_an_earlier_result_of_a_check_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    for number in range(3):
        run.write_check(1, {"passed": number == 2})
    found = {p.name: json.loads(p.read_text())["passed"] for p in tmp_path.iterdir()}
    assert found == {"check1_attempt1.json": False, "check1_attempt2.json": False, "check1.json": True}
