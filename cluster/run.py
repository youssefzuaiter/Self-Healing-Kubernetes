"""Run the cluster test (PLAN_CLUSTER.md Sections 4, 6 and 8).

    P=~/rl_autoscaler_artifacts/venv-rl/bin/python
    $P -B -m cluster.run start           # build the image, create the test cluster, start the services
    $P -B -m cluster.run check 1         # also 2 and 3
    $P -B -m cluster.run lock            # choose the traces and predict every cost
    $P -B -m cluster.run noise           # check 4, once the lock is on GitHub's main
    $P -B -m cluster.run main --hours 9  # the main runs; continues where it stopped
    $P -B -m cluster.run report

Raw records go to ~/rl_autoscaler_artifacts/cluster/runs, summaries to cluster/results. Every command
refuses to touch any cluster but ``autoscaler-test``.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import subprocess
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch

from cluster import analyse, bridge
from headroom import pilot, replay, unfamiliar
from rl.workloads import REGIMES
from sim.baselines import BaseController
from sim.config import DATABASE, SimulatorConfig
from sim.env import MicroserviceMeshEnv
from sim.runner import run_episode
from sim.workloads import WorkloadTrace

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).parent
RESULTS = HERE / "results"
LOCK = HERE / "cluster_lock.json"
RUNS = bridge.FOLDER / "runs"
KIND = bridge.FOLDER / "bin" / "kind"
GO_IMAGE = "golang:1.27.5-alpine3.25"
REMEMBER = 3  # seconds
NODE_MEMORY = "2600m"  # the most the test's node may take of Docker's 3.8 GiB

CONTROLLERS = ("rule", "ppo", "copying")
FIRST_SEED = 980_000_000
CHECK_SEEDS = range(985_000_000, 985_000_010)
ORDER_SEED = 985_000_100
CLEAR = 0.10
RUN_TIME = 33 * 60  # seconds, with the reset before it
NOISE_TYPES = ("constant", "flash_crowd", "db_bottleneck", "seeded_bursty_poisson")
BUSY = 150  # percent of one processor core, of eight, that other programs may use when a run starts
CRITICAL = 4  # with Docker running, this 8 GB Mac is always at 2, and trial runs at 2 were sound
FREE_MEMORY = 0.4  # GiB; below this the runner stops

FIXED = (5, 4, 5, 2, 1)
SCALING = {6: (2, 0, 0, 0), 14: (0, 1, 0, 2), 22: (0, 0, 2, 0), 30: (-1, 0, 0, 0), 38: (0, -1, -1, 0),
           46: (0, 0, 0, -1), 54: (2, 2, 2, 1), 62: (0, 0, 2, 2), 72: (-1, -1, -1, -1), 80: (-1, 0, -1, -1),
           90: (-1, -1, -1, 0), 104: (0, 1, 0, 1)}
CALIBRATION = {"150": (150, {}), "300": (300, {}), "400": (400, {}), "scaling": (150, SCALING)}
CALIBRATION_STEPS = 120


# ------------------------------------------------------------------------------ controllers
class Listed(BaseController):
    """Proposes a fixed list of changes, and otherwise nothing."""

    def __init__(self, changes: Mapping[int, tuple]) -> None:
        super().__init__({"changes": {str(k): list(v) for k, v in changes.items()}})
        self.changes = dict(changes)

    @property
    def name(self) -> str:
        return "listed"

    def propose(self, observation: Any, config: SimulatorConfig, step_index: int) -> tuple:
        return self.changes.get(step_index, (0, 0, 0, 0))


@lru_cache(maxsize=1)
def ppo_weights() -> Path:
    """The Stage 2 network with training seed 10000, after a check of its hash."""
    return Path(next(r for r in replay.ppo_runs() if r["training_seed"] == 10000)["selected"]["weights"])


def controller(name: str) -> BaseController:
    if name == "rule":
        return unfamiliar.Rule(*unfamiliar.TUNED)
    if name == "ppo":
        return unfamiliar.make("ppo", ppo_weights())
    if name == "copying":
        return unfamiliar.make("network", (unfamiliar.network_folder(4), 4))
    raise ValueError(name)


# ------------------------------------------------------------------------------ traffic
def request_times(seed: int, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Requests per second, and the moment of each request in microseconds from the start."""
    rng = np.random.default_rng([seed, 1])
    counts = rng.poisson(values)
    inside = np.floor(rng.random(int(counts.sum())) * 1e6).astype(np.int64)
    return counts, np.sort(np.repeat(np.arange(len(counts)), counts) * 1_000_000 + inside).astype(np.uint32)


def traffic(seed: int, regime: str) -> tuple[np.ndarray, np.ndarray]:
    return request_times(seed, pilot.trace_for(seed, regime).values)


def predict(name: str, counts: np.ndarray) -> dict[str, float]:
    metrics = run_episode(controller(name), WorkloadTrace("cluster", {}, counts.astype(float)))["metrics"]
    if metrics["shield_fallback_count"]:
        raise RuntimeError(f"{name}: shield fallbacks make the prediction invalid")
    parts = metrics["weighted_cost_sums"]
    return {"total": -metrics["total_reward"], "latency": parts["slo_violation"], "failure": parts["failure_cost"],
            "pods": parts["resource_cost"], "scaling": parts["scaling_cost"],
            "pod_seconds": float(metrics["total_pod_seconds"])}


def predicted_gap(seed: int, regime: str) -> float:
    counts, _ = traffic(seed, regime)
    return math.log(predict("ppo", counts)["total"] / predict("rule", counts)["total"])


def choose(gap: Callable[[int, str], float]) -> dict[str, list[dict]]:
    """Section 4: seeds in order, the first two clear traces of each type, then four noise traces."""
    wanted, main, seed = {regime: 2 for regime in REGIMES}, [], FIRST_SEED
    while any(wanted.values()):
        regime = REGIMES[(seed - FIRST_SEED) % len(REGIMES)]
        if wanted[regime]:
            found = gap(seed, regime)
            if abs(found) >= CLEAR:
                main.append({"seed": seed, "type": regime, "gap": found})
                wanted[regime] -= 1
        seed += 1
    noise = []
    for regime in NOISE_TYPES:
        offset = (REGIMES.index(regime) - (seed - FIRST_SEED)) % len(REGIMES)
        noise.append({"seed": seed + offset, "type": regime})
    return {"main": main, "noise": noise}


def running_order(traces: int, seed: int) -> list[list[str]]:
    """Random orders, drawn again until every controller has each position 4 or 5 times."""
    rng = np.random.default_rng(seed)
    while True:
        order = [[CONTROLLERS[i] for i in rng.permutation(3)] for _ in range(traces)]
        if all(sum(o[p] == name for o in order) in (4, 5) for p in range(3) for name in CONTROLLERS):
            return order


# ------------------------------------------------------------------------------ the simulator's side of check 3
def calibration_config() -> SimulatorConfig:
    return SimulatorConfig(initial_replicas=FIXED, control_horizon=CALIBRATION_STEPS)


def calibration_traffic(name: str) -> tuple[int, np.ndarray, np.ndarray]:
    seed = CHECK_SEEDS[1 + list(CALIBRATION).index(name)]
    return (seed, *request_times(seed, np.full(CALIBRATION_STEPS * bridge.STEP, float(CALIBRATION[name][0]))))


def simulate_calibration(name: str) -> analyse.Record:
    config = calibration_config()
    env = MicroserviceMeshEnv(calibration_traffic(name)[1].astype(float), config)
    observation, _ = env.reset(seed=0)
    plan, features, rows = Listed(CALIBRATION[name][1]), [], []
    for k in range(CALIBRATION_STEPS):
        features.append(observation["node_features"])
        observation, _, _, _, info = env.step(env.shield.approve(plan.propose(observation, config, k)))
        rows.append(info["substeps"])
    join = {key: np.concatenate([r[key] for r in rows]) for key in ("completed", "timeout", "arrivals_retry")}
    return analyse.Record(np.array(features), join["completed"], join["timeout"], join["arrivals_retry"],
                          np.zeros(CALIBRATION_STEPS))


# ------------------------------------------------------------------------------ one run
def on_power() -> bool:
    return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout


def other_work() -> tuple[int, dict[str, float]]:
    """macOS's memory pressure (1 normal, 2 warning, 4 critical), and the processor use of programs outside
    this test, in percent of one core. Docker counts as the test, because its share is the test's own load."""
    used: dict[str, float] = {}
    for line in shell("ps", "-Ao", "pid=,ppid=,%cpu=,comm=").splitlines():
        pid, _, share, path = line.split(None, 3)
        if int(pid) != os.getpid() and "Virtualization" not in path and "/Docker.app/" not in path:
            name = path.rsplit("/", 1)[-1]
            used[name] = used.get(name, 0.0) + float(share)
    return int(shell("sysctl", "-n", "kern.memorystatus_vm_pressure_level")), used


def wait_for_quiet() -> None:
    """A busy Mac makes timers late and spoils a run, so wait for a quiet moment, half an hour at most."""
    for _ in range(60):
        pressure, used = other_work()
        if pressure < CRITICAL and sum(used.values()) <= BUSY:
            return
        most = ", ".join(f"{name} {share:.0f}%" for name, share in sorted(used.items(), key=lambda i: -i[1])[:4])
        print(time.strftime("%H:%M"), f"waiting: memory pressure {pressure}, other programs use {most}", flush=True)
        time.sleep(30)
    raise RuntimeError(f"stopping: the Mac stayed busy for half an hour ({most})")


class OtherWork:
    """Notes every few seconds, while a run is going, what other programs use. Only for the report."""

    def __init__(self, every: float = 10.0) -> None:
        self.every, self.samples, self._end = every, [], threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        while not self._end.is_set():
            try:
                pressure, used = other_work()
            except (RuntimeError, ValueError, OSError):  # a missing note must not end a run
                pressure = None
            if pressure is not None:
                most = sorted(used.items(), key=lambda item: -item[1])[:3]
                self.samples.append({"time": round(time.time(), 1), "pressure": pressure,
                                     "percent": round(sum(used.values())), "most": {n: round(s) for n, s in most}})
            self._end.wait(self.every)

    def __enter__(self) -> "OtherWork":
        self._thread.start()
        return self

    def __exit__(self, *error: Any) -> None:
        self._end.set()
        self._thread.join()


def others(run: Mapping) -> dict:
    samples = run["others"]
    if not samples:
        return {"samples": 0}
    top = max(samples, key=lambda s: s["percent"])
    return {"samples": len(samples), "mean_percent": float(np.mean([s["percent"] for s in samples])),
            "highest_percent": top["percent"], "at_the_highest": top["most"],
            "highest_pressure": max(s["pressure"] for s in samples)}


def enough_memory(row: Optional[Mapping]) -> None:
    if row and row["FreeMemory"] < FREE_MEMORY:
        raise RuntimeError(f"stopping: only {row['FreeMemory']:.2f} GiB of Docker's memory is free")


def latest(cluster: bridge.Cluster) -> bridge.Reply:
    return cluster.rows(int(time.time()) + 10**6, 0)


def reset(cluster: bridge.Cluster, replicas: Sequence[int], patience: float = 150) -> None:
    """Back to the wanted pods, all ready, none stopping, and empty queues."""
    errors = cluster.scale({name: n for name, n in zip(bridge.NAMES[:DATABASE], replicas)})
    if errors:
        raise RuntimeError(f"cannot reset: {errors}")
    limit, calm = time.monotonic() + patience, 0
    while calm < 3:  # three quiet seconds in a row
        if time.monotonic() > limit:
            raise RuntimeError("the cluster did not settle")
        now = latest(cluster)
        reply = cluster.rows(now.closed, now.closed + 1)
        pods = [reply.state["Services"].get(name, {}) for name in bridge.NAMES]
        quiet = all(p.get("Ready") == n and not p.get("Pending") and not p.get("Terminating")
                    for p, n in zip(pods, replicas))
        empty = all(s["Queue"] == 0 and s["New"] == 0 for row in reply.rows for s in row["Services"].values())
        calm = calm + 1 if quiet and empty else 0


def execute(cluster: bridge.Cluster, folder: Path, times: np.ndarray, seed: int, driver: BaseController,
            config: SimulatorConfig = SimulatorConfig()) -> dict:
    """One run from a clean start. Saves everything that was recorded and returns it."""
    if folder.exists():
        raise FileExistsError(folder)
    if not on_power():
        raise RuntimeError("stopping: the Mac is not plugged in")
    wait_for_quiet()
    cluster.guard()
    enough_memory(latest(cluster).state)
    seconds = config.control_horizon * config.substeps_per_control_step
    reset(cluster, config.initial_replicas)
    restarts = latest(cluster).state["Restarts"]
    wall, awake = time.time(), time.monotonic()
    begin = cluster.play(times, seed)
    try:
        with OtherWork() as other:
            records = bridge.drive(cluster, driver, begin, config.control_horizon, config,
                                   lambda reply: enough_memory(reply.state))
            bridge.rows_until(cluster, begin, begin + seconds - 1)
    except BaseException:
        cluster.kubectl("-n", "mesh", "scale", "deployment/sender", "--replicas=0")  # end the traffic
        raise
    late, latency, status = cluster.result(len(times))
    out = {"begin": begin, "seconds": seconds, "seed": seed, "controller": driver.name, "decisions": records,
           "others": other.samples,
           "slept": (time.time() - wall) - (time.monotonic() - awake),
           "restarts": latest(cluster).state["Restarts"] - restarts}
    reply = bridge.rows_until(cluster, begin, begin + seconds - 1)  # again, now with numbers that came late
    rows = [row for row in reply.rows if row["Second"] < begin + seconds]
    folder.mkdir(parents=True)
    np.savez_compressed(folder / "requests.npz", planned=times, late=late, latency=latency, status=status)
    for name, value in (("rows", rows), ("pods", cluster.pods(begin)), ("run", out)):
        with gzip.open(folder / f"{name}.json.gz", "wt", encoding="utf-8") as file:
            json.dump(value, file)
    return load(folder)


def load(folder: Path) -> dict:
    out = {}
    for name in ("run", "rows", "pods"):
        with gzip.open(folder / f"{name}.json.gz", "rt", encoding="utf-8") as file:
            out[name] = json.load(file)
    with np.load(folder / "requests.npz") as arrays:
        requests = {key: arrays[key] for key in arrays.files}
    return {**out.pop("run"), **out, "requests": requests, "late_ms": requests["late"] / 1000.0}


def pods_by_second(run: Mapping) -> np.ndarray:
    """All pods, ready or not. A missing second keeps the last known number."""
    pods = analyse.occupancy(run["rows"])
    have = {row["Second"] - run["begin"]: int(n) for row, n in zip(run["rows"], pods)}
    last, filled = int(pods[0]), []
    for s in range(run["seconds"]):
        last = have.get(s, last)
        filled.append(last)
    return np.array(filled)


def over_time(run: Mapping) -> dict:
    """Average pods in each minute, and the seconds from each decision to add a pod until that pod is ready."""
    pods, waits = pods_by_second(run), []
    for pod in run["pods"]:
        i = bridge.NAMES.index(pod["Service"])
        if i == DATABASE or pod["Seen"] < run["begin"] or not pod["Ready"]:
            continue
        asked = [d["decided"] for d in run["decisions"] if d["deltas"][i] > 0 and d["decided"] < pod["Seen"] + 1]
        if asked:
            waits.append(round(pod["Ready"] - asked[-1], 2))
    return {"pods_by_minute": [round(float(pods[s:s + 60].mean()), 2) for s in range(0, len(pods), 60)],
            "ready_after_s": sorted(waits)}


def measured(run: Mapping) -> dict:
    """The measured cost, and the cost by the simulator's own formulas from the measured counters."""
    requests, deltas = run["requests"], np.array([r["deltas"] for r in run["decisions"]])
    pods = pods_by_second(run)
    latency, failure = analyse.outcomes(requests["planned"], requests["latency"], requests["status"], run["seconds"])
    out = analyse.cost(latency, failure, pods, deltas)
    by_formula = analyse.formulas(bridge.substeps(run["rows"]))
    out["by_formula"] = analyse.cost(*by_formula, pods[:len(by_formula[0])], deltas)
    return out


def write(name: str, value: Any) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(value, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print("wrote", f"{RESULTS.name}/{name}")


def write_check(number: int, value: Mapping) -> None:
    """An earlier attempt keeps its result: check1_attempt1.json and so on."""
    now = RESULTS / f"check{number}.json"
    if now.exists():
        attempt = 1
        while (RESULTS / f"check{number}_attempt{attempt}.json").exists():
            attempt += 1
        now.rename(RESULTS / f"check{number}_attempt{attempt}.json")
    write(now.name, value)


# ------------------------------------------------------------------------------ the cluster's life
def image_tag() -> str:
    digest = hashlib.sha256()
    for name in ("go.mod", "main.go", "Dockerfile"):
        digest.update((HERE / "mesh" / name).read_bytes())
    return f"autoscaler-mesh:{digest.hexdigest()[:12]}"


def shell(*args: str, **options) -> str:
    done = subprocess.run(args, capture_output=True, text=True, **options)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(args[:3])} failed: {done.stderr.strip()[-800:]}")
    return done.stdout


def start(cluster: bridge.Cluster) -> None:
    """Create what is missing and bring the services to the current image. Safe to repeat."""
    image, node = image_tag(), f"{bridge.CLUSTER}-control-plane"
    shell("docker", "build", "-q", "--network", "none", "-t", image, str(HERE / "mesh"))
    if bridge.CLUSTER not in shell(str(KIND), "get", "clusters").split():
        shell(str(KIND), "create", "cluster", "--config", str(HERE / "kind.yaml"), "--kubeconfig",
              str(bridge.KUBECONFIG), "--wait", "120s")
    shell("docker", "update", "--memory", NODE_MEMORY, "--memory-swap", NODE_MEMORY, node)
    # A closed connection is remembered for two minutes by default. At 1,000 requests/s that fills the
    # kernel's table, and new connections are dropped. This changes the test's own network only.
    shell("docker", "exec", node, "sysctl", "-w", f"net.netfilter.nf_conntrack_tcp_timeout_time_wait={REMEMBER}")
    cluster.guard()
    shell(str(KIND), "load", "docker-image", image, "--name", bridge.CLUSTER)
    cluster.kubectl("-n", "kube-system", "scale", "deployment/coredns", "--replicas=1")
    cluster.kubectl("apply", "-f", "-", text=(HERE / "mesh.yaml").read_text().replace("{IMAGE}", image))
    for name in (*bridge.NAMES, "collector", "sender"):
        cluster.kubectl("-n", "mesh", "rollout", "status", f"deployment/{name}", "--timeout=150s", timeout=160)
    print("running", image)


def running_image(cluster: bridge.Cluster) -> str:
    images = set(cluster.kubectl("-n", "mesh", "get", "deployments", "-o",
                                 "jsonpath={.items[*].spec.template.spec.containers[*].image}").split())
    if images != {image_tag()}:
        raise RuntimeError(f"the cluster runs {images}, the code here is {image_tag()}; run `start` first")
    return images.pop()


# ------------------------------------------------------------------------------ checks 1 to 3
def next_folder(name: str) -> Path:
    """Earlier attempts are kept: check1, check1_2, check1_3 ..."""
    number = 1
    while (RUNS / (name if number == 1 else f"{name}_{number}")).exists():
        number += 1
    return RUNS / (name if number == 1 else f"{name}_{number}")


def summary(rows: Sequence[Mapping]) -> dict:
    rows = [row for row in rows if row["FreeMemory"] > 0]  # 0: the collector missed this second
    return {"processor_mean": float(np.mean([r["Processor"] for r in rows])),
            "processor_highest": float(np.max([r["Processor"] for r in rows])),
            "free_memory_lowest_gib": float(np.min([r["FreeMemory"] for r in rows])),
            "late_timers": {name: sum(r["Services"][name]["Late"] for r in rows)
                            / max(1, sum(r["Services"][name]["Timers"] for r in rows)) for name in bridge.NAMES}}


def check_1(cluster: bridge.Cluster) -> dict:
    """The Mac keeps up: ten minutes at 1,000 requests/s with all 28 pods."""
    config = SimulatorConfig(initial_replicas=(10, 9, 6, 2, 1), control_horizon=120)
    _, times = request_times(CHECK_SEEDS[0], np.full(600, 1000.0))
    run = execute(cluster, next_folder("check1"), times, CHECK_SEEDS[0], Listed({}), config)
    facts, on_time = summary(run["rows"]), float(np.mean(run["late_ms"] <= 50))
    return {"on_time": on_time, "late_ms_percentiles": {str(q): float(np.percentile(run["late_ms"], q))
                                                        for q in (50, 99, 99.9, 100)}, **facts,
            "other_programs": others(run), "invalid": analyse.invalid(run),
            "passed": on_time >= 0.99 and facts["processor_mean"] < 0.60}


def check_2(cluster: bridge.Cluster) -> dict:
    """The stand-ins behave: top speed of one pod, then the way of new pods to their first request."""
    cluster.guard()
    folder, config, speeds, pods = next_folder("check2"), SimulatorConfig(), {}, []
    folder.mkdir(parents=True)
    seed = CHECK_SEEDS[5]
    for i, name in enumerate(bridge.NAMES):
        reset(cluster, (1, 1, 1, 1, 1))
        _, times = request_times(seed, np.full(30, 1.4 * config.service_rate[i]))
        begin = cluster.play(times, seed, name, solo=True)
        reply = bridge.rows_until(cluster, begin + 5, begin + 24)
        done = [row["Services"][name]["Done"] for row in reply.rows if row["Second"] < begin + 25]
        cluster.result(len(times))
        speed, limit = float(np.mean(done)), 0.02 if i == DATABASE else 0.05
        speeds[name] = {"measured": speed, "set": config.service_rate[i],
                        "passed": abs(speed / config.service_rate[i] - 1) <= limit}
        print(name, speeds[name], flush=True)
    for i, name in enumerate(bridge.NAMES[:DATABASE]):
        for _ in range(2):
            reset(cluster, (1, 1, 1, 1, 1))
            _, times = request_times(seed + 1, np.full(40, 3.5 * config.service_rate[i]))
            begin = cluster.play(times, seed + 1, name, solo=True)
            bridge.rows_until(cluster, begin, begin + 4)
            decided = cluster.clock()
            errors = cluster.scale({name: 4})
            bridge.rows_until(cluster, begin, begin + 38)
            new = [p for p in cluster.pods(begin) if p["Service"] == name and p["Seen"] >= int(decided)]
            cluster.result(len(times))
            for pod in new:
                first = next((r["Second"] for r in pod["Rows"] if r["New"]), None)
                pods.append({"service": name, "ready_after": round(pod["Ready"] - decided, 2) if pod["Ready"] else None,
                             "traffic_after": first - pod["Ready"] if first and pod["Ready"] else None})
            print(name, [p["ready_after"] for p in pods[len(pods) - len(new):]], errors, flush=True)
    ready = np.array([p["ready_after"] or 999.0 for p in pods])  # 999 s: never ready
    tests = {"speeds": all(s["passed"] for s in speeds.values()), "pods_seen": len(pods) == 24,
             "ready_median": 18 <= float(np.median(ready)) <= 22,
             "ready_spread": float(np.mean((ready >= 16) & (ready <= 24))) >= 0.90,
             "traffic": all(p["traffic_after"] is not None and p["traffic_after"] <= 2 for p in pods)}
    out = {"speeds": speeds, "pods": pods, "ready_after_median": float(np.median(ready)),
           "ready_after_range": [float(ready.min()), float(ready.max())], "tests": tests, "passed": all(tests.values())}
    (folder / "check.json").write_text(json.dumps(out), encoding="utf-8")
    return out


def recheck(run: Mapping, config: SimulatorConfig) -> float:
    """Queue and latency inputs worked out a second way from the saved rows: the largest difference."""
    rows, worst = {row["Second"]: row for row in run["rows"]}, 0.0
    for record in run["decisions"][1:]:
        end = run["begin"] + 5 * record["step"]
        window = [rows.get(s) for s in range(end - 5, end)]
        if record["missing"] or record["age"] > 1 or any(row is None or row["Missing"] for row in window):
            continue
        for i, name in enumerate(bridge.NAMES):
            total = 0.0
            for row in window:
                s = row["Services"][name]
                full = max(0.0, row["DatabaseQueue"] / 3000 - 0.5)
                speed = s["Ready"] * config.service_rate[i] / (1 + config.contention_kappa[i] * full)
                wait = max(s["Wait"] / s["Done"] if s["Done"] else 0.0, min(5.0, s["Queue"] / max(1.0, speed)))
                total += config.base_latency_ms[i] / 1000 + wait
            queue = window[-1]["Services"][name]["Queue"] / config.queue_capacity[i]
            for column, value in ((2, queue), (6, total / 5)):
                worst = max(worst, abs(min(1.0, value) - record["features"][i][column]))
    return worst


def other_decisions(name: str, real: np.ndarray, simulated: np.ndarray) -> int:
    """At how many decisions the controller proposes something else on the cluster's numbers."""
    proposals = []
    for features in (real, simulated):
        driver = controller(name)
        driver.reset()
        proposals.append([driver.propose({"node_features": f}, SimulatorConfig(), k) for k, f in enumerate(features)])
    return sum(tuple(a) != tuple(b) for a, b in zip(*proposals))


def check_3(cluster: bridge.Cluster) -> dict:
    """Fixed pods match the simulator: the whole application on both sides with the same requests."""
    config, records, more = calibration_config(), {}, {}
    for name in CALIBRATION:
        seed, _, times = calibration_traffic(name)
        run = execute(cluster, next_folder(f"check3_{name}"), times, seed, Listed(CALIBRATION[name][1]), config)
        s = bridge.substeps(run["rows"], config)
        real = analyse.Record(np.array([r["features"] for r in run["decisions"]]), s["completed"], s["timeout"],
                              s["arrivals_retry"], np.array([r["age"] for r in run["decisions"]]))
        simulated = simulate_calibration(name)
        records[name] = (real, simulated)
        gap = real.features[1:] - simulated.features[1:]
        latency, failure = analyse.outcomes(*(run["requests"][k] for k in ("planned", "latency", "status")),
                                            run["seconds"])
        more[name] = {
            "invalid": analyse.invalid(run), **summary(run["rows"]), "other_programs": others(run),
            "scaling_errors": [e for r in run["decisions"] for e in r["errors"]],
            "scaling_took_at_most_s": max(r["applied"] for r in run["decisions"]),
            "end_to_end_latency_ms": float(np.nanmean(latency)), "failed_share": float(np.mean(failure)),
            "mean_difference": {analyse.INPUTS[i]: dict(zip(bridge.NAMES, gap[:, :, i].mean(axis=0).round(4).tolist()))
                                for i in range(9)},
            "queue_and_latency_inputs_recomputed_within": recheck(run, config),
            "decisions_that_would_differ_of_120": {c: other_decisions(c, real.features, simulated.features)
                                                   for c in CONTROLLERS}}
        print(name, json.dumps({k: v for k, v in more[name].items() if k != "mean_difference"}), flush=True)
    rows = analyse.calibration(records)
    passed = all(row["passed"] for row in rows) and not any(m["invalid"] for m in more.values()) and all(
        m["queue_and_latency_inputs_recomputed_within"] < 1e-9 for m in more.values())
    return {"limits": rows, "runs": more, "passed": passed}


# ------------------------------------------------------------------------------ the lock
def locked_files() -> dict[str, Path]:
    """Everything that can change a result: code, cluster description and the two networks."""
    files = {f"{folder}/{path.name}": path for folder in ("sim", "rl", "rl3", "headroom", "cluster")
             for pattern in ("*.py", "*.c") for path in sorted((REPO / folder).glob(pattern))}
    for name in ("mesh.yaml", "kind.yaml", "mesh/main.go", "mesh/go.mod", "mesh/Dockerfile"):
        files[f"cluster/{name}"] = HERE / name
    files["results/gate2c/gate2c_selection.json"] = replay.SELECTION
    files["networks/ppo.pt"] = ppo_weights()
    for end in ("pt", "json"):
        files[f"networks/run4.{end}"] = unfamiliar.network_folder(4) / f"run4.{end}"
    return files


def published_lock() -> Optional[bytes]:
    """The lock as it is on GitHub's main right now."""
    shell("git", "fetch", "-q", "origin", "main", cwd=REPO, timeout=120)
    shown = subprocess.run(["git", "show", f"FETCH_HEAD:{LOCK.relative_to(REPO)}"], cwd=REPO, capture_output=True)
    return shown.stdout if shown.returncode == 0 else None


def versions() -> dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)}


def require_lock(lock: Path, files: Mapping[str, Path], published: Optional[bytes]) -> dict:
    here = lock.read_bytes()
    if published is None or here != published:
        raise RuntimeError("the lock is not on GitHub's main")
    expected, found = json.loads(published)["sha256"], unfamiliar.hashes(dict(files))
    changed = sorted(name for name in set(expected) | set(found) if expected.get(name) != found.get(name))
    if changed:
        raise RuntimeError(f"changed since the lock: {changed}")
    if (wanted := json.loads(published)["versions"]) != versions():
        raise RuntimeError(f"the versions are {versions()}, the lock has {wanted}")
    return json.loads(published)


def make_lock() -> None:
    if LOCK.exists():
        raise FileExistsError(LOCK)
    for number in (1, 2, 3):
        check = json.loads((RESULTS / f"check{number}.json").read_text())
        if not check["passed"]:
            raise RuntimeError(f"check {number} has not passed")
        if check["image"] != image_tag():
            raise RuntimeError(f"check {number} ran with {check['image']}, not with {image_tag()}")
    chosen, order = choose(predicted_gap), running_order(14, ORDER_SEED)
    for i, trace in enumerate(chosen["main"] + chosen["noise"]):
        counts, times = traffic(trace["seed"], trace["type"])
        names = CONTROLLERS if i < 14 else ("rule",)
        trace |= {"requests": int(counts.sum()), "times_sha256": hashlib.sha256(times.tobytes()).hexdigest(),
                  "predicted": {name: predict(name, counts) for name in names}}
        if i < 14:
            trace["order"] = order[i]
    text = {"plan": "cluster/PLAN_CLUSTER.md", "image": image_tag(),
            "versions": versions(), "traces": chosen, "sha256": unfamiliar.hashes(locked_files())}
    LOCK.write_text(json.dumps(text, indent=1) + "\n", encoding="utf-8")
    print(len(text["sha256"]), "files and 18 traces locked")


def locked_traffic(trace: Mapping) -> np.ndarray:
    _, times = traffic(trace["seed"], trace["type"])
    if hashlib.sha256(times.tobytes()).hexdigest() != trace["times_sha256"]:
        raise RuntimeError(f"the requests of seed {trace['seed']} changed since the lock")
    return times


# ------------------------------------------------------------------------------ check 4 and the main runs
class OutOfTime(Exception):
    """The next run would end after the time the author gave."""


def valid_run(cluster: bridge.Cluster, name: str, trace: Mapping, who: str, end: float = math.inf) -> Optional[dict]:
    """The first valid attempt of at most three. Attempts are judged without looking at the cost."""
    for attempt in (1, 2, 3):
        folder = RUNS / f"{name}_try{attempt}"
        if not folder.exists() and time.time() + RUN_TIME > end:
            raise OutOfTime
        run = load(folder) if folder.exists() else execute(cluster, folder, locked_traffic(trace), trace["seed"],
                                                           controller(who))
        reasons = analyse.invalid(run)
        print(time.strftime("%H:%M"), name, f"attempt {attempt}", "; ".join(reasons) or "valid", flush=True)
        if not reasons:
            return run
    return None


def noise_runs(cluster: bridge.Cluster, lock: Mapping) -> None:
    gaps = []
    for i, trace in enumerate(lock["traces"]["noise"]):
        pair = [valid_run(cluster, f"noise{i}_{half}", trace, "rule") for half in ("a", "b")]
        if None in pair:
            raise RuntimeError(f"noise trace {i} has no valid pair")
        costs = [measured(run)["total"] for run in pair]
        gaps.append({"seed": trace["seed"], "type": trace["type"], "costs": costs,
                     "gap": math.log(costs[1] / costs[0])})
    size = math.sqrt(np.mean([g["gap"] ** 2 for g in gaps]))
    write("check4.json", {"pairs": gaps, "typical_difference": size, "passed": size <= 0.05})


def main_runs(cluster: bridge.Cluster, lock: Mapping, hours: float) -> None:
    if not json.loads((RESULTS / "check4.json").read_text())["passed"]:
        raise RuntimeError("check 4 has not passed")
    end = time.time() + hours * 3600
    try:
        for i, trace in enumerate(lock["traces"]["main"]):
            for who in trace["order"]:
                valid_run(cluster, f"main{i:02d}_{who}", trace, who, end)
    except OutOfTime:
        print("no time left for another run")
    else:
        print("all main runs are done")


def make_report(lock: Mapping) -> None:
    rows, repeats = [], []
    for i, trace in enumerate(lock["traces"]["main"]):
        for position, who in enumerate(trace["order"]):
            folders = [f for n in (1, 2, 3) if (f := RUNS / f"main{i:02d}_{who}_try{n}").exists()]
            if not folders:
                raise RuntimeError(f"run {i} {who} is missing")
            for folder in folders:
                run = load(folder)
                if reasons := analyse.invalid(run):
                    repeats.append({"run": folder.name, "reasons": reasons})
                    continue
                rows.append({"trace": i, "type": trace["type"], "controller": who, "position": position,
                             "predicted": trace["predicted"][who], "measured": measured(run), **summary(run["rows"]),
                             **over_time(run), "other_programs": others(run)})
                break
    write("main.json", {"plan": "cluster/PLAN_CLUSTER.md", **analyse.report(rows), "repeated": repeats, "runs": rows})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("start", "check", "lock", "noise", "main", "report"))
    parser.add_argument("number", nargs="?", type=int, choices=(1, 2, 3))
    parser.add_argument("--hours", type=float, default=9.0)
    args = parser.parse_args()
    if args.action == "lock":
        make_lock()
        return 0
    lock = None
    if args.action in ("noise", "main", "report"):
        lock = require_lock(LOCK, locked_files(), published_lock())
    if args.action == "report":
        make_report(lock)
        return 0
    if args.action != "start":
        if not on_power():
            raise RuntimeError("stopping: the Mac is not plugged in")
        wait_for_quiet()
    awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # ends with this process
    try:
        cluster = bridge.Cluster()
        if args.action == "start":
            start(cluster)
            return 0
        cluster.guard()
        if args.action != "check":  # a restart of Docker loses a setting of the node, which nothing else would notice
            start(cluster)
        running_image(cluster)
        if args.action == "check":
            if args.number is None:
                parser.error("check needs a number")
            result = {1: check_1, 2: check_2, 3: check_3}[args.number](cluster)
            write_check(args.number, {"image": image_tag(), **result})
            print("passed" if result["passed"] else "NOT PASSED")
            return 0 if result["passed"] else 1
        noise_runs(cluster, lock) if args.action == "noise" else main_runs(cluster, lock, args.hours)
        return 0
    finally:
        awake.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
