"""Between a controller and the test cluster (PLAN_CLUSTER.md Section 3).

``substeps`` and ``Desk`` turn the collector's rows into the nine numbers per service and a proposal
into approved changes. Both use the simulator's own formulas and the frozen safety rules. ``Cluster``
is the only code that talks to Kubernetes, and only to the test's own cluster. ``drive`` runs one
controller every five seconds.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from sim.config import DATABASE, NUM_NODES, NUM_SCALABLE, SimulatorConfig
from sim.env import contention_multiplier, failure_ratio, interval_utilization, safe_ratio
from sim.shield import HOLD, arbitrate, convert_proposal

NAMES = ("gateway", "auth", "catalog", "order", "database")
CLUSTER = "autoscaler-test"
CONTEXT = f"kind-{CLUSTER}"
FOLDER = Path.home() / "rl_autoscaler_artifacts" / "cluster"
KUBECONFIG = FOLDER / "kubeconfig"  # never the default file, which belongs to other work on this Mac
COLLECTOR, SENDER = "http://127.0.0.1:47080", "http://127.0.0.1:47081"
STEP = 5


# ------------------------------------------------------------------------------ the nine numbers
def _column(rows: Sequence[Mapping], key: str) -> np.ndarray:
    return np.array([[row["Services"].get(name, {}).get(key, 0) for name in NAMES] for row in rows], dtype=np.float64)


def substeps(rows: Sequence[Mapping], config: SimulatorConfig = SimulatorConfig()) -> dict[str, np.ndarray]:
    """One entry per second and service, named and computed as in ``sim.env``."""
    speed, base = np.array(config.service_rate), np.array(config.base_latency_ms)
    out = {key: _column(rows, name) for key, name in (
        ("arrivals_new", "New"), ("arrivals_retry", "Retry"), ("completed", "Done"), ("overflow", "Overflow"),
        ("timeout", "Timeout"), ("queue_end", "Queue"), ("wait", "Wait"), ("ready", "Ready"))}
    slow = np.array([contention_multiplier(np.array(config.contention_kappa), row["DatabaseQueue"],
                                           config.queue_capacity[DATABASE], config.db_contention_threshold)
                     for row in rows])
    out["capacity"] = out["ready"] * speed * slow * config.capacity_multiplier
    served = 1000.0 * safe_ratio(out["wait"], out["completed"])
    backlog = 1000.0 * np.minimum(config.timeout_seconds, out["queue_end"] / np.maximum(1.0, out["capacity"]))
    out["node_latency_ms"] = base + np.maximum(served, backlog)
    return out


class Desk:
    """What the simulator's environment keeps between two decisions: wanted replicas and cooldowns."""

    def __init__(self, config: SimulatorConfig = SimulatorConfig()) -> None:
        self.config = config
        self.desired = np.array(config.initial_replicas, dtype=np.int64)
        self.cooldown = np.zeros(NUM_NODES, dtype=np.int64)
        self.ready = self.desired.copy()
        self.terminating = np.zeros(NUM_NODES, dtype=np.int64)

    @property
    def pending(self) -> np.ndarray:
        """Wanted but not ready, whether or not Kubernetes has created the pod yet."""
        return np.maximum(self.desired - self.ready, 0)

    def observe(self, rows: Optional[Sequence[Mapping]], state: Mapping) -> np.ndarray:
        """SPEC_01 Section 25. ``rows`` is None before the first interval, ``state`` is the pod count now."""
        cfg, now = self.config, [state["Services"].get(name, {}) for name in NAMES]
        self.ready = np.array([pods.get("Ready", 0) for pods in now], dtype=np.int64)
        self.terminating = np.array([pods.get("Terminating", 0) for pods in now], dtype=np.int64)
        speed, most = np.array(cfg.service_rate), np.array(cfg.max_replicas, dtype=np.int64)
        features = np.zeros((NUM_NODES, 9))
        if rows:
            s = substeps(rows, cfg)
            lost, done = s["overflow"].sum(axis=0) + s["timeout"].sum(axis=0), s["completed"].sum(axis=0)
            features[:, 0] = s["arrivals_new"].mean(axis=0) / (speed * most)
            features[:, 1] = s["arrivals_retry"].mean(axis=0) / (speed * most)
            features[:, 2] = s["queue_end"][-1] / np.array(cfg.queue_capacity)
            features[:, 3] = interval_utilization(done, s["capacity"].sum(axis=0))
            features[:, 6] = s["node_latency_ms"].mean(axis=0) / 1000.0
            features[:, 7] = failure_ratio(lost, done + lost)
        features[:, 4] = self.ready / most
        features[:, 5] = self.pending / most
        features[:, 8] = self.cooldown / max(1, cfg.cooldown_control_steps)
        if not np.all(np.isfinite(features)):
            raise RuntimeError(f"an input is not a finite number: {features}")
        return np.clip(features, 0.0, 1.0)

    def decide(self, raw: Any) -> tuple[int, ...]:
        """The frozen conversion and arbitration, then the bookkeeping of ``env.step``."""
        proposal = convert_proposal(raw, self.config)
        occupancy = int((self.ready + self.pending + self.terminating).sum())
        deltas = arbitrate(HOLD if proposal is None else proposal, self.desired, self.pending, self.cooldown,
                           occupancy, self.config)
        self.record(deltas)
        return deltas

    def record(self, deltas: Sequence[int]) -> None:
        change = np.array(deltas, dtype=np.int64)
        self.desired[:NUM_SCALABLE] += change
        old = self.cooldown[:NUM_SCALABLE]
        self.cooldown[:NUM_SCALABLE] = np.where(change > 0, self.config.cooldown_control_steps, np.maximum(old - 1, 0))


# ------------------------------------------------------------------------------ the cluster
@dataclass(frozen=True)
class Reply:
    """``closed`` is the last finished second, ``state`` the pod counts right after it."""

    now: float
    closed: int
    rows: list[dict]
    state: dict


class Cluster:
    def __init__(self, kubeconfig: Path = KUBECONFIG) -> None:
        self.kubeconfig = Path(kubeconfig)
        self.pool = ThreadPoolExecutor(4)
        self._clock = (0.0, 0.0)  # the cluster's time, and this process's clock when it was read

    # -------------------------------------------------------------- kubectl
    def command(self, *args: str) -> list[str]:
        return ["kubectl", "--kubeconfig", str(self.kubeconfig), "--context", CONTEXT, *args]

    def kubectl(self, *args: str, text: Optional[str] = None, timeout: float = 60) -> str:
        done = subprocess.run(self.command(*args), input=text, capture_output=True, text=True, timeout=timeout)
        if done.returncode != 0:
            raise RuntimeError(f"kubectl {args[0]} failed: {done.stderr.strip()}")
        return done.stdout

    def check_settings(self) -> None:
        """Refuse any settings file that is not exactly the one of the test cluster on this Mac."""
        if not self.kubeconfig.is_file():
            raise RuntimeError(f"refusing to run: {self.kubeconfig} does not exist")
        shown = subprocess.run(["kubectl", "--kubeconfig", str(self.kubeconfig), "config", "view", "-o", "json"],
                               capture_output=True, text=True, check=True, timeout=30)
        settings = json.loads(shown.stdout)
        contexts = [item["name"] for item in settings["contexts"] or []]
        servers = [item["cluster"]["server"] for item in settings["clusters"] or []]
        if contexts != [CONTEXT] or len(servers) != 1 or not servers[0].startswith("https://127.0.0.1:"):
            raise RuntimeError(f"refusing to run against {contexts} at {servers}")

    def guard(self) -> None:
        self.check_settings()
        nodes = self.kubectl("get", "nodes", "-o", "name").split()
        if nodes != [f"node/{CLUSTER}-control-plane"]:
            raise RuntimeError(f"refusing to run: the cluster has the nodes {nodes}")

    def _scale(self, name: str, replicas: int) -> Optional[str]:
        for attempt in range(2):
            try:
                self.kubectl("-n", "mesh", "scale", f"deployment/{name}", f"--replicas={replicas}", timeout=4)
                return None
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                failure = f"{name}: {error}"
        return failure

    def scale(self, targets: Mapping[str, int]) -> list[str]:
        """Set the replicas of several services at once. Returns the errors."""
        return [error for error in self.pool.map(lambda item: self._scale(*item), targets.items()) if error]

    # -------------------------------------------------------------- collector and sender
    def _get(self, url: str, body: Optional[bytes] = None, timeout: float = 3) -> bytes:
        with urllib.request.urlopen(urllib.request.Request(url, data=body), timeout=timeout) as answer:
            return answer.read()

    def rows(self, first: int, need: int) -> Reply:
        """Rows from second ``first`` on. Waits up to a second until ``need`` is finished."""
        got = json.loads(self._get(f"{COLLECTOR}/rows?from={first}&need={need}"))
        self._clock = (got["Now"], time.monotonic())
        return Reply(got["Now"], got["Closed"], got["Rows"], got["State"])

    def clock(self) -> float:
        return self._clock[0] + time.monotonic() - self._clock[1]

    def wait_until(self, moment: float) -> None:
        time.sleep(max(0.0, moment - self.clock()))

    def pods(self, first: int) -> list[dict]:
        return json.loads(self._get(f"{COLLECTOR}/pods?from={first}", timeout=60))

    def play(self, times: np.ndarray, seed: int, to: str = "gateway", solo: bool = False, lead: int = 4) -> int:
        """Hand the request times to the sender. Returns the clock second at which it starts."""
        status = json.loads(self._get(f"{SENDER}/status"))
        begin = int(status["now"]) + lead
        self._get(f"{SENDER}/start?at={begin}&seed={seed}&to={to}&solo={int(solo)}",
                  np.asarray(times, dtype="<u4").tobytes(), timeout=30)
        return begin

    def result(self, number: int, patience: float = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lateness and latency in microseconds and the status of every request, once all have ended."""
        limit = time.monotonic() + patience
        while json.loads(self._get(f"{SENDER}/status"))["busy"]:
            if time.monotonic() > limit:
                raise RuntimeError("requests are still open long after the end of the run")
            time.sleep(0.5)
        raw = self._get(f"{SENDER}/result", timeout=60)
        if len(raw) != 9 * number:
            raise RuntimeError(f"the sender returned {len(raw)} bytes for {number} requests")
        return (np.frombuffer(raw, "<u4", number), np.frombuffer(raw, "<u4", number, 4 * number),
                np.frombuffer(raw, np.uint8, number, 8 * number))


# ------------------------------------------------------------------------------ the loop
def rows_until(cluster: Any, first: int, need: int) -> Reply:
    """Wait as long as it takes until second ``need`` is finished. Gives up after 20 unanswered requests."""
    failures = 0
    while True:
        try:
            reply = cluster.rows(first, need)
        except (OSError, ValueError):  # no answer, a broken connection or half an answer
            failures += 1
            if failures > 20:
                raise
            time.sleep(0.5)
            continue
        if reply.closed >= need:
            return reply


def drive(cluster: Any, controller: Any, begin: int, steps: int, config: SimulatorConfig = SimulatorConfig(),
          watch: Callable[[Reply], None] = lambda reply: None) -> list[dict]:
    """Run ``controller`` for ``steps`` intervals from clock second ``begin``. Returns one record per decision.
    ``watch`` sees every answer of the collector and may raise to stop the run."""
    desk, records = Desk(config), []
    controller.reset()
    window: list[dict] = []
    unsent: dict[str, int] = {}
    for k in range(steps):
        end = begin + STEP * k
        errors: list[str] = []
        if k:  # the collector itself waits a second at most
            cluster.wait_until(end)
        try:
            reply = rows_until(cluster, end - 1, end - 1) if k == 0 else cluster.rows(end - STEP, end - 1)
            window = ([row for row in reply.rows if row["Second"] < end] if k else []) or window
        except (OSError, ValueError) as error:
            if k == 0:
                raise
            errors.append(f"collector: {error}")  # decide on the last known numbers; the age shows it
        watch(reply)
        features = desk.observe(window if k else None, reply.state)
        raw = controller.propose({"node_features": features}, config, k)
        deltas = desk.decide(raw)
        decided = cluster.clock()
        targets = {NAMES[i]: int(desk.desired[i]) for i, change in enumerate(deltas) if change}
        down = {name: n for name, n in targets.items() if deltas[NAMES.index(name)] < 0}
        up = {name: n for name, n in targets.items() if name not in down}
        # A failed call from the last step goes again, unless a new decision replaces it.
        down |= {name: n for name, n in unsent.items() if name not in targets}
        unsent = {}
        for part in (down, up):
            if part:
                failures = cluster.scale(part)
                errors += failures
                unsent |= {name: n for name, n in part.items() if any(f.startswith(name) for f in failures)}
        records.append({"step": k, "decided": decided, "age": decided - (reply.closed + 1),
                        "missing": sum(row["Missing"] for row in window),  # pods without numbers so far
                        "applied": cluster.clock() - decided, "features": features.tolist(),
                        "raw": np.asarray(raw).tolist(), "deltas": list(deltas), "ready": desk.ready.tolist(),
                        "desired": desk.desired.tolist(), "terminating": desk.terminating.tolist(), "errors": errors})
    return records
