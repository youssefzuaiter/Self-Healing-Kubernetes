"""Costs, limits and verdicts of the cluster test (PLAN_CLUSTER.md Sections 5, 6 and 8).

Everything here works on saved numbers. Nothing talks to the cluster.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Mapping, Sequence

import numpy as np

from cluster.bridge import NAMES, STEP
from sim.config import SimulatorConfig
from sim.env import end_to_end_failure, end_to_end_latency, failure_ratio

CONFIG = SimulatorConfig()
PARTS = ("latency", "failure", "pods", "scaling")
INPUTS = ("new arrivals", "retries", "queue", "utilization", "ready pods", "pending pods", "latency", "failures",
          "cooldown")


# ------------------------------------------------------------------------------ cost
def outcomes(planned: np.ndarray, latency: np.ndarray, status: np.ndarray,
             seconds: int) -> tuple[np.ndarray, np.ndarray]:
    """Average latency in ms of the successes (nan without one) and share of failures, by second of ending."""
    ended = (planned.astype(np.int64) + latency) // 1_000_000
    inside = ended < seconds
    good = inside & (status == 1)
    succeeded = np.bincount(ended[good], minlength=seconds)
    finished = np.bincount(ended[inside], minlength=seconds)
    total = np.bincount(ended[good], weights=latency[good] / 1000.0, minlength=seconds)
    mean = np.divide(total, succeeded, out=np.full(seconds, np.nan), where=succeeded > 0)
    return mean, np.divide(finished - succeeded, finished, out=np.zeros(seconds), where=finished > 0)


def cost(latency_ms: np.ndarray, failure: np.ndarray, pods: np.ndarray, deltas: np.ndarray,
         config: SimulatorConfig = CONFIG) -> dict[str, float]:
    """SPEC_01 Section 31, summed over the run. A second without a success has its latency part at the cap."""
    over = np.where(np.isnan(latency_ms), config.slo_violation_cap,
                    np.clip((latency_ms - config.slo_ms) / config.slo_ms, 0.0, config.slo_violation_cap))
    out = {"latency": config.weight_slo * over.sum() / STEP, "failure": config.weight_failure * failure.sum() / STEP,
           "pods": config.weight_resources * (np.asarray(pods) / config.cluster_quota).sum() / STEP,
           "scaling": config.weight_scaling * np.abs(deltas).sum() / config.scaling_cost_norm}
    out = {key: float(value) for key, value in out.items()}
    return {"total": sum(out.values()), **out, "pod_seconds": float(np.sum(pods))}


def formulas(substeps: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The simulator's end-to-end latency and failure formulas, fed with counters."""
    lost = substeps["overflow"] + substeps["timeout"]
    ratio = failure_ratio(lost, substeps["completed"] + lost)
    return (np.array([end_to_end_latency(row) for row in substeps["node_latency_ms"]]),
            np.array([end_to_end_failure(1.0 - row) for row in ratio]))


def occupancy(rows: Sequence[Mapping]) -> np.ndarray:
    return np.array([sum(s[key] for s in row["Services"].values() for key in ("Ready", "Pending", "Terminating"))
                     for row in rows])


# ------------------------------------------------------------------------------ check 3
@dataclass
class Record:
    """One calibration run, from the cluster or from the simulator."""

    features: np.ndarray  # decisions x services x inputs
    completed: np.ndarray  # seconds x services, as are the next two
    timeouts: np.ndarray
    retries: np.ndarray
    ages: np.ndarray  # seconds, per decision

    def copy(self) -> "Record":
        return replace(self, **{f.name: getattr(self, f.name).copy() for f in fields(self)})


def _row(what: str, cluster: float, simulator: float | None, limit: str, passed: bool) -> dict:
    return {"what": what, "cluster": round(float(cluster), 5),
            "simulator": None if simulator is None else round(float(simulator), 5), "limit": limit,
            "passed": bool(passed)}


def _shifted(found: np.ndarray, wanted: np.ndarray) -> int:
    """How many values differ from the simulator's value at the same, the last and the next decision."""
    near = np.isclose(found, wanted, atol=1e-9)
    near[1:] |= np.isclose(found[1:], wanted[:-1], atol=1e-9)
    near[:-1] |= np.isclose(found[:-1], wanted[1:], atol=1e-9)
    return int((~near).sum())


def calibration(records: Mapping[str, tuple[Record, Record]]) -> list[dict]:
    """Every limit of check 3. ``records`` maps a run's name to the cluster's and the simulator's record."""
    rows = []
    for name in ("150", "300", "400"):
        real, simulated = records[name]
        for i, service in enumerate(NAMES):
            a, b = real.completed[:, i].mean(), simulated.completed[:, i].mean()
            rows.append(_row(f"work completed per second at {name}: {service}", a, b, "within 5%",
                             abs(a / b - 1) <= 0.05))
    real, simulated = records["400"]
    a, b = real.timeouts[:, 4].mean(), simulated.timeouts[:, 4].mean()
    rows.append(_row("database timeouts per second at 400", a, b, "within 15%", abs(a / b - 1) <= 0.15))
    again = real.retries.sum() / max(real.timeouts.sum(), 1)
    rows.append(_row("share of timed-out calls sent again", again, 0.5, "0.47 to 0.53", 0.47 <= again <= 0.53))
    for name, (real, simulated) in records.items():
        gap = real.features - simulated.features
        for i in (0, 1, 3, 7):
            mean, worst = np.abs(gap[:, :, i]).mean(), np.abs(gap[:, :, i].mean(axis=0)).max()
            rows.append(_row(f"{INPUTS[i]}, run {name}: average difference", mean, None, "at most 0.03", mean <= 0.03))
            rows.append(_row(f"{INPUTS[i]}, run {name}: shift of the worst service", worst, None, "at most 0.03",
                             worst <= 0.03))
        for i in (4, 5):
            wrong = _shifted(real.features[:, :, i], simulated.features[:, :, i])
            rows.append(_row(f"{INPUTS[i]}, run {name}: values more than one step off", wrong, None, "0", wrong == 0))
        wrong = int((real.features[:, :, 8] != simulated.features[:, :, 8]).sum())
        rows.append(_row(f"{INPUTS[8]}, run {name}: values that differ", wrong, None, "0", wrong == 0))
    oldest = max(real.ages.max() for real, _ in records.values())
    rows.append(_row("age of the newest counter", oldest, None, "at most 1.5 s", oldest <= 1.5))
    return rows


# ------------------------------------------------------------------------------ invalid runs
def invalid(run: Mapping) -> list[str]:
    """The reasons of Section 8 to repeat a run. None of them looks at the cost."""
    reasons = []
    if run["slept"] > 2:
        reasons.append(f"the Mac slept for {run['slept']:.0f} s")
    late = float(np.mean(np.asarray(run["late_ms"]) > 50))
    if late > 0.01:
        reasons.append(f"the sender was over 50 ms late for {late:.1%} of the requests")
    if run["restarts"]:
        reasons.append(f"a pod crashed ({run['restarts']} restarts)")
    good = sum(row["Missing"] == 0 and not row["Stale"] for row in run["rows"])
    if good < 0.99 * run["seconds"]:
        reasons.append(f"the collector has {good} complete seconds of {run['seconds']}")
    for name in NAMES:
        timers, slow = (sum(row["Services"][name][key] for row in run["rows"]) for key in ("Timers", "Late"))
        if slow > 0.01 * timers:
            reasons.append(f"{slow / timers:.1%} of the timers of {name} were late")
    return reasons


# ------------------------------------------------------------------------------ the main runs
def order_verdict(agree: int) -> str:
    if agree >= 11:
        return "The simulator's clear predictions hold on this cluster"
    return "Not shown" if agree >= 4 else "The predictions point the wrong way"


def level_verdict(error: float) -> str:
    return "close" if error <= 0.10 else "rough" if error <= 0.25 else "poor"


def report(runs: Sequence[Mapping]) -> dict:
    """The three separate verdicts and the tables of Section 5. A trace without both runs does not agree."""
    table: dict[int, dict[str, Mapping]] = {}
    for item in runs:
        table.setdefault(item["trace"], {})[item["controller"]] = item

    def gap(pair: Mapping, side: str, parts: Sequence[str], against: str = "ppo") -> float:
        a, b = (sum(pair[name][side][part] for part in parts) for name in (against, "rule"))
        return math.log(a / b) if a > 0 and b > 0 else float(np.sign(a - b))

    def agree(parts: Sequence[str]) -> int:
        return sum(gap(pair, "measured", parts) * gap(pair, "predicted", parts) > 0
                   for pair in table.values() if {"ppo", "rule"} <= set(pair))

    both = [pair for pair in table.values() if {"ppo", "rule"} <= set(pair)]
    ratio = {side: math.exp(np.mean([gap(pair, side, ("pod_seconds",)) for pair in both]))
             for side in ("measured", "predicted")}
    errors = [abs(math.log(item["measured"]["total"] / item["predicted"]["total"])) for item in runs]
    number = agree(("total",))
    relative = ratio["measured"] / ratio["predicted"]
    return {
        "order": {"agree": number, "of": 14, "verdict": order_verdict(number), "agree_on_pods_alone": agree(("pods",)),
                  "agree_on_latency_and_failures_alone": agree(("latency", "failure"))},
        "pods": {"measured_ratio": ratio["measured"], "predicted_ratio": ratio["predicted"],
                 "holds": 0.80 <= relative <= 1.25},
        "level": {"typical_error": float(np.median(errors)), "verdict": level_verdict(float(np.median(errors))),
                  "runs": len(errors)},
        "copying_against_rule": [
            {"trace": i, "measured": gap(pair, "measured", ("total",), "copying"),
             "predicted": gap(pair, "predicted", ("total",), "copying")}
            for i, pair in sorted(table.items()) if {"copying", "rule"} <= set(pair)],
        "error_by_position": {str(p): float(np.mean([math.log(r["measured"]["total"] / r["predicted"]["total"])
                                                     for r in runs if r["position"] == p]))
                              for p in sorted({r["position"] for r in runs})},
    }
