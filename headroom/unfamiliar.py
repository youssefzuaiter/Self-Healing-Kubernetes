"""Score the copying networks on conditions they have not seen (PLAN_UNFAMILIAR.md).

    P=~/rl_autoscaler_artifacts/venv-rl/bin/python
    $P -B -m headroom.unfamiliar lock     # after the networks are trained and the windows are built
    $P -B -m headroom.unfamiliar score    # once, after the lock is on GitHub's main

``score`` refuses to start unless headroom/unfamiliar_lock.json is the one on GitHub and every
file it lists is unchanged. It writes headroom/results/unfamiliar.json and will not replace it.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Sequence

import numpy as np
import torch

from headroom import fast, pilot, recordings, replay
from headroom.run import frozen_costs
from rl.checkpoint import file_sha256
from rl.controllers import RLController
from rl.settings import configure_torch
from rl.workloads import REGIMES
from sim.baselines import BaseController, SimHPABaseline, StaticBaseline, TunedReactiveThresholdController
from sim.config import DATABASE, NUM_SCALABLE, SimulatorConfig
from sim.runner import run_episode
from sim.workloads import WorkloadTrace

REPO = Path(__file__).resolve().parents[1]
ARTIFACTS = Path.home() / "rl_autoscaler_artifacts" / "headroom"
LOCK = Path(__file__).with_name("unfamiliar_lock.json")
RESULT = REPO / "headroom/results/unfamiliar.json"
RAW = ARTIFACTS / "unfamiliar" / "rows.npz"

NETWORKS = (3, 4, 5, 6, 7, 8, 9, 11, 13, 14)
SHIFT_SEEDS = range(951_000_000, 951_000_140)
TUNED = ((0.85, 0.75, 0.85, 0.85), 0.10)  # the opponent, as tuned for the last test
SINGLE_TARGETS = tuple(round(0.50 + 0.01 * i, 2) for i in range(46))
STEADY = 1.1  # highest one-minute mean over the window's mean
COLUMNS = ("cost", "slo_failure", "resource", "scaling", "pod_seconds", "scaling_events")


# ------------------------------------------------------------------------------- settings
def _database_calls(factor: float) -> SimulatorConfig:
    calls = [list(row) for row in SimulatorConfig().call_multiplicity]
    for row in calls:
        row[DATABASE] *= factor
    return SimulatorConfig(call_multiplicity=tuple(map(tuple, calls)))


SETTINGS = {
    "unchanged": SimulatorConfig(),
    "slower_start": SimulatorConfig(boot_seconds=(40,) * 5),
    "slower_pods": SimulatorConfig(capacity_multiplier=0.8),
    "heavier_database": _database_calls(1.25),
    "lighter_database": _database_calls(0.8),
}


# ------------------------------------------------------------------------------- controllers
class Unaware(BaseController):
    """Hands a controller the default settings, whatever the simulator really runs."""

    def __init__(self, inner: BaseController) -> None:
        super().__init__(inner.params)
        self.inner = inner

    @property
    def name(self) -> str:
        return self.inner.name

    def reset(self) -> None:
        self.inner.reset()

    def propose(self, observation, config, step_index):
        return self.inner.propose(observation, SimulatorConfig(), step_index)


class Rule(BaseController):
    """The frozen HPA rule with its own target for each service."""

    def __init__(self, targets: Sequence[float], tolerance: float) -> None:
        super().__init__({"targets": list(targets), "tolerance": tolerance})
        self.rules = [SimHPABaseline(target, tolerance) for target in targets]
        if len(self.rules) != NUM_SCALABLE:
            raise ValueError(f"need {NUM_SCALABLE} targets")

    @property
    def name(self) -> str:
        return "hpa_per_service"

    def propose(self, observation, config, step_index):
        return tuple(rule.propose(observation, config, step_index)[i] for i, rule in enumerate(self.rules))


def make(kind: str, what=None) -> BaseController:
    if kind == "network":
        folder, run = what
        return Unaware(pilot.controller(pilot.load_run(folder, run)[0], run))
    if kind == "ppo":
        return Unaware(RLController.from_checkpoint(Path(what)))
    if kind == "rule":
        return Rule(*what)
    return {"static": StaticBaseline, "sim_hpa": SimHPABaseline,
            "tuned_reactive_threshold": TunedReactiveThresholdController}[kind]()


def rule_grid() -> list[tuple[tuple[float, ...], float]]:
    """The 1,388 settings of ``retrain.tune_rule``, in its order."""
    single = [((target,) * 4, tol) for target in SINGLE_TARGETS for tol in (0.05, 0.10, 0.15)]
    return single + [(t, tol) for t in itertools.product((0.55, 0.65, 0.75, 0.85, 0.95), repeat=4)
                     for tol in (0.05, 0.10)]


# ------------------------------------------------------------------------------- running
def episode(controller: BaseController, trace, setting: str) -> list[float]:
    metrics = run_episode(controller, trace, SETTINGS[setting], seed=0)["metrics"]
    if metrics["shield_fallback_count"] != 0:
        raise RuntimeError(f"{controller.name} on {trace.name}: shield fallbacks make the score invalid")
    parts = metrics["weighted_cost_sums"]
    return [-metrics["total_reward"], parts["slo_violation"] + parts["failure_cost"], parts["resource_cost"],
            parts["scaling_cost"], float(metrics["total_pod_seconds"]), float(metrics["total_scaling_events"])]


def shift_traces() -> tuple:
    return tuple(pilot.trace_for(seed, REGIMES[i % len(REGIMES)]) for i, seed in enumerate(SHIFT_SEEDS))


@dataclass(frozen=True)
class Inputs:
    records: list            # one per real window
    windows: Sequence        # its traces
    shifted: Sequence        # traces for the changed simulator
    networks: list           # (folder, run)
    ppo: list                # checkpoint paths
    grid: list = field(default_factory=rule_grid)       # retuning on real traffic
    single: Sequence[float] = SINGLE_TARGETS            # retuning in the changed simulator


def _run(job) -> list[float]:
    kind, what, name, values, setting = job
    trace = WorkloadTrace(name, {}, values)  # a trace cannot be sent to a worker process as it is
    if kind == "planner":  # its C code has the default simulator built in
        parts = frozen_costs(trace, 0, fast.planner(trace.values, False, 24, 0.9).approved)
        return [parts["cost"], parts["slo"] + parts["failure"], parts["resources"], parts["scaling"],
                parts["pod_seconds"], math.nan]
    return episode(make(kind, what), trace, setting)


def _tune_window(job) -> np.ndarray:
    values, grid = job
    static = fast.hold(values).cost
    return np.log([fast.hpa(values, targets, tol).cost / static for targets, tol in grid])


def measure(inputs: Inputs, workers: int = 4) -> dict:
    """Every cost: rows[condition][controller] is (controllers, traces, COLUMNS)."""
    fast.library(), pilot.library()
    members = {"networks": [("network", what) for what in inputs.networks], "tuned_rule": [("rule", TUNED)],
               "sim_hpa": [("sim_hpa", None)], "tuned_reactive_threshold": [("tuned_reactive_threshold", None)],
               "static": [("static", None)]}
    only_real = {"ppo_networks": [("ppo", path) for path in inputs.ppo], "planner": [("planner", None)]}
    rows: dict = {}
    with ProcessPoolExecutor(workers, initializer=configure_torch) as pool:
        def run(chosen, traces, setting):
            jobs = [(*one, trace.name, trace.values, setting) for one in chosen for trace in traces]
            return np.array(list(pool.map(_run, jobs, chunksize=4))).reshape(len(chosen), len(traces), len(COLUMNS))

        rows["real"] = {name: run(chosen, inputs.windows, "unchanged")
                        for name, chosen in {**members, **only_real}.items() if chosen}
        tuned = pool.map(_tune_window, [(trace.values, inputs.grid) for trace in inputs.windows])
        rows["real"]["retuning"] = np.array(list(tuned)).T
        print("real traffic: done", flush=True)
        for setting in SETTINGS:
            part = {name: run(chosen, inputs.shifted, setting) for name, chosen in members.items()}
            grid = run([("rule", ((target,) * 4, TUNED[1])) for target in inputs.single], inputs.shifted, setting)
            rows[setting] = {**part, "retuning": np.log(grid[:, :, 0] / part["static"][:, :, 0])}
            print(f"{setting}: done", flush=True)
    return rows


# ------------------------------------------------------------------------------- analysis
def _balanced(values: np.ndarray, sources: Sequence[str], units: Sequence[str]) -> np.ndarray:
    """Mean within each unit, then each source, then over the sources. Works on the last axis."""
    sources, units = np.asarray(sources), np.asarray(units)
    weights = np.zeros(len(units))
    for source in np.unique(sources):
        inside = sources == source
        names, where, sizes = np.unique(units[inside], return_inverse=True, return_counts=True)
        weights[inside] = 1.0 / (sizes[where] * len(names) * len(np.unique(sources)))
    return values @ weights


def estimate(gaps: np.ndarray, sources: Sequence[str], units: Sequence[str], level: float) -> dict:
    """Section 4 of the plan. ``gaps`` is (networks, traces); below 0 means that the networks win."""
    gaps, sources, units = np.atleast_2d(gaps), np.asarray(sources), np.asarray(units)
    names = [str(name) for name in np.unique(sources)]
    by_network = _balanced(gaps, sources, units)
    variance = by_network.var(ddof=1) / len(gaps) if len(gaps) > 1 else 0.0
    for name in names:
        inside = sources == name
        means = np.array([gaps[:, inside & (units == unit)].mean() for unit in np.unique(units[inside])])
        variance += (means.var(ddof=1) / len(means) if len(means) > 1 else math.nan) / len(names) ** 2
    difference, error = float(by_network.mean()), math.sqrt(variance)
    half = NormalDist().inv_cdf(0.5 + level / 2) * error
    known = math.isfinite(error)
    result = {"difference": difference, "standard_error": error if known else None,
              "interval": [difference - half, difference + half] if known else None, "level": level}
    if len(names) > 1:
        result["by_source"] = {name: estimate(gaps[:, sources == name], sources[sources == name],
                                              units[sources == name], level) for name in names}
    return result


def verdict(interval: Sequence[float], secondary: bool = False) -> str:
    low, high = interval
    if high < 0:
        return "ahead" if secondary else "the win holds on these two recordings"
    if low > 0:
        return "behind" if secondary else \
            "the win does not hold: the tuned rule is better on these recordings"
    return "unclear" if secondary else "not shown"


def halves(sources: Sequence[str], units: Sequence[str]) -> list[int]:
    """0 or 1 for every trace. All traces of one unit are in the same half."""
    half = {}
    for source in sorted(set(sources)):
        names = sorted({unit for unit, s in zip(units, sources) if s == source})
        for position, i in enumerate(recordings.stream("halves", source).permutation(len(names))):
            half[source, names[i]] = int(position >= len(names) // 2)
    return [half[key] for key in zip(sources, units)]


def cross_tuned(scores: np.ndarray, sources: Sequence[str], units: Sequence[str],
                half: Sequence[int]) -> tuple[np.ndarray, list[int]]:
    """Score each half with the setting (a row of ``scores``) that is best on the other half."""
    half, sources, units = np.asarray(half), np.asarray(sources), np.asarray(units)
    result, picked = np.empty(scores.shape[1]), []
    for this in (0, 1):
        other = half != this
        best = int(np.argmin(_balanced(scores[:, other], sources[other], units[other])))
        picked.append(best)
        result[half == this] = scores[best, half == this]
    return result, picked


def _section(rows: dict, sources: list[str], units: list[str], settings: list, level: float, secondary: bool) -> dict:
    score = {name: np.log(values[:, :, 0] / rows["static"][:, :, 0]) for name, values in rows.items()
             if name != "retuning"}
    gaps = score["networks"] - score["tuned_rule"]
    retuned, picked = cross_tuned(rows["retuning"], sources, units, halves(sources, units))
    against = estimate(gaps, sources, units, level)
    harder = estimate(score["networks"] - retuned, sources, units, level)
    averages = {name: values.mean(0) for name, values in score.items()} | {"retuned_rule": retuned}
    return {
        "against_tuned_rule": {**against, "verdict": verdict(against["interval"], secondary)},
        "against_retuned_rule": {**harder, "verdict": verdict(harder["interval"], secondary=True)},
        "retuned_rule": [{"targets": list(settings[i][0]), "tolerance": settings[i][1]} for i in picked],
        "scores": {name: float(_balanced(values, sources, units)) for name, values in averages.items()},
        "by_network": _balanced(gaps, sources, units).tolist(),
        "totals": {name: {source: {
            column: float(total) for column, total in
            zip(COLUMNS, values[:, np.asarray(sources) == source].sum(1).mean(0)) if math.isfinite(total)}
            for source in sorted(set(sources))} for name, values in rows.items() if name != "retuning"},
        "by_trace": {name: values.tolist() for name, values in averages.items()},
    }


def report(inputs: Inputs, rows: dict) -> dict:
    sources, units = [r["source"] for r in inputs.records], [r["unit"] for r in inputs.records]
    primary = _section(rows["real"], sources, units, inputs.grid, 0.95, secondary=False)
    gaps = np.log(rows["real"]["networks"][:, :, 0] / rows["real"]["tuned_rule"][:, :, 0])
    steady = np.array([r["steadiness"] < STEADY for r in inputs.records])
    primary["by_steadiness"] = {
        name: {"windows": int(inside.sum()), **(estimate(gaps[:, inside], np.array(sources)[inside],
                                                         np.array(units)[inside], 0.95) if inside.any() else {})}
        for name, inside in (("steady", steady), ("unsteady", ~steady))}
    singles = [((target,) * 4, TUNED[1]) for target in inputs.single]
    names = ["generated"] * len(inputs.shifted)
    numbers = [f"{i:03d}" for i in range(len(inputs.shifted))]
    return {"plan": "headroom/PLAN_UNFAMILIAR.md", "networks": [run for _, run in inputs.networks],
            "primary": primary,
            "secondary": {setting: _section(rows[setting], names, numbers, singles,
                                            0.95 if setting == "unchanged" else 0.9875, secondary=True)
                          for setting in SETTINGS}}


# ------------------------------------------------------------------------------- the lock
def network_folder(run: int) -> Path:
    return ARTIFACTS / ("retrain1" if run in (3, 4, 5) else "unfamiliar")


def downloads(folder: Path) -> dict[str, Path]:
    return {f"recordings/{path.name}": path for path in sorted(folder.iterdir()) if not path.name.startswith(".")}


def locked_files() -> dict[str, Path]:
    """Everything that can change a score: code, networks, downloads and windows."""
    files = {f"{folder}/{path.name}": path for folder in ("sim", "rl", "rl3", "headroom")
             for pattern in ("*.py", "*.c") for path in sorted((REPO / folder).glob(pattern))}
    files["headroom/unfamiliar_windows.json"] = recordings.LIST
    files["results/gate2c/gate2c_selection.json"] = replay.SELECTION
    for run in NETWORKS:
        for end in ("pt", "json"):
            files[f"networks/run{run}.{end}"] = network_folder(run) / f"run{run}.{end}"
    for record in replay.ppo_runs():
        files[f"ppo/{record['run']}"] = Path(record["selected"]["weights"])
    return files | downloads(recordings.FOLDER)


def hashes(files: dict[str, Path]) -> dict[str, str]:
    return {name: file_sha256(path) for name, path in files.items()}


def published_lock() -> bytes | None:
    """The lock as it is on GitHub's main right now."""
    subprocess.run(["git", "fetch", "-q", "origin", "main"], cwd=REPO, check=True, timeout=120)
    shown = subprocess.run(["git", "show", f"FETCH_HEAD:{LOCK.relative_to(REPO)}"], cwd=REPO, capture_output=True)
    return shown.stdout if shown.returncode == 0 else None


def require_ready(lock: Path, result: Path, files: dict[str, Path], published: bytes | None) -> None:
    if result.exists():
        raise FileExistsError(result)
    if published is None or lock.read_bytes() != published:
        lock.stat()  # a missing lock is its own error
        raise RuntimeError("the lock is not on GitHub's main")
    expected, found = json.loads(published)["sha256"], hashes(files)
    if set(expected) != set(found):
        raise RuntimeError(f"the lock lists different files: {sorted(set(expected) ^ set(found))}")
    changed = [name for name in expected if expected[name] != found[name]]
    if changed:
        raise RuntimeError(f"changed since the lock: {changed}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("lock", "score"))
    action = parser.parse_args().action
    if action == "lock":
        if LOCK.exists():
            raise FileExistsError(LOCK)
        records, _ = recordings.load()
        text = {"plan": "headroom/PLAN_UNFAMILIAR.md", "units": recordings.enough(records), "windows": len(records),
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
                "shifted_traces": [trace.sha256 for trace in shift_traces()], "sha256": hashes(locked_files())}
        LOCK.write_text(json.dumps(text, indent=1) + "\n", encoding="utf-8")
        print(len(text["sha256"]), "files locked")
        return 0
    require_ready(LOCK, RESULT, locked_files(), published_lock())
    records, windows = recordings.load()
    recordings.enough(records)
    inputs = Inputs(records, windows, shift_traces(), [(network_folder(run), run) for run in NETWORKS],
                    [record["selected"]["weights"] for record in replay.ppo_runs()])
    if [trace.sha256 for trace in inputs.shifted] != json.loads(LOCK.read_text())["shifted_traces"]:
        raise RuntimeError("the generated traces changed since the lock")
    rows = measure(inputs)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    np.savez(RAW, **{f"{condition}/{name}": values for condition, part in rows.items()
                     for name, values in part.items()})
    RESULT.write_text(json.dumps(report(inputs, rows), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print("written", RESULT.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
