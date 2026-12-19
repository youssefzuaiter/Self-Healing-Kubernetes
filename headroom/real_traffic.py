"""Train the copying networks on recorded traffic, then test them once (PLAN_REAL_TRAFFIC.md).

    P=~/rl_autoscaler_artifacts/venv-rl/bin/python
    $P -B -m headroom.real_traffic build                      # training and development recordings
    $P -B -m headroom.real_traffic rules                      # tune both rules, fix the opponent
    $P -B -m headroom.real_traffic teacher                    # first stopping point
    $P -B -m headroom.real_traffic trial --setting D --run 0  # B, C, D, E with runs 0, 1, 2; rerun to resume
    $P -B -m headroom.real_traffic choose                     # second stopping point
    $P -B -m headroom.real_traffic final --run 10             # 10 to 19
    $P -B -m headroom.real_traffic freeze                     # then publish real_traffic_networks.json
    $P -B -m headroom.real_traffic fetch                      # the Huawei recordings, about 1.2 GB
    $P -B -m headroom.real_traffic windows
    $P -B -m headroom.real_traffic lock                       # then publish real_traffic_lock.json
    $P -B -m headroom.real_traffic score                      # once

Every step refuses to start before the one it needs. Huawei Cloud 2023: A. Joosen et al., ACM SoCC
2023, https://github.com/sir-lab/data-release, CC BY 4.0.
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import hashlib
import itertools
import json
import math
import os
import platform
import re
import subprocess
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from headroom import fast, pilot, recordings, retrain, unfamiliar
from headroom.recordings import as_trace, download
from rl.models import build_agent
from rl.settings import configure_torch
from rl.workloads import REGIMES
from sim.baselines import TunedReactiveThresholdController
from sim.workloads import WorkloadTrace

REPO = Path(__file__).resolve().parents[1]
HOME = Path.home() / "rl_autoscaler_artifacts" / "headroom" / "real_traffic"
SOURCES, TEST = HOME / "sources.npz", HOME / "test"
NETWORKS_FILE = Path(__file__).with_name("real_traffic_networks.json")
LIST = Path(__file__).with_name("real_traffic_windows.json")
LOCK = Path(__file__).with_name("real_traffic_lock.json")
RESULT = REPO / "headroom/results/real_traffic.json"

SEED = 960_000_000
USUAL_SEEDS = range(961_000_000, 961_100_000)  # 5,000 per run
NEAR_SEEDS = range(962_000_000, 963_000_000)   # 50,000 per run
CHECK_SEEDS = range(964_000_000, 964_000_420)
TRIAL_RUNS, FINAL_RUNS = (0, 1, 2), tuple(range(10, 20))

DEV_OWNERS, DEV_DAYS = 100, 10
PER_OWNER, PER_DAY = 3, 10  # windows in the tuning and development sets
MINUTES, WINDOW, MIN_CALLS = recordings.WINDOW_MINUTES, recordings.WINDOW, recordings.MIN_CALLS
ROUNDS, EPOCHS, MIX = 12, 4, (42, 21, 21)  # recorded, usual, near the Database limit
SETTINGS = {"B": ("steady", True), "C": ("future", True), "D": ("moves", True), "E": ("moves", False)}
TEACHER_LEAD, NETWORK_LEAD = 0.03, 0.01  # the two stopping points
WORKERS = 2  # per run; three runs train side by side

PRIVATE, PUBLIC = "requests_second.zip", "public_dataset.zip"
DRIVE = {PRIVATE: "11XC-gLyg1hYr39qT-oKDwzkpvseRdDIv", PUBLIC: "1RfkSxt9TddpOHiybEJFwUXfWqpsJyqSK"}
DRIVE_URL = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
PER_FUNCTION, PUBLIC_FUNCTIONS = 3, 300
NEEDED = {"huawei_private": 60, "huawei_public": 100}


def stream(*parts) -> np.random.Generator:
    digest = hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()
    return np.random.default_rng(np.random.SeedSequence([SEED, int(digest[:16], 16)]))


# ------------------------------------------------------------------------------- the new teacher
@dataclass(frozen=True)
class Moves:
    targets: tuple       # of the HPA rule that finishes each lookahead
    tolerance: float = 0.10
    futures: int = 8
    lookahead: int = 24  # control steps: 2 minutes


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    source = Path(__file__).with_name("moves.c")
    text = b"".join(source.with_name(name).read_bytes() for name in ("moves.c", "teacher.c", "fast.c"))
    path = fast.BUILD / f"moves-{hashlib.sha256(text).hexdigest()[:16]}.so"
    if not path.exists():
        fast.BUILD.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part")
        subprocess.run(["cc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-shared",
                        "-fPIC", "-o", str(part), str(source), "-lm"], check=True)
        part.replace(path)
    lib = ctypes.CDLL(str(path))
    lib.moves.argtypes = [fast._F64, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, fast._I32, fast._F64,
                          fast._I32, fast._F64, fast._I32, fast._I32, fast._F64]
    lib.moves.restype = ctypes.c_double
    return lib


def stretches(rng: np.random.Generator, steps: int, moves: Moves) -> np.ndarray:
    """Where each future starts, at every step. Neither a stretch nor the step before it overlaps the real future."""
    look, now = moves.lookahead, np.arange(steps)[:, None]
    earlier = np.maximum(now - look, 0)  # starts 1 to now - look
    first_later = now + look + 1         # and now + look + 1 to steps - look
    later = np.maximum(steps - look - first_later + 1, 0)
    if (earlier + later).min() < 1:
        raise ValueError(f"{steps} steps are too short for a lookahead of {look}")
    drawn = np.floor(rng.random((steps, moves.futures)) * (earlier + later)).astype(np.int64)
    return np.where(drawn < earlier, 1 + drawn, first_later + drawn - earlier).astype(np.int32)


def _moves(values, proposals, moves: Moves, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray, fast.Run]:
    trace, steps = fast._trace(values)
    if not (1 <= moves.futures <= 16 and 1 <= moves.lookahead <= 60 and starts.shape == (steps, moves.futures)
            and starts.min() >= 1 and starts.max() + moves.lookahead <= steps):
        raise ValueError("the stretches do not fit the trace")
    rows = None if proposals is None else fast._rows(values, proposals)
    best, regret = np.empty((steps, 4), np.int32), np.empty((steps, 4, 4))
    approved, ready, queue = np.empty((steps, 4), np.int32), np.empty((steps, 5), np.int32), np.empty((steps, 5))
    cost = library().moves(trace, steps, None if rows is None else rows.ctypes.data, moves.lookahead, moves.futures,
                           np.ascontiguousarray(starts, np.int32), fast._hpa_params(moves.targets, moves.tolerance),
                           best, regret, approved, ready, queue)
    return best, regret, fast.Run(cost, approved, ready, queue)


def teach(values, proposals, moves: Moves, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """As ``pilot.teach``: the best action and the extra cost of every one-service change, at each state visited."""
    return _moves(values, proposals, moves, starts)[:2]


def drive(values, moves: Moves, rng: np.random.Generator) -> fast.Run:
    """The teacher as a controller."""
    return _moves(values, None, moves, stretches(rng, fast._trace(values)[1], moves))[2]


# ------------------------------------------------------------------------------- recordings already here
def busy_starts(minutes: np.ndarray) -> np.ndarray:
    """Whether a window starting at each minute averages 100 calls a minute with none missing. Along axis 0."""
    missing = np.isnan(minutes)
    total = lambda x: np.concatenate([np.zeros((1, *x.shape[1:])), np.cumsum(x, 0, dtype=np.float64)])
    sums, gaps = total(np.where(missing, 0.0, minutes)), total(missing)
    return (gaps[MINUTES:] - gaps[:-MINUTES] == 0) & (sums[MINUTES:] - sums[:-MINUTES] >= MIN_CALLS - 1e-6)


class Sources:
    """Azure rows by (owner, function, day) and World Cup requests per second by day."""

    def __init__(self, azure: dict, world_cup: dict, spent: tuple) -> None:
        self.azure, self.world_cup, self.spent = azure, world_cup, spent
        self.functions: dict = defaultdict(lambda: defaultdict(list))  # owner, function: (day, start) choices
        for (owner, function, day), row in sorted(azure.items(), key=lambda item: item[0]):
            starts = np.flatnonzero(busy_starts(row))
            if len(starts):
                self.functions[owner][function] += [(day, int(start)) for start in starts]


def spent_owners() -> tuple:
    return tuple(r["unit"] for r in json.loads(recordings.LIST.read_text())["windows"] if r["source"] == "azure")


def build_sources(folder: Path, path: Path) -> None:
    rows: dict = {}
    for day, owner, (app, function), text in recordings._azure_rows(folder / recordings.AZURE_FILE):
        row, key = recordings._counts(text), (owner, f"{app}/{function}", day)
        rows[key] = rows[key] + row if key in rows else row
        if not busy_starts(rows[key]).any():
            del rows[key]
    files = {r["unit"]: r["file"] for r in json.loads(recordings.LIST.read_text())["windows"]
             if r["source"] == "world_cup"}
    counts = {f"day_{day}": recordings.read_world_cup(folder / name)[1] for day, name in files.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, rows=np.array(list(rows.values())), keys=np.array(["|".join(map(str, key)) for key in rows]), **counts)


@lru_cache(maxsize=1)
def sources() -> Sources:
    with np.load(SOURCES) as saved:
        keys = [key.split("|") for key in saved["keys"].tolist()]
        azure = {(owner, function, int(day)): row for (owner, function, day), row in zip(keys, saved["rows"])}
        world_cup = {int(name[4:]): saved[name].astype(float) for name in saved.files if name.startswith("day_")}
    return Sources(azure, world_cup, spent_owners())


@lru_cache(maxsize=1)
def groups() -> dict:
    """Training and development. No owner and no day is in both."""
    have = sources()
    fresh = sorted(set(have.functions) - set(have.spent))
    order = [fresh[i] for i in stream("split", "owners").permutation(len(fresh))]
    days = sorted(have.world_cup)
    shuffled = [days[i] for i in stream("split", "days").permutation(len(days))]
    return {"development": {"azure": sorted(order[:DEV_OWNERS]), "world_cup": sorted(shuffled[:DEV_DAYS])},
            "training": {"azure": sorted([*have.spent, *order[DEV_OWNERS:]]), "world_cup": sorted(shuffled[DEV_DAYS:])}}


def draw_window(source: str, unit, rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    """One window of an owner or day, with a new level and new noise."""
    have = sources()
    if source == "azure":
        functions = have.functions[unit]
        function = sorted(functions)[int(rng.integers(len(functions)))]
        day, start = functions[function][int(rng.integers(len(functions[function])))]
        record = {"source": source, "unit": unit, "file": function, "day": day, "start": start}
        return recordings._finish(record, have.azure[unit, function, day][start:start + MINUTES] / 60.0, 60, rng)
    counts = have.world_cup[unit]
    for _ in range(1000):
        start = int(rng.integers(len(counts) - WINDOW + 1))
        window = counts[start:start + WINDOW]
        if window.reshape(MINUTES, 60).sum(1).min() > 0:  # a minute of silence is a gap in the recording
            record = {"source": source, "unit": str(unit), "file": f"day_{unit}", "day": unit, "start": start}
            return recordings._finish(record, window.reshape(-1, 10).mean(1), 10, rng)
    raise RuntimeError(f"day {unit} has no window without a gap")


def training_window(run: int, position: int) -> tuple[dict, np.ndarray]:
    source, rng = ("azure", "world_cup")[position % 2], stream("training", run, position)
    units = groups()["training"][source]
    return draw_window(source, units[int(rng.integers(len(units)))], rng)


@lru_cache(maxsize=2)
def windows(which: str) -> tuple[list, list]:
    """The fixed windows that the rules are tuned on, or that settings are compared on."""
    chosen = groups()[{"tuning": "training", "development": "development"}[which]]
    pairs = [draw_window(source, unit, stream(which, source, unit, i))
             for source, count in (("azure", PER_OWNER), ("world_cup", PER_DAY)) for unit in chosen[source]
             for i in range(count)]
    return [record for record, _ in pairs], [values for _, values in pairs]


def balanced(scores: np.ndarray, records: list) -> np.ndarray:
    """Mean within each owner or day, then each source, then over the sources. On the last axis."""
    return unfamiliar._balanced(np.asarray(scores), [r["source"] for r in records], [r["unit"] for r in records])


# ------------------------------------------------------------------------------- the rules and the opponent
def rule_grid() -> list[tuple[str, tuple]]:
    single = [((round(0.40 + 0.01 * i, 2),) * 4, tol) for i in range(56) for tol in (0.05, 0.10, 0.15)]
    each = [(t, tol) for t in itertools.product((0.45, 0.55, 0.65, 0.75, 0.85, 0.95), repeat=4) for tol in (0.05, 0.10)]
    steps = lambda low, high: [round(low + 0.05 * i, 2) for i in range(round((high - low) / 0.05) + 1)]
    thresholds = [(high, med, low, 0.25, 0.10) for high in steps(0.60, 0.90) for med in steps(0.50, 0.80)
                  for low in steps(0.20, 0.50) if low < med < high]
    return [("rule", s) for s in single + each] + [("threshold", t) for t in thresholds]


def rule_cost(kind: str, what, values) -> float:
    return (fast.hpa(values, *what) if kind == "rule" else fast.threshold(values, what)).cost


def _grid_row(values) -> np.ndarray:
    static = fast.hold(values).cost
    return np.log([rule_cost(kind, what, values) / static for kind, what in rule_grid()])


def pick_opponent(grid: list, training: np.ndarray, development: np.ndarray) -> dict:
    """The best setting of each rule on training windows, then the better of the two on development windows."""
    best = {}
    for kind in ("rule", "threshold"):
        i = min((i for i, (k, _) in enumerate(grid) if k == kind), key=lambda i: training[i])
        best[kind] = {"kind": kind, "setting": grid[i][1], "training": float(training[i]),
                      "development": float(development[i])}
    return {"best_hpa": best["rule"], "best_threshold": best["threshold"],
            "opponent": min(best.values(), key=lambda b: b["development"])}


# ------------------------------------------------------------------------------- stopping points
def teacher_passes(teacher: float, opponent: float) -> bool:
    return teacher <= opponent - TEACHER_LEAD + 1e-12


def choose_setting(scores: dict, opponent: float) -> dict:
    mean = {setting: float(np.mean(runs)) for setting, runs in scores.items()}
    chosen = min(SETTINGS, key=mean.get)  # A is there for comparison only
    return {"mean": mean, "chosen": chosen, "passed": mean[chosen] <= opponent - NETWORK_LEAD + 1e-12}


def require_passed(path: Path) -> dict:
    record = json.loads(path.read_text())
    if not record["passed"]:
        raise RuntimeError(f"the work stopped at {path.name}")
    return record


def _drive_ratio(job) -> float:
    values, moves, index = job
    return math.log(drive(values, moves, stream("stretches", "development", index)).cost / fast.hold(values).cost)


def check_teacher(opponent: dict, development: tuple, workers: int) -> dict:
    """The first stopping point. The teacher finishes its lookahead with the best of five rules."""
    records, values = development
    bases = [Moves((target,) * 4) for target in (0.6, 0.7, 0.8, 0.9)]
    if opponent["kind"] == "rule":
        bases.insert(0, Moves(tuple(opponent["setting"][0]), opponent["setting"][1]))
    tried = []
    with ProcessPoolExecutor(workers) as pool:
        for moves in bases:
            ratios = list(pool.map(_drive_ratio, [(v, moves, i) for i, v in enumerate(values)], chunksize=4))
            tried.append({**dataclasses.asdict(moves), "development": float(balanced(ratios, records)),
                          "by_window": ratios})
            print(moves.targets, moves.tolerance, round(tried[-1]["development"], 4), flush=True)
    best = min(tried, key=lambda t: t["development"])
    other = {name: float(balanced([math.log(fast.planner(v, know, 24, 0.9).cost / fast.hold(v).cost) for v in values],
                                  records)) for name, know in (("steady_planner", False), ("planner_that_knows", True))}
    return {"opponent": opponent["development"], "teacher": best["development"],
            "lead": opponent["development"] - best["development"], "needed": TEACHER_LEAD,
            "passed": teacher_passes(best["development"], opponent["development"]),
            "moves": {k: best[k] for k in ("targets", "tolerance", "futures", "lookahead")}, "tried": tried, **other}


def moves_from(record: dict) -> Moves:
    return Moves(**{**record["moves"], "targets": tuple(record["moves"]["targets"])})


# ------------------------------------------------------------------------------- training
def near_seeds(run: int, count: int) -> list[tuple[int, str]]:
    """As ``retrain.near_seeds``, from this plan's own seeds."""
    found, position, end = [], run * retrain.NEAR_PER_RUN, (run + 1) * retrain.NEAR_PER_RUN
    while len(found) < count:
        if position == end:
            raise RuntimeError("this run's seed block is used up")
        seed, regime = NEAR_SEEDS[position], retrain.NEAR_TYPES[len(found) % len(retrain.NEAR_TYPES)]
        if retrain.NEAR_RATES[0] < retrain.sustained_peak(pilot.trace_for(seed, regime).values) < retrain.NEAR_RATES[1]:
            found.append((seed, regime))
        position += 1
    return found


_near = lru_cache(maxsize=None)(near_seeds)


def round_episodes(setting: str, run: int, index: int) -> list[tuple]:
    """("recorded", run, position) or ("generated", seed, regime) for each episode of one round."""
    recorded, usual, near = MIX if SETTINGS[setting][1] else (0, sum(MIX) // 2, sum(MIX) // 2)
    first = index * usual
    return [("recorded", run, e) for e in range(index * recorded, (index + 1) * recorded)] + \
        [("generated", USUAL_SEEDS[run * pilot.EPISODES_PER_RUN + e], REGIMES[e % len(REGIMES)])
         for e in range(first, first + usual)] + \
        [("generated", *pair) for pair in _near(run, (index + 1) * near)[index * near:]]


def episode_values(ref: tuple) -> np.ndarray:
    kind, first, second = ref
    return training_window(first, second)[1] if kind == "recorded" else pilot.trace_for(first, second).values


def label(teacher: str, moves: Moves, ref: tuple, values: np.ndarray, proposals: np.ndarray) -> np.ndarray:
    if teacher == "moves":
        return teach(values, proposals, moves, stretches(stream("stretches", *ref), len(values) // 5, moves))[1]
    return pilot.teach(values, proposals, pilot.Teacher(24, 0.9, {"steady": False, "future": True}[teacher]))[1]


def _labelled(job) -> tuple:
    agent, ref, teacher, moves, rule_share, noise = job
    values = episode_values(ref)
    episode = pilot.roll(agent, values, rule_share, noise=noise, rng=stream("noise", *ref))
    return episode.obs, label(teacher, moves, ref, values, episode.proposals), 1.0 / fast.hpa(values, 0.75).cost


def train(setting: str, run: int, moves: Moves, path: Path, log=lambda entry: None, processes: bool = True,
          schedule: int | None = None) -> tuple:
    """The loop of ``retrain.train`` with this plan's teacher and traffic. ``path`` is a resumable checkpoint."""
    configure_torch()
    settings, rounds = pilot.Settings(), schedule or ROUNDS
    init, order = np.random.SeedSequence([SEED, run]).spawn(2)
    agent = build_agent(settings.model_id, torch.Generator().manual_seed(int(init.generate_state(1)[0])))
    rng = np.random.default_rng(order)
    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=settings.learning_rate)
    data, history = pilot.Dataset(), []
    identity = {"setting": setting, "run": run, "moves": dataclasses.asdict(moves), "mix": MIX, "rounds": rounds}
    if path.exists():
        saved = torch.load(path, weights_only=False)  # our own file: it holds NumPy arrays
        if saved["identity"] != identity:
            raise ValueError(f"{path} is from a different run: {saved['identity']}")
        agent.load_state_dict(saved["agent"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        data.obs, data.regret, history = saved["obs"], saved["regret"], saved["history"]
    pool = ProcessPoolExecutor(WORKERS, initializer=configure_torch) if processes else None
    run_all = (lambda jobs: pool.map(_labelled, jobs, chunksize=2)) if pool else (lambda jobs: map(_labelled, jobs))
    try:
        for index in range(len(history), ROUNDS):
            for group in optimizer.param_groups:
                group["lr"] = settings.learning_rate * 0.5 * (1 + math.cos(math.pi * index / rounds))
            jobs = [(agent, ref, SETTINGS[setting][0], moves, 1.0 if index == 0 else 0.0,
                     settings.noise if (i // len(REGIMES)) % 2 else 0.0)
                    for i, ref in enumerate(round_episodes(setting, run, index))]
            for obs, regret, weight in run_all(jobs):
                data.add(obs, regret, weight)
            losses = [pilot.train_epoch(agent, optimizer, data, settings, rng) for _ in range(EPOCHS)]
            history.append({"round": index, "episodes": len(data.obs), "loss": losses[-1]})
            log(history[-1])
            part = path.with_suffix(f".{os.getpid()}.part")
            torch.save({"identity": identity, "agent": agent.state_dict(), "optimizer": optimizer.state_dict(),
                        "rng": rng.bit_generator.state, "obs": data.obs, "regret": data.regret, "history": history},
                       part)
            part.replace(path)
    finally:
        if pool:
            pool.shutdown()
    return agent, history


def train_and_save(setting: str, run: int, moves: Moves, folder: Path) -> None:
    path = folder / f"run{run}.json"
    if path.exists():
        raise FileExistsError(path)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    agent, history = train(setting, run, moves, folder / f"run{run}.checkpoint.pt", log=lambda e: print(
        f"  {setting} run {run} round {e['round']}: {e['episodes']} episodes, loss {e['loss']:.4f}", flush=True))
    torch.save(agent.state_dict(), folder / f"run{run}.pt")
    record = {"run": run, "setting": setting, "settings": {"model_id": agent.model_id}, "history": history,
              "moves": dataclasses.asdict(moves), "parameters_sha256": pilot.parameters_sha256(agent),
              "seconds": time.perf_counter() - started}
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"{setting} run {run} done in {record['seconds']:.0f} s", flush=True)


def _development_ratio(job) -> float:
    (folder, run), index = job
    values = windows("development")[1][index]
    return math.log(pilot.roll(pilot.load_run(folder, run)[0], values).cost / fast.hold(values).cost)


def development_scores(networks: list, workers: int) -> np.ndarray:
    records, _ = windows("development")
    jobs = [(network, i) for network in networks for i in range(len(records))]
    with ProcessPoolExecutor(workers, initializer=configure_torch) as pool:
        ratios = np.array(list(pool.map(_development_ratio, jobs, chunksize=8))).reshape(len(networks), len(records))
    return balanced(ratios, records)


# ------------------------------------------------------------------------------- the test recordings
def _days(path: Path, folder: str):
    """Day number and contents of every ``folder/day_NNN.csv`` in the archive, in order."""
    pattern = re.compile(rf"(?:^|/){folder}/day_(\d+)\.csv$")
    with zipfile.ZipFile(path) as archive:
        members = sorted((int(m[1]), name) for name in archive.namelist() if (m := pattern.search(name)))
        if not members:
            raise ValueError(f"{path.name}: no {folder}/day_*.csv inside")
        for day, name in members:
            yield day, archive.read(name)


def read_day(text: bytes, step: int) -> tuple[list[str], np.ndarray]:
    """Functions and their requests, one row per time slot of the day. Missing rows and cells are NaN."""
    header, _, body = text.replace(b"\r\n", b"\n").partition(b"\n")
    names = header.decode("ascii").replace('"', "").split(",")
    body = body.strip(b"\n").replace(b"\n", b",\n")
    while b",," in body:
        body = body.replace(b",,", b",nan,")
    table = np.fromstring(body.replace(b"\n", b""), sep=",").reshape(-1, len(names))
    if "time" not in names:
        raise ValueError(f"unexpected columns: {names[:5]}")
    slots = np.round(table[:, names.index("time")] % 86_400 / step).astype(int)
    if len(np.unique(slots)) != len(slots):
        raise ValueError("a time appears twice in one day")
    columns = [i for i, name in enumerate(names) if name.isdigit()]
    day = np.full((86_400 // step, len(columns)), np.nan, np.float32)
    day[slots] = table[:, columns]
    return [names[i] for i in columns], day


def _per_minute(day: np.ndarray) -> np.ndarray:
    return day if len(day) == 1440 else day.reshape(1440, 60, -1).sum(1)


def _source_windows(path: Path, source: str, folder: str, step: int, limit: int | None) -> list[tuple]:
    counts: dict = defaultdict(dict)  # function: {day: number of busy windows}
    for day, text in _days(path, folder):
        names, values = read_day(text, step)
        for name, number in zip(names, busy_starts(_per_minute(values)).sum(0)):
            if number:
                counts[name][day] = int(number)
    order = sorted(counts, key=int)
    order = [order[i] for i in stream(source, "functions").permutation(len(order))][:limit]
    wanted = defaultdict(list)
    for name in order:
        left, rng = dict(sorted(counts[name].items())), stream(source, name, "days")
        for _ in range(min(PER_FUNCTION, len(left))):  # different days, weighted by their busy windows
            weights = np.array(list(left.values()), float)
            day = list(left)[int(rng.choice(len(left), p=weights / weights.sum()))]
            wanted[day].append(name)
            del left[day]
    pairs = []
    for day, text in _days(path, folder):
        if day not in wanted:
            continue
        names, values = read_day(text, step)
        for name in wanted[day]:
            column, rng = values[:, names.index(name)].astype(np.float64), stream(source, name, day)
            start = int(rng.choice(np.flatnonzero(busy_starts(_per_minute(column[:, None])[:, 0]))))
            if step == 1:
                rates, bins = column[start * 60:start * 60 + WINDOW].reshape(-1, 10).mean(1), 10
            else:
                rates, bins = column[start:start + MINUTES] / 60.0, 60
            record = {"source": source, "unit": name, "file": path.name, "day": day, "start": start}
            pairs.append(recordings._finish(record, rates, bins, rng))
    return sorted(pairs, key=lambda pair: (int(pair[0]["unit"]), pair[0]["day"]))


def huawei_windows(folder: Path, public_functions: int = PUBLIC_FUNCTIONS) -> tuple[list, list]:
    pairs = _source_windows(folder / PRIVATE, "huawei_private", "requests_second", 1, None)
    pairs += _source_windows(folder / PUBLIC, "huawei_public", "requests_minute", 60, public_functions)
    return [record for record, _ in pairs], [values for _, values in pairs]


def enough(records: list) -> dict[str, int]:
    """The plan stops before scoring with fewer than 60 private or 100 public functions."""
    units = {source: len({r["unit"] for r in records if r["source"] == source}) for source in NEEDED}
    if any(units[source] < needed for source, needed in NEEDED.items()):
        raise RuntimeError(f"too few functions for the plan: {units}")
    return units


def generated_traces() -> tuple:
    return tuple(pilot.trace_for(seed, REGIMES[i % len(REGIMES)]) for i, seed in enumerate(CHECK_SEEDS))


# ------------------------------------------------------------------------------- publishing and the lock
def published(path: Path) -> bytes | None:
    """A file of this folder as it is on GitHub's main right now."""
    subprocess.run(["git", "fetch", "-q", "origin", "main"], cwd=REPO, check=True, timeout=120)
    shown = subprocess.run(["git", "show", f"FETCH_HEAD:{path.relative_to(REPO)}"], cwd=REPO, capture_output=True)
    return shown.stdout if shown.returncode == 0 else None


def network_files() -> dict[str, Path]:
    files = {f"{folder}/{path.name}": path for folder in ("sim", "rl", "rl3", "headroom")
             for pattern in ("*.py", "*.c") for path in sorted((REPO / folder).glob(pattern))}
    return files | {f"networks/run{run}.{end}": HOME / "final" / f"run{run}.{end}"
                    for run in FINAL_RUNS for end in ("pt", "json")}


def locked_files() -> dict[str, Path]:
    old = {f"old_networks/run{run}.{end}": unfamiliar.network_folder(run) / f"run{run}.{end}"
           for run in unfamiliar.NETWORKS for end in ("pt", "json")}
    ours = {f"headroom/{path.name}": path for path in (NETWORKS_FILE, LIST)}
    return network_files() | old | ours | {f"test/{path.name}": path for path in sorted(TEST.iterdir())
                                           if not path.name.startswith(".")}


def fetch(folder: Path, files: dict[str, Path] | None = None) -> None:
    unfamiliar.require_ready(NETWORKS_FILE, LIST, network_files() if files is None else files, published(NETWORKS_FILE))
    folder.mkdir(parents=True, exist_ok=True)
    for name, key in DRIVE.items():
        download(DRIVE_URL + key, folder / name)


def load_test() -> tuple[list, list]:
    records = json.loads(LIST.read_text())["windows"]
    with np.load(TEST / "windows.npz") as saved:
        traces = [as_trace(record, values) for record, values in zip(records, saved["values"])]
        if len(saved["values"]) != len(records) or any(t.sha256 != r["sha256"] for t, r in zip(traces, records)):
            raise RuntimeError("windows.npz does not match the published list")
    return records, traces


# ------------------------------------------------------------------------------- scoring
def episode(kind: str, what, trace: WorkloadTrace) -> list[float]:
    controller = TunedReactiveThresholdController(*what) if kind == "threshold" else unfamiliar.make(kind, what)
    return unfamiliar.episode(controller, trace, "unchanged")


def _episode(job) -> list[float]:
    kind, what, name, values = job
    return episode(kind, what, WorkloadTrace(name, {}, values))  # a trace cannot be sent to a process as it is


def measure(traces, new: list, old: list, opponent: dict, workers: int = 4) -> dict:
    """rows[controller] is (controllers, traces, unfamiliar.COLUMNS)."""
    fast.library(), pilot.library()
    members = {"networks": [("network", run) for run in new], "old_networks": [("network", run) for run in old],
               "opponent": [(opponent["kind"], opponent["setting"])], "old_opponent": [("rule", unfamiliar.TUNED)],
               **{name: [(name, None)] for name in ("sim_hpa", "tuned_reactive_threshold", "static")}}
    with ProcessPoolExecutor(workers, initializer=configure_torch) as pool:
        return {name: np.array(list(pool.map(_episode, [(*one, t.name, t.values) for one in chosen for t in traces],
                                             chunksize=4))).reshape(len(chosen), len(traces), -1)
                for name, chosen in members.items()}


def verdict(interval) -> str:
    low, high = interval
    if high < 0:
        return "the networks beat the tuned rule on these two recordings"
    return "the tuned rule is better on these recordings" if low > 0 else "not shown"


def analyse(rows: dict, records: list) -> dict:
    sources_, units = np.array([r["source"] for r in records]), np.array([r["unit"] for r in records])
    score = {name: np.log(values[:, :, 0] / rows["static"][:, :, 0]) for name, values in rows.items()}
    gaps, old = score["networks"] - score["opponent"], score["networks"] - score["old_networks"]
    primary = unfamiliar.estimate(gaps, sources_, units, 0.95)
    ratio = np.exp(gaps.mean(0))
    steady = np.array([r["steadiness"] < unfamiliar.STEADY for r in records])
    return {
        "against_opponent": {**primary, "verdict": verdict(primary["interval"])},
        "against_old_networks": unfamiliar.estimate(old, sources_, units, 0.95),
        "by_network": balanced(gaps, records).tolist(),
        "windows_over_10_percent": {"more": int((ratio > 1.1).sum()), "less": int((ratio < 0.9).sum())},
        "by_steadiness": {name: {"windows": int(inside.sum()), **(
            unfamiliar.estimate(gaps[:, inside], sources_[inside], units[inside], 0.95) if inside.any() else {})}
            for name, inside in (("steady", steady), ("unsteady", ~steady))},
        "scores": {name: float(balanced(values.mean(0), records)) for name, values in score.items()},
        "totals": {name: {source: dict(zip(unfamiliar.COLUMNS, values[:, sources_ == source].sum(1).mean(0).tolist()))
                          for source in sorted(set(sources_.tolist()))} for name, values in rows.items()},
        "by_trace": {name: values.mean(0).tolist() for name, values in score.items()},
    }


def score() -> None:
    unfamiliar.require_ready(LOCK, RESULT, locked_files(), published(LOCK))
    records, traces = load_test()
    enough(records)
    generated, lock = generated_traces(), json.loads(LOCK.read_text())
    if [trace.sha256 for trace in generated] != lock["generated_traces"]:
        raise RuntimeError("the generated traces changed since the lock")
    frozen = json.loads(NETWORKS_FILE.read_text())
    new = [(HOME / "final", run) for run in FINAL_RUNS]
    old = [(unfamiliar.network_folder(run), run) for run in unfamiliar.NETWORKS]
    real_rows = measure(traces, new, old, frozen["opponent"])
    print("recorded traffic: done", flush=True)
    made_rows = measure(generated, new, old, frozen["opponent"])
    np.savez(HOME / "rows.npz", **{f"{part}/{name}": values for part, rows in
                                   (("real", real_rows), ("generated", made_rows)) for name, values in rows.items()})
    made = [{"source": "generated", "unit": f"{i:03d}", "steadiness": retrain.sustained_peak(t.values) /
             max(float(t.values.mean()), 1e-9)} for i, t in enumerate(generated)]
    text = {"plan": "headroom/PLAN_REAL_TRAFFIC.md", "setting": frozen["setting"], "opponent": frozen["opponent"],
            "real": analyse(real_rows, records), "generated": analyse(made_rows, made)}
    RESULT.write_text(json.dumps(text, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print("written", RESULT.relative_to(REPO))


# ------------------------------------------------------------------------------- the steps
def write_new(path: Path, record: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("build", "rules", "teacher", "trial", "choose", "final", "freeze", "fetch",
                                         "windows", "lock", "score"))
    parser.add_argument("--setting", choices=sorted(SETTINGS))
    parser.add_argument("--run", type=int)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    step = args.step
    fast.library(), pilot.library(), library()
    if step == "build":
        if SOURCES.exists():
            raise FileExistsError(SOURCES)
        build_sources(recordings.FOLDER, SOURCES)
        print({which: {source: len(units) for source, units in group.items()} for which, group in groups().items()})
    elif step == "rules":
        score_on = {}
        with ProcessPoolExecutor(args.workers) as pool:
            for which in ("tuning", "development"):
                records, values = windows(which)
                score_on[which] = balanced(np.array(list(pool.map(_grid_row, values, chunksize=4))).T, records)
        record = pick_opponent(rule_grid(), score_on["tuning"], score_on["development"])
        defaults = {"sim_hpa": ("rule", ((0.7,) * 4, 0.10)), "tuned_reactive_threshold":
                    ("threshold", fast.THRESHOLD_DEFAULT), "old_opponent": ("rule", unfamiliar.TUNED)}
        values, records = windows("development")[1], windows("development")[0]
        for name, (kind, what) in defaults.items():
            record[name] = float(balanced([math.log(rule_cost(kind, what, v) / fast.hold(v).cost) for v in values],
                                          records))
        write_new(HOME / "rules.json", record)
        print(json.dumps(record, indent=1))
    elif step == "teacher":
        opponent = json.loads((HOME / "rules.json").read_text())["opponent"]
        record = check_teacher(opponent, windows("development"), args.workers)
        write_new(HOME / "teacher.json", record)
        print(json.dumps({k: v for k, v in record.items() if k != "tried"}, indent=1))
    elif step == "trial":
        if args.run not in TRIAL_RUNS or args.setting is None:
            parser.error("a trial needs --setting and --run 0, 1 or 2")
        train_and_save(args.setting, args.run, moves_from(require_passed(HOME / "teacher.json")),
                       HOME / "trials" / args.setting)
    elif step == "choose":
        opponent = require_passed(HOME / "teacher.json")["opponent"]
        networks = {"A": [(unfamiliar.network_folder(run), run) for run in (3, 4, 5)],
                    **{s: [(HOME / "trials" / s, run) for run in TRIAL_RUNS] for s in SETTINGS}}
        flat = development_scores([n for chosen in networks.values() for n in chosen], args.workers)
        scores = {s: flat[i * 3:i * 3 + 3].tolist() for i, s in enumerate(networks)}
        record = {"opponent": opponent, "scores": scores, **choose_setting(scores, opponent)}
        write_new(HOME / "choice.json", record)
        print(json.dumps(record, indent=1))
    elif step == "final":
        if args.run not in FINAL_RUNS:
            parser.error("the final runs are 10 to 19")
        setting = require_passed(HOME / "choice.json")["chosen"]
        train_and_save(setting, args.run, moves_from(require_passed(HOME / "teacher.json")), HOME / "final")
    elif step == "freeze":
        setting = require_passed(HOME / "choice.json")["chosen"]
        for run in FINAL_RUNS:
            if pilot.load_run(HOME / "final", run)[1]["setting"] != setting:
                raise RuntimeError(f"run {run} has another setting")
        write_new(NETWORKS_FILE, {"plan": "headroom/PLAN_REAL_TRAFFIC.md", "setting": setting,
                                  "opponent": json.loads((HOME / "rules.json").read_text())["opponent"],
                                  "sha256": unfamiliar.hashes(network_files())})
    elif step == "fetch":
        fetch(TEST)
    elif step == "windows":
        if LIST.exists():
            raise FileExistsError(LIST)
        records, values = huawei_windows(TEST)
        np.savez(TEST / "windows.npz", values=np.array(values))
        write_new(LIST, {"seed": SEED, "units": enough(records), "windows": records})
        print(enough(records), len(records), "windows")
    elif step == "lock":
        records, _ = load_test()
        write_new(LOCK, {"plan": "headroom/PLAN_REAL_TRAFFIC.md", "units": enough(records), "windows": len(records),
                         "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                      "torch": torch.__version__},
                         "generated_traces": [t.sha256 for t in generated_traces()],
                         "sha256": unfamiliar.hashes(locked_files())})
    else:
        score()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
