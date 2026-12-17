"""Retrain the copying networks with more traffic just under the Database limit, then judge them.

The method is the pilot's (``headroom.pilot``): the network drives the simulator, the planner
prices every action, the network learns the cheap ones. Only the training mix changes.

    P=~/rl_autoscaler_artifacts/venv-rl/bin/python
    $P -B -m headroom.retrain train --run 3 --out DIR          # and 4, 5; rerun to resume
    $P -B -m headroom.retrain rule --out DIR                   # tune the HPA rule, dev traces
    $P -B -m headroom.retrain judge --out DIR --pilot PILOT_DIR  # once, at the end
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from headroom import fast, pilot
from rl.models import build_agent
from rl.settings import configure_torch
from rl.workloads import REGIMES

DEV_SEEDS = range(911_000_000, 911_000_210)    # settings and rule tuning
CHECK_SEEDS = range(930_000_000, 930_000_420)  # judged once
NEAR_SEEDS = range(940_000_000, 941_000_000)
NEAR_PER_RUN = 50_000
NEAR_RATES = (295.0, 340.0)  # the Database fully serves about 333 requests per second
NEAR_TYPES = ("constant", "step_jump", "gradual_ramp", "db_bottleneck")  # the others never hold such a peak
RUNS = (3, 4, 5)
WORKERS = 2  # per run; the three runs train side by side


@dataclass(frozen=True)
class Settings:
    """Chosen on the development traces; see headroom/README.md."""

    model_id: str = "m4_gatv2_gru"
    teacher: pilot.Teacher = pilot.Teacher(24, 0.9, False)
    learning_rate: float = 1e-3
    rounds: int = 12
    natural: int = 42  # episodes per round from the usual mix
    near: int = 42     # and with a sustained peak near the Database limit
    epochs: int = 4
    noise: float = 0.05

    def pilot(self) -> pilot.Settings:
        return pilot.Settings(model_id=self.model_id, teacher=self.teacher, learning_rate=self.learning_rate,
                              epochs=self.epochs, noise=self.noise)


# ------------------------------------------------------------------------------- traces
@lru_cache(maxsize=2)
def traces(which: str) -> tuple:
    block = {"dev": DEV_SEEDS, "check": CHECK_SEEDS}[which]
    return tuple(pilot.trace_for(seed, REGIMES[i % len(REGIMES)]) for i, seed in enumerate(block))


def sustained_peak(values: np.ndarray) -> float:
    """The highest one-minute mean."""
    total = np.cumsum(np.concatenate([[0.0], values]))
    return float((total[60:] - total[:-60]).max() / 60)


def near_seeds(run: int, count: int) -> list[tuple[int, str]]:
    """The first ``count`` usual draws of this run whose peak is near the limit, type by type in turn."""
    found, position = [], run * NEAR_PER_RUN
    while len(found) < count:
        seed, regime = NEAR_SEEDS[position], NEAR_TYPES[len(found) % len(NEAR_TYPES)]
        if NEAR_RATES[0] < sustained_peak(pilot.trace_for(seed, regime).values) < NEAR_RATES[1]:
            found.append((seed, regime))
        position += 1
        if position == (run + 1) * NEAR_PER_RUN:
            raise RuntimeError("this run's seed block is used up")
    return found


def round_episodes(settings: Settings, run: int, index: int) -> list[tuple[int, str]]:
    first = index * settings.natural
    episodes = [(pilot.train_seed(run, e), REGIMES[e % len(REGIMES)]) for e in range(first, first + settings.natural)]
    return episodes + near_seeds(run, (index + 1) * settings.near)[index * settings.near:]


# ------------------------------------------------------------------------------ training
def train(settings: Settings, run: int, path: Path, log=lambda entry: None) -> tuple:
    """The pilot's DAgger loop with the new mix. ``path`` holds a resumable checkpoint."""
    configure_torch()
    init, order = np.random.SeedSequence([pilot.TRAIN_SEEDS.start, run]).spawn(2)
    agent = build_agent(settings.model_id, torch.Generator().manual_seed(int(init.generate_state(1)[0])))
    rng = np.random.default_rng(order)
    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=settings.learning_rate)
    data, history, inner = pilot.Dataset(), [], settings.pilot()
    identity = {"settings": dataclasses.asdict(settings), "run": run}
    if path.exists():
        saved = torch.load(path, weights_only=False)  # our own file: it holds NumPy arrays
        if saved["identity"] != identity:
            raise ValueError(f"{path} is from a different run: {saved['identity']}")
        agent.load_state_dict(saved["agent"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        data.obs, data.regret, history = saved["obs"], saved["regret"], saved["history"]
    with ProcessPoolExecutor(WORKERS, initializer=configure_torch) as pool:
        for index in range(len(history), settings.rounds):
            for group in optimizer.param_groups:
                group["lr"] = settings.learning_rate * 0.5 * (1 + math.cos(math.pi * index / settings.rounds))
            jobs = [(agent, seed, regime, inner, 1.0 if index == 0 else 0.0,
                     settings.noise if (i // len(REGIMES)) % 2 else 0.0)
                    for i, (seed, regime) in enumerate(round_episodes(settings, run, index))]
            for obs, regret, weight in pool.map(pilot._labelled_episode, jobs, chunksize=2):
                data.add(obs, regret, weight)
            losses = [pilot.train_epoch(agent, optimizer, data, inner, rng) for _ in range(settings.epochs)]
            entry = {"round": index, "episodes": len(data.obs), "loss": losses[-1]}
            log(entry)
            history.append(entry)
            part = path.with_suffix(f".{os.getpid()}.part")
            torch.save({"identity": identity, "agent": agent.state_dict(), "optimizer": optimizer.state_dict(),
                        "rng": rng.bit_generator.state, "obs": data.obs, "regret": data.regret, "history": history},
                       part)
            part.replace(path)
    return agent, history


# ------------------------------------------------------------------------------- scoring
def ratios(rule, chosen) -> np.ndarray:
    return np.array([math.log(rule(t.values).cost / fast.hold(t.values).cost) for t in chosen])


def _network_ratio(job) -> float:
    agent, which, index = job
    values = traces(which)[index].values
    return math.log(pilot.roll(agent, values).cost / fast.hold(values).cost)


def network_ratios(pool, agent, which: str) -> np.ndarray:
    return np.array(list(pool.map(_network_ratio, [(agent, which, i) for i in range(len(traces(which)))],
                                  chunksize=10)))


def tune_rule(chosen) -> dict:
    """The best HPA setting: one target for all services, or one each, on a grid."""
    single = [((round(0.50 + 0.01 * i, 2),) * 4, tol) for i in range(46) for tol in (0.05, 0.10, 0.15)]
    each = [(t, tol) for t in itertools.product((0.55, 0.65, 0.75, 0.85, 0.95), repeat=4) for tol in (0.05, 0.10)]
    scores = [(float(ratios(lambda v: fast.hpa(v, t, tol), chosen).mean()), t, tol) for t, tol in single + each]
    score, targets, tolerance = min(scores)
    return {"targets": list(targets), "tolerance": tolerance, "score": score, "settings_tried": len(scores)}


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired over traces. ``a`` is clearly lower if the gap is at least two standard errors."""
    gap = a - b
    error = float(gap.std(ddof=1) / math.sqrt(len(gap)))
    return {"difference": float(gap.mean()), "standard_error": error, "wins": int((gap < 0).sum()),
            "traces": len(gap), "clearly_lower": bool(gap.mean() <= -2 * error)}


def judge(out: Path, pilot_dir: Path) -> dict:
    """Score everything on the check traces. Refuses to run early or twice."""
    path = out / "check.json"
    if path.exists():
        raise FileExistsError(path)
    new = [pilot.load_run(out, run)[0] for run in RUNS]
    old = [pilot.load_run(pilot_dir, run)[0] for run in pilot.FINAL_RUNS]
    rule = json.loads((out / "rule.json").read_text())
    chosen = traces("check")
    with ProcessPoolExecutor(4, initializer=configure_torch) as pool:
        new_runs = np.array([network_ratios(pool, agent, "check") for agent in new])
        old_runs = np.array([network_ratios(pool, agent, "check") for agent in old])
    tuned = ratios(lambda v: fast.hpa(v, rule["targets"], rule["tolerance"]), chosen)
    score = {"tuned_rule": tuned, "hpa_0.75": ratios(lambda v: fast.hpa(v, 0.75), chosen),
             "hpa_0.70": ratios(fast.hpa, chosen), "threshold_rule": ratios(fast.threshold, chosen),
             "planner": ratios(lambda v: fast.planner(v, False, 24, 0.9), chosen),
             "new_networks": new_runs.mean(0), "pilot_networks": old_runs.mean(0)}
    steady = np.array([trace.name == "constant" for trace in chosen])
    near = np.array([NEAR_RATES[0] < sustained_peak(trace.values) < NEAR_RATES[1] for trace in chosen])
    a = score["new_networks"]
    report = {"scores": {name: float(values.mean()) for name, values in score.items()},
              "new_runs": new_runs.mean(1).tolist(), "pilot_runs": old_runs.mean(1).tolist(),
              "against_tuned_rule": compare(a, tuned), "against_hpa_0.75": compare(a, score["hpa_0.75"]),
              "against_pilot_networks": compare(a, score["pilot_networks"]),
              "without_steady_traffic": compare(a[~steady], tuned[~steady]),
              "near_limit": compare(a[near], tuned[near]), "elsewhere": compare(a[~near], tuned[~near]),
              "by_type": {name: compare(a[i::7], tuned[i::7]) for i, name in enumerate(REGIMES)},
              "by_trace": {name: values.tolist() for name, values in score.items()}}
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("train", "rule", "judge"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=int, choices=range(20))  # the run numbers with their own seeds
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fast.library(), pilot.library()
    if args.action == "judge":
        report = judge(args.out, args.pilot)
        print(json.dumps({key: value for key, value in report.items() if key != "by_trace"}, indent=1))
        return 0
    path = args.out / ("rule.json" if args.action == "rule" else f"run{args.run}.json")
    if path.exists():
        raise FileExistsError(path)
    if args.action == "rule":
        record = tune_rule(traces("dev"))
        print(record)
    else:
        started = time.perf_counter()
        agent, history = train(Settings(), args.run, args.out / f"run{args.run}.checkpoint.pt", log=lambda e: print(
            f"  run {args.run} round {e['round']}: {e['episodes']} episodes, loss {e['loss']:.4f}", flush=True))
        torch.save(agent.state_dict(), args.out / f"run{args.run}.pt")
        record = {"run": args.run, "settings": dataclasses.asdict(Settings()), "history": history,
                  "parameters_sha256": pilot.parameters_sha256(agent), "seconds": time.perf_counter() - started}
        print(f"run {args.run} done in {record['seconds']:.0f} s")
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
