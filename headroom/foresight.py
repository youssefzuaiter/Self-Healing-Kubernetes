"""A second attempt at training on recorded traffic, with a teacher that knows the future (PLAN_FORESIGHT.md).

    P=~/rl_autoscaler_artifacts/venv-rl/bin/python
    $P -B -m headroom.foresight trial --setting F --run 0  # B, C, F with runs 0, 1, 2; rerun to resume
    $P -B -m headroom.foresight choose                     # the stopping point, once
    $P -B -m headroom.foresight final --run 10             # 10 to 19
    $P -B -m headroom.foresight freeze                     # then publish real_traffic_networks.json
    $P -B -m headroom.foresight fetch                      # the Huawei recordings, about 1.2 GB

Recordings, opponent, training loop and test recordings come from ``real_traffic.py``, which needs its
``build`` and ``rules`` steps first. Every step refuses to start before the one it needs.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from headroom import fast, pilot, real_traffic as real, unfamiliar
from rl.settings import configure_torch

HOME = real.HOME.parent / "foresight"
TRIAL_RUNS, FINAL_RUNS = real.TRIAL_RUNS, real.FINAL_RUNS
OLD = (3, 4, 5)  # setting A
LEAD = 0.02  # over the opponent, on the development windows
UNUSED = real.Moves(targets=(0.9,) * 4)  # the shared loop asks for the stopped teacher; B, C and F do not use it


def average_cost(logits: torch.Tensor, regret: torch.Tensor, settings: pilot.Settings) -> torch.Tensor:
    """Expected extra cost over an episode, plus a term that only keeps the network from being too sure.

    ``pilot.loss_of`` also rewards copying the teacher's best action. When that action depends on a
    future the network cannot see, copying teaches what is best most often, not cheapest on average.
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    return (log_probs.exp() * regret - settings.tolerance * log_probs).sum(-1).sum(-1).mean() * pilot.STEPS


# Each setting of the plan: the setting of real_traffic.py with its teacher and traffic, and the goal.
SETTINGS = {"B": ("B", pilot.loss_of), "C": ("C", pilot.loss_of), "F": ("C", average_cost)}


@contextmanager
def _goal(goal):
    """``pilot.train_epoch`` looks its goal up by name, and ``pilot.py`` must stay as published."""
    old, pilot.loss_of = pilot.loss_of, goal
    try:
        yield
    finally:
        pilot.loss_of = old


# ------------------------------------------------------------------------------- training
def train(setting: str, run: int, path: Path, **options) -> tuple:
    base, goal = SETTINGS[setting]
    with _goal(goal):
        return real.train(base, run, UNUSED, path, **options)


def train_and_save(setting: str, run: int, folder: Path, **options) -> None:
    path = folder / f"run{run}.json"
    if path.exists():
        raise FileExistsError(path)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    agent, history = train(setting, run, folder / f"run{run}.checkpoint.pt", log=lambda e: print(
        f"  {setting} run {run} round {e['round']}: {e['episodes']} episodes, loss {e['loss']:.4f}", flush=True),
        **options)
    torch.save(agent.state_dict(), folder / f"run{run}.pt")
    real.write_new(path, {"run": run, "setting": setting, "goal": SETTINGS[setting][1].__name__,
                          "settings": {"model_id": agent.model_id}, "history": history,
                          "parameters_sha256": pilot.parameters_sha256(agent),
                          "seconds": time.perf_counter() - started})
    print(f"{setting} run {run} done in {time.perf_counter() - started:.0f} s", flush=True)


def trial(setting: str, run: int) -> None:
    if run not in TRIAL_RUNS or setting not in SETTINGS:
        raise ValueError("the trials are B, C and F with runs 0, 1 and 2")
    train_and_save(setting, run, HOME / "trials" / setting)


# ------------------------------------------------------------------------------- the stopping point
def measure(networks: dict, opponent: dict, values: list, workers: int) -> dict:
    """rows[controller] is (controllers, windows, unfamiliar.COLUMNS), from the frozen simulator."""
    members = {name: [("network", one) for one in chosen] for name, chosen in networks.items()}
    members |= {"opponent": [(opponent["kind"], opponent["setting"])], "static": [("static", None)]}
    with ProcessPoolExecutor(workers, initializer=configure_torch) as pool:
        return {name: np.array(list(pool.map(real._episode, [(*one, "window", v) for one in chosen for v in values],
                                             chunksize=8))).reshape(len(chosen), len(values), -1)
                for name, chosen in members.items()}


def stopping_point(scores: dict, opponent: np.ndarray, records: list) -> dict:
    """``scores[setting]`` is (networks, windows). Section 5 of the plan, in one place."""
    azure = np.array([r["source"] == "azure" for r in records])
    azure_records = [r for r in records if r["source"] == "azure"]
    mean = {s: float(real.balanced(v.mean(0), records)) for s, v in scores.items()}
    alone = {s: float(real.balanced(v.mean(0)[azure], azure_records)) for s, v in scores.items()}
    bar, bar_azure = float(real.balanced(opponent, records)), float(real.balanced(opponent[azure], azure_records))
    chosen = min(SETTINGS, key=mean.get)  # A is there for comparison only
    lead, lead_azure = bar - mean[chosen], bar_azure - alone[chosen]
    return {"chosen": chosen, "lead": lead, "needed": LEAD, "lead_azure": lead_azure,
            "passed": lead >= LEAD - 1e-12 and lead_azure > 1e-12, "opponent": bar, "opponent_azure": bar_azure,
            "mean": mean, "azure": alone}


def analyse(rows: dict, records: list) -> dict:
    score = {name: np.log(r[:, :, 0] / rows["static"][:, :, 0]) for name, r in rows.items()}
    sources, units = [r["source"] for r in records], [r["unit"] for r in records]
    networks = [name for name in rows if name not in ("opponent", "static")]
    pairs = [(name, "opponent") for name in networks] + [("B", "A"), ("C", "B"), ("F", "C")]
    return {
        "decision": stopping_point({s: score[s] for s in networks}, score["opponent"][0], records),
        "by_network": {s: real.balanced(score[s], records).tolist() for s in networks},
        "comparisons": {f"{a} - {b}": unfamiliar.estimate(score[a] - score[b], sources, units, 0.95) for a, b in pairs},
        "means_per_window": {name: dict(zip(unfamiliar.COLUMNS, r.mean((0, 1)).tolist())) for name, r in rows.items()},
        "by_window": [{"source": r["source"], "unit": r["unit"], "sha256": r["sha256"],
                       **{name: float(score[name][:, i].mean()) for name in score if name != "static"}}
                      for i, r in enumerate(records)],
    }


def choose(workers: int) -> dict:
    path = HOME / "choice.json"
    if path.exists():
        raise FileExistsError(path)
    networks = {"A": [(unfamiliar.network_folder(run), run) for run in OLD],
                **{s: [(HOME / "trials" / s, run) for run in TRIAL_RUNS] for s in SETTINGS}}
    for setting, chosen in networks.items():
        for folder, run in chosen:
            if pilot.load_run(folder, run)[1].get("setting", "A") != setting:
                raise RuntimeError(f"{folder.name}/run{run} is not from setting {setting}")
    records, values = real.windows("development")
    opponent = json.loads((real.HOME / "rules.json").read_text())["opponent"]
    rows = measure(networks, opponent, values, workers)
    np.savez(HOME / "rows.npz", **rows)
    report = {"plan": "headroom/PLAN_FORESIGHT.md", "opponent": opponent, "windows": len(records),
              **analyse(rows, records)}
    real.write_new(path, report)
    return report


def _chosen() -> str:
    decision = json.loads((HOME / "choice.json").read_text())["decision"]
    if not decision["passed"]:
        raise RuntimeError("the work stopped at choice.json")
    return decision["chosen"]


# ------------------------------------------------------------------------------- if it goes on
def final(run: int) -> None:
    setting = _chosen()
    if run not in FINAL_RUNS:
        raise ValueError("the final runs are 10 to 19")
    train_and_save(setting, run, real.HOME / "final")  # where real_traffic.py looks for them


def freeze() -> None:
    setting = _chosen()
    for run in FINAL_RUNS:
        if pilot.load_run(real.HOME / "final", run)[1]["setting"] != setting:
            raise RuntimeError(f"run {run} has another setting")
    real.write_new(real.NETWORKS_FILE, {
        "plan": "headroom/PLAN_FORESIGHT.md", "setting": setting,
        "opponent": json.loads((real.HOME / "rules.json").read_text())["opponent"],
        "sha256": unfamiliar.hashes(real.network_files())})


def fetch() -> None:
    _chosen()
    real.fetch(real.TEST)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("trial", "choose", "final", "freeze", "fetch"))
    parser.add_argument("--setting", choices=sorted(SETTINGS))
    parser.add_argument("--run", type=int)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    fast.library(), pilot.library(), real.library()
    if args.step == "trial":
        trial(args.setting, args.run)
    elif args.step == "choose":
        report = choose(args.workers)
        print(json.dumps({k: report[k] for k in ("decision", "by_network")}, indent=1))
    elif args.step == "final":
        final(args.run)
    else:
        {"freeze": freeze, "fetch": fetch}[args.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
