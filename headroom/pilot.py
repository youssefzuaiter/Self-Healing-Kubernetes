"""Imitation pilot: teach a Stage 2 network to act like a planner, instead of PPO from scratch.

The network drives the frozen simulator on training traces. At every state it reaches, a
planner tries each action in the simulator and reports how much more each one would cost
(``teacher.c``). The network is trained to pick the cheap ones, then drives again (DAgger).
At run time the network sees only the normal observation and never calls the planner.

    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B -m headroom.pilot train --run 0 --out DIR     # and 1, 2
    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B -m headroom.pilot validate --out DIR           # once, at the end

The rules fixed before validation are in headroom/README.md.
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from headroom import fast
from rl import evaluate
from rl.controllers import PARAM_KEYS, RLController
from rl.models import FrameWindows, as_frame, build_agent, build_windows
from rl.policy import greedy
from rl.settings import configure_torch
from rl.workloads import REGIMES
from rl3.workloads import draw_training_trace
from sim.env import MicroserviceMeshEnv

# New workload seeds, outside every range of SPEC_03 and SPEC_04. Every draw still goes through
# Stage 3's leakage guard, so no validation, held-out or sealed trace can appear.
TRAIN_SEEDS = range(900_000_000, 900_100_000)
DEV_SEEDS = range(910_000_000, 910_000_070)
TEST_SEEDS = range(920_000_000, 920_001_000)
EPISODES_PER_RUN = 5_000
FINAL_RUNS = (0, 1, 2)
STEPS, SERVICES, CHOICES = 360, 4, 4
WORKERS = 2  # per run; the three runs train side by side


@dataclass(frozen=True)
class Teacher:
    lookahead: int = 24
    target: float = 0.9  # of the HPA rule that finishes each lookahead
    know_future: bool = False


@dataclass(frozen=True)
class Settings:
    """Chosen on the development traces; see headroom/README.md."""

    model_id: str = "m4_gatv2_gru"
    teacher: Teacher = Teacher()
    learning_rate: float = 1e-3
    rounds: int = 12
    episodes_per_round: int = 56
    epochs: int = 4
    batch_steps: int = 1440
    noise: float = 0.05  # share of random proposals in half of the training episodes
    copy_share: float = 1.0  # weight of copying the planner's choice, next to the expected extra cost
    tolerance: float = 2e-4  # extra cost, as a share of the episode's, below which choices count as tied


# ------------------------------------------------------------------------------- traces
def trace_for(workload_seed: int, regime: str):
    return draw_training_trace(workload_seed, regime)[0]


def train_seed(run: int, episode: int) -> int:
    if not 0 <= episode < EPISODES_PER_RUN:
        raise ValueError(f"episode {episode} is outside the run's range")
    return TRAIN_SEEDS[run * EPISODES_PER_RUN + episode]


@lru_cache(maxsize=1)
def dev_traces() -> tuple:
    return tuple(trace_for(seed, REGIMES[i % len(REGIMES)]) for i, seed in enumerate(DEV_SEEDS))


# ------------------------------------------------------------------------------ teacher
@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    source = Path(__file__).with_name("teacher.c")
    digest = hashlib.sha256(source.read_bytes() + fast.SOURCE.read_bytes()).hexdigest()[:16]
    path = fast.BUILD / f"teacher-{digest}.so"
    if not path.exists():
        fast.BUILD.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part")
        subprocess.run(["cc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-shared",
                        "-fPIC", "-o", str(part), str(source), "-lm"], check=True)
        part.replace(path)
    lib = ctypes.CDLL(str(path))
    lib.teach.argtypes = [fast._F64, ctypes.c_int, fast._I32, ctypes.c_int, ctypes.c_int, fast._F64, fast._I32,
                          fast._F64]
    lib.teach.restype = None
    return lib


def teach(values, proposals, teacher: Teacher) -> tuple[np.ndarray, np.ndarray]:
    """The planner's action and the extra cost of every one-service change, at each state visited."""
    trace, steps = fast._trace(values)
    best, regret = np.empty((steps, SERVICES), np.int32), np.empty((steps, SERVICES, CHOICES))
    library().teach(trace, steps, fast._rows(values, proposals), teacher.lookahead, int(teacher.know_future),
                    fast._hpa_params(teacher.target, fast.HPA_DEFAULT[1]), best, regret)
    return best, regret


# ------------------------------------------------------------------------------ rollouts
@dataclass(frozen=True)
class Episode:
    obs: np.ndarray        # (360, 5, 9) float32, what the network saw before each decision
    proposals: np.ndarray  # (360, 4) raw proposals
    cost: float


def roll(agent, values, rule_share: float = 0.0, rule_target: float = 0.75, noise: float = 0.0,
         rng: np.random.Generator | None = None) -> Episode:
    """One episode in the frozen simulator. Each step uses the HPA rule with chance ``rule_share``."""
    env = MicroserviceMeshEnv(np.array(values))
    observation, _ = env.reset(seed=0)
    agent.eval()
    windows = None if agent.recurrent else FrameWindows(1, agent.window)
    hidden = agent.zero_state(1) if agent.recurrent else None
    obs = np.empty((STEPS, 5, 9), np.float32)
    proposals, cost = np.zeros((STEPS, SERVICES), np.int32), 0.0
    for k in range(STEPS):
        obs[k] = as_frame(observation["node_features"])
        with torch.inference_mode():
            if agent.recurrent:
                logits, hidden = agent.actor.step(torch.from_numpy(obs[k][None]), hidden)
            else:
                logits = agent.actor(torch.from_numpy(windows.push(obs[k][None])))
        if k > 0:
            proposals[k] = greedy(logits)[0].numpy() - 1
            if rule_share and (rule_share >= 1.0 or rng.random() < rule_share):
                proposals[k] = _hpa(observation["node_features"], rule_target)
            if noise:
                proposals[k] = np.where(rng.random(SERVICES) < noise, rng.integers(-1, 3, SERVICES), proposals[k])
        token = env.shield.approve(tuple(int(v) for v in proposals[k]))
        observation, reward, _, _, _ = env.step(token)
        cost -= reward
    return Episode(obs, proposals, cost)


def _hpa(features: np.ndarray, target: float) -> tuple:
    from sim.baselines import SimHPABaseline
    from sim.config import SimulatorConfig

    return SimHPABaseline(target).propose({"node_features": features}, SimulatorConfig(), 1)


def controller(agent, seed: int) -> RLController:
    """The project's own evaluation adapter around a pilot network."""
    params = dict.fromkeys(PARAM_KEYS)
    params.update(adapter_schema="pilot", model_id=agent.model_id, training_seed=int(seed),
                  parameters_sha256=parameters_sha256(agent), parameter_count=agent.parameter_count(),
                  action_selection="argmax_lowest_index", step0_rule="hold")
    return RLController(agent, params)


def parameters_sha256(agent) -> str:
    digest = hashlib.sha256()
    for name, value in agent.actor.state_dict().items():
        digest.update(name.encode() + value.numpy().tobytes())
    return digest.hexdigest()


# ------------------------------------------------------------------------------ training
class Dataset:
    """Labelled episodes. ``weight`` turns cost into a share of the episode's cost, as the score does."""

    def __init__(self) -> None:
        self.obs, self.regret = [], []

    def add(self, obs: np.ndarray, regret: np.ndarray, weight: float) -> None:
        self.obs.append(obs)
        self.regret.append((regret * weight).astype(np.float32))

    def padded(self, window: int) -> np.ndarray:
        return np.stack([np.concatenate([np.zeros((window - 1, 5, 9), np.float32), obs]) for obs in self.obs])


def windows_at(padded: np.ndarray, episodes: np.ndarray, steps: np.ndarray, window: int) -> np.ndarray:
    """The last ``window`` observations up to and including each step, oldest first."""
    return padded[episodes[:, None], steps[:, None] + np.arange(window)]


def forward(agent, obs: np.ndarray) -> torch.Tensor:
    """Logits ``(episodes, steps, 4, 4)`` for whole episodes ``(episodes, steps, 5, 9)``."""
    batch, steps = obs.shape[:2]
    if agent.recurrent:
        frames = torch.from_numpy(np.ascontiguousarray(obs.swapaxes(0, 1)))
        return agent.actor.sequence(frames, agent.zero_state(batch))[0].transpose(0, 1)
    windows = np.stack([build_windows(episode[:, None], agent.window)[:, 0] for episode in obs])
    return agent.actor(torch.from_numpy(windows.reshape(batch * steps, *windows.shape[2:]))).reshape(
        batch, steps, SERVICES, CHOICES)


def loss_of(logits: torch.Tensor, regret: torch.Tensor, settings: Settings) -> torch.Tensor:
    """Expected extra cost over an episode, plus ``copy_share`` times a tie-aware cross-entropy.

    The first term is what we want to be small, but it stops teaching once the network is sure
    of a wrong choice. The second does not, and it treats near-equal choices as equally right.
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    loss = (log_probs.exp() * regret).sum(-1).sum(-1).mean() * STEPS
    return loss - settings.copy_share * torch.logsumexp(log_probs - regret / settings.tolerance, dim=-1).mean()


def train_epoch(agent, optimizer, data: Dataset, settings: Settings, rng: np.random.Generator) -> float:
    agent.train()
    losses = []

    def step(logits, regret) -> None:
        loss = loss_of(logits, torch.from_numpy(regret), settings)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 0.5)
        optimizer.step()
        losses.append(loss.item())

    if agent.recurrent:
        size = max(1, settings.batch_steps // STEPS)
        order = rng.permutation(len(data.obs))
        for i in range(0, len(order), size):
            chosen = order[i:i + size]
            step(forward(agent, np.stack([data.obs[j] for j in chosen]))[:, 1:],
                 np.stack([data.regret[j] for j in chosen])[:, 1:])
    else:
        padded = data.padded(agent.window)
        regret = np.stack(data.regret)
        episodes, steps = np.divmod(rng.permutation(len(data.obs) * (STEPS - 1)), STEPS - 1)
        for i in range(0, len(episodes), settings.batch_steps):
            e, k = episodes[i:i + settings.batch_steps], steps[i:i + settings.batch_steps] + 1
            step(agent.actor(torch.from_numpy(windows_at(padded, e, k, agent.window))), regret[e, k])
    return float(np.mean(losses))


def _start_worker() -> None:
    configure_torch()


def _labelled_episode(job) -> tuple:
    agent, seed, regime, settings, rule_share, noise = job
    values = trace_for(seed, regime).values
    episode = roll(agent, values, rule_share, noise=noise, rng=np.random.default_rng([seed, 1]))
    _, regret = teach(values, episode.proposals, settings.teacher)
    return episode.obs, regret, 1.0 / fast.hpa(values, 0.75).cost


def _dev_ratio(job) -> float:
    agent, index = job
    values = dev_traces()[index].values
    return math.log(roll(agent, values).cost / fast.hold(values).cost)


def dev_score(pool, agent) -> tuple[float, list]:
    ratios = list(pool.map(_dev_ratio, [(agent, i) for i in range(len(DEV_SEEDS))], chunksize=4))
    return float(np.mean(ratios)), ratios


def train(pool, settings: Settings, run: int, log=print) -> tuple:
    """DAgger. Round 0 follows the HPA rule; later rounds follow the network itself."""
    configure_torch()
    init, order = np.random.SeedSequence([TRAIN_SEEDS.start, run]).spawn(2)
    agent = build_agent(settings.model_id, torch.Generator().manual_seed(int(init.generate_state(1)[0])))
    rng = np.random.default_rng(order)
    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=settings.learning_rate)
    data, history, episode = Dataset(), [], 0
    for round_index in range(settings.rounds):
        for group in optimizer.param_groups:
            group["lr"] = settings.learning_rate * 0.5 * (1 + math.cos(math.pi * round_index / settings.rounds))
        jobs = []
        for _ in range(settings.episodes_per_round):
            jobs.append((agent, train_seed(run, episode), REGIMES[episode % len(REGIMES)], settings,
                         1.0 if round_index == 0 else 0.0, settings.noise if (episode // len(REGIMES)) % 2 else 0.0))
            episode += 1
        for obs, regret, weight in pool.map(_labelled_episode, jobs, chunksize=2):
            data.add(obs, regret, weight)
        losses = [train_epoch(agent, optimizer, data, settings, rng) for _ in range(settings.epochs)]
        score, _ = dev_score(pool, agent)
        history.append({"round": round_index, "episodes": episode, "loss": losses[-1], "dev_score": score})
        log(f"  run {run} round {round_index}: loss {losses[-1]:.4f}, dev {score:.4f}")
    return agent, history


# ---------------------------------------------------------------------------- final runs
def _validation_row(job) -> dict:
    agent, seed, index = job
    trace, reset_seed = evaluate.validation_entries()[index]
    cost, metrics = evaluate.episode_cost(controller(agent, seed), trace, reset_seed)
    tuned = fast.hpa(trace.values, 0.75).cost
    static = fast.hold(trace.values).cost
    return {"index": index, "name": trace.name, "cost": cost, "log_cost_ratio": math.log(cost / static),
            "tuned_hpa_log_cost_ratio": math.log(tuned / static), "pod_seconds": metrics["total_pod_seconds"],
            "scaling_events": metrics["total_scaling_events"]}


def train_run(out: Path, run: int) -> None:
    """Train one seed and save its last network. Validation is not read here."""
    path = out / f"run{run}.json"
    if path.exists():
        raise FileExistsError(path)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(WORKERS, initializer=_start_worker) as pool:
        agent, history = train(pool, Settings(), run, log=lambda line: print(line, flush=True))
    torch.save(agent.state_dict(), out / f"run{run}.pt")
    path.write_text(json.dumps({"run": run, "settings": dataclasses.asdict(Settings()), "history": history,
                                "parameters_sha256": parameters_sha256(agent),
                                "seconds": time.perf_counter() - started}, indent=1) + "\n", encoding="utf-8")


def load_run(out: Path, run: int) -> tuple:
    record = json.loads((out / f"run{run}.json").read_text())
    agent = build_agent(record["settings"]["model_id"], None)
    agent.load_state_dict(torch.load(out / f"run{run}.pt", weights_only=True))
    if parameters_sha256(agent) != record["parameters_sha256"]:
        raise RuntimeError(f"run {run}: the saved network is not the trained one")
    return agent, record


def validate(out: Path) -> dict:
    """Score every final run on the validation traces. Refuses to run early or twice."""
    if (out / "validation.json").exists():
        raise FileExistsError(out / "validation.json")
    trained = [load_run(out, run) for run in FINAL_RUNS]
    report = {"runs": []}
    with ProcessPoolExecutor(WORKERS, initializer=_start_worker) as pool:
        for agent, record in trained:
            rows = list(pool.map(_validation_row, [(agent, record["run"], i) for i in range(21)]))
            report["runs"].append({"run": record["run"], "traces": rows,
                                   "validation_score": float(np.mean([row["log_cost_ratio"] for row in rows])),
                                   "dev_score": record["history"][-1]["dev_score"]})
    scores = [run["validation_score"] for run in report["runs"]]
    mark = float(np.mean([row["tuned_hpa_log_cost_ratio"] for row in report["runs"][0]["traces"]]))
    report.update(pass_mark=mark, mean_validation_score=float(np.mean(scores)), passed=float(np.mean(scores)) < mark)
    (out / "validation.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("train", "validate"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--run", type=int, choices=FINAL_RUNS)
    args = parser.parse_args()
    fast.library(), library()
    if args.action == "train":
        train_run(args.out, args.run)
        return 0
    report = validate(args.out)
    print(*(f"run {run['run']}: {run['validation_score']:.4f}" for run in report["runs"]), sep="\n")
    print(f"mean {report['mean_validation_score']:.4f} against {report['pass_mark']:.4f}: "
          f"{'PASS' if report['passed'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
