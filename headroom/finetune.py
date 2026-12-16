"""Fine-tune the imitation pilot's networks with PPO, in small steps, on new training traces.

The rollout, advantage and update code is Stage 2's, unchanged (``rl.collector``, ``rl.ppo``).
Three things differ from the PPO runs of Stages 2 and 3: the policy starts from a pilot network
instead of random weights, the critic is trained alone first, and each trace's reward is divided
by the tuned HPA rule's cost on it, so a 1% saving counts the same on every trace.

    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B -m headroom.finetune --run 0 \
        --pilot PILOT_DIR --out DIR                       # and 1, 2; rerun to resume
    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B -m headroom.pilot validate --out DIR
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from headroom import fast, pilot
from rl.collector import collect_rollout
from rl.ppo import ppo_update, prepare_rollout
from rl.settings import HyperParams, PPOSettings, configure_torch
from rl.workloads import REGIMES
from rl3.reward import scale_rewards

FIRST_EPISODE = 1_000  # the pilot used 0 to 671 of each run's range


@dataclass(frozen=True)
class Settings:
    """Chosen on the development traces; see headroom/README.md."""

    learning_rate: float = 3e-4  # of the policy; falls linearly to zero
    critic_learning_rate: float = 1e-3
    clip_epsilon: float = 0.1
    entropy_coef: float = 0.0
    gamma: float = 0.99
    warmup: int = 10  # critic-only iterations
    iterations: int = 60
    episodes: int = 14  # per iteration, two of each traffic type
    checkpoint_every: int = 5

    @property
    def total_episodes(self) -> int:
        return (self.warmup + self.iterations) * self.episodes

    def ppo(self) -> tuple[HyperParams, PPOSettings]:
        return (HyperParams("finetune", self.learning_rate, self.entropy_coef, self.clip_epsilon),
                PPOSettings(gamma=self.gamma, n_envs=self.episodes))


def episode_seed(run: int, index: int) -> int:
    return pilot.train_seed(run, FIRST_EPISODE + index)


def collect(agent, settings: Settings, run: int, iteration: int, generator: torch.Generator):
    """Sampled rollouts on new traces, with rewards as shares of the tuned HPA rule's mean step cost."""
    indices = range(iteration * settings.episodes, (iteration + 1) * settings.episodes)
    traces = [pilot.trace_for(episode_seed(run, i), REGIMES[i % len(REGIMES)]) for i in indices]
    buffer = collect_rollout(agent, traces, [0] * len(traces), list(indices), generator, settings.ppo()[1])
    return scale_rewards(buffer, [fast.hpa(trace.values, 0.75).cost for trace in traces]), traces


def train(start, settings: Settings, run: int, path: Path, log=lambda entry: None) -> tuple:
    """Fine-tune a copy of ``start``. ``path`` holds a resumable checkpoint."""
    configure_torch()
    agent = copy.deepcopy(start)
    optimizer = torch.optim.Adam([{"params": list(agent.actor.parameters())},
                                  {"params": list(agent.critic.parameters()), "lr": settings.critic_learning_rate}],
                                 lr=settings.learning_rate, eps=1e-5)
    sampling, order = np.random.SeedSequence([pilot.TRAIN_SEEDS.start, run, 1]).spawn(2)
    generator = torch.Generator().manual_seed(int(sampling.generate_state(1)[0]))
    rng = np.random.default_rng(order)
    identity = {"settings": dataclasses.asdict(settings), "run": run, "start": pilot.parameters_sha256(start)}
    history: list[dict] = []
    if path.exists():
        saved = torch.load(path, weights_only=False)  # our own file: it holds NumPy generator state
        if saved["identity"] != identity:
            raise ValueError(f"{path} is from a different run: {saved['identity']}")
        agent.load_state_dict(saved["agent"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator"])
        rng.bit_generator.state = saved["rng"]
        history = saved["history"]

    hp, ppo = settings.ppo()
    total = settings.warmup + settings.iterations
    for iteration in range(len(history), total):
        tuning = iteration >= settings.warmup
        agent.actor.requires_grad_(tuning)
        optimizer.param_groups[0]["lr"] = settings.learning_rate * (total - iteration) / max(1, settings.iterations)
        buffer, _ = collect(agent, settings, run, iteration, generator)
        summary = ppo_update(agent, optimizer, prepare_rollout(buffer, agent, ppo), hp, ppo, rng)
        entry = {"iteration": iteration, "tuning": tuning,
                 "sampled_cost_ratio": float(-buffer.reward.sum(axis=0).mean() / 360)}
        entry.update({key: summary[key] for key in ("value_loss", "entropy", "approx_kl", "clip_fraction",
                                                    "explained_variance")})
        log(entry)
        history.append(entry)
        if len(history) % settings.checkpoint_every == 0 or len(history) == total:
            part = path.with_suffix(f".{os.getpid()}.part")
            torch.save({"identity": identity, "agent": agent.state_dict(), "optimizer": optimizer.state_dict(),
                        "generator": generator.get_state(), "rng": rng.bit_generator.state, "history": history}, part)
            part.replace(path)
    agent.actor.requires_grad_(True)
    return agent, history


def dev_ratios(agent) -> np.ndarray:
    return np.array([pilot._dev_ratio((agent, i)) for i in range(len(pilot.DEV_SEEDS))])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=int, choices=pilot.FINAL_RUNS, required=True)
    parser.add_argument("--pilot", type=Path, required=True, help="directory of the pilot's networks")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record_path = args.out / f"run{args.run}.json"
    if record_path.exists():
        raise FileExistsError(record_path)
    args.out.mkdir(parents=True, exist_ok=True)
    configure_torch()
    start, pilot_record = pilot.load_run(args.pilot, args.run)
    started = time.perf_counter()

    def log(entry) -> None:
        if entry["iteration"] % 5 == 4:
            print(f"  run {args.run} iteration {entry['iteration'] + 1}: sampled cost ratio "
                  f"{entry['sampled_cost_ratio']:.3f}, KL {entry['approx_kl']:.4f}, "
                  f"value fit {entry['explained_variance']:.2f}", flush=True)

    agent, history = train(start, Settings(), args.run, args.out / f"run{args.run}.checkpoint.pt", log)
    score = float(dev_ratios(agent).mean())
    torch.save(agent.state_dict(), args.out / f"run{args.run}.pt")
    settings = {"model_id": agent.model_id, **dataclasses.asdict(Settings())}
    record_path.write_text(json.dumps({
        "run": args.run, "settings": settings, "pilot_parameters_sha256": pilot_record["parameters_sha256"],
        "parameters_sha256": pilot.parameters_sha256(agent), "seconds": time.perf_counter() - started,
        "history": [*history, {"dev_score": score}]}, indent=1) + "\n", encoding="utf-8")
    print(f"run {args.run}: dev {score:.4f}, before fine-tuning {pilot_record['history'][-1]['dev_score']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
