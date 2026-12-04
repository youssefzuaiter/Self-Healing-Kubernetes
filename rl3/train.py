"""The Stage 3 training loop (SPEC_04 Sections 2 to 4) and the D6 throughput benchmark.

    python -B -m rl3.train run --model M --arm A --seed S --iterations K --output-dir DIR [--static-cache FILE]
    python -B -m rl3.train smoke --output-dir DIR        # 2 iterations, 2 envs, every model and arm, seed 15_000
    python -B -m rl3.train benchmark --output-dir DIR    # D6: every model and arm, 2 iterations, 8 envs

It mirrors ``rl.train.train`` and reuses Stage 2's rollout, PPO, validation and checkpoint
functions unchanged. The arm adds only: the F1 mask and F3 bias (``rl3.arms``), and the F2
training reward (``rl3.reward``) between ``collect_rollout`` and ``prepare_rollout``.
Validation, selection and every statistic use the frozen reward.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from rl import checkpoint, evaluate, ppo, stats
from rl.collector import collect_rollout
from rl.seeds import torch_generator
from rl.settings import GRID_BY_ID, PPOSettings, configure_torch, require_default_config, torch_runtime
from rl.settings import EXPECTED_TORCH_RUNTIME
from rl.train import git_commit, machine_info, makespan, peak_rss_bytes, require_outside_repo
from rl3 import workloads
from rl3.arms import build_agent3
from rl3.controllers import RL3Controller, adapter_params
from rl3.reward import StaticCostCache, scale_rewards
from rl3.selection import select_checkpoint
from rl3.settings import ARMS, EVALUATE_EVERY, ITERATIONS, MODELS, SPEC_LABEL, arm, require_model

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_SEED = 15_000  # tests and smoke runs (Section 4.1)
SMOKE_ITERATIONS = 2  # Gate 3A: no run longer than 2 iterations


def run_name(model_id: str, arm_id: str, training_seed: int) -> str:
    return f"rl3_{model_id}_{arm_id}_s{training_seed}"


def checkpoint_stem(model_id: str, arm_id: str, training_seed: int, iteration: int) -> str:
    return f"{model_id}_{arm_id}_s{training_seed}_it{iteration:04d}"


def hyperparameters(model_id: str):
    """The RL-32 configuration of each Stage 3 model (Section 3)."""
    return GRID_BY_ID[MODELS[require_model(model_id)]]


def check_arguments(model_id: str, arm_id: str, training_seed: int, iterations: int, scheme: Any,
                    evaluate_every: int, config: Any) -> None:
    """Everything is checked before the run directory exists."""
    require_default_config(config)
    require_model(model_id)
    arm(arm_id)
    if scheme not in workloads.SCHEMES.values():
        raise ValueError(f"unknown seed scheme {scheme!r}")
    scheme.streams(training_seed)  # each scheme refuses seeds outside its own ranges
    if type(iterations) is not int or iterations < 0 or type(evaluate_every) is not int or evaluate_every < 1:
        raise ValueError("iterations must be an int >= 0 and evaluate_every an int >= 1")


def train3(model_id: str, arm_id: str, training_seed: int, iterations: int, output_dir: Any, *,
           scheme: Any = workloads.STAGE3, settings: Optional[PPOSettings] = None,
           evaluate_every: int = EVALUATE_EVERY, validate: bool = True,
           validation_entries: Optional[Sequence[evaluate.Entry]] = None, config: Any = None,
           static_cache: Any = None, progress: Optional[Callable[[dict], None]] = None) -> dict:
    """One Stage 3 training run. Checkpoints and validation at iteration 0 and every ``evaluate_every``.

    ``static_cache`` is the campaign's F2 cache file. A run only reads it; entries it lacks are
    replayed fresh in memory and counted, so parallel runs never write one file.
    """
    configure_torch()
    runtime_start = torch_runtime()
    check_arguments(model_id, arm_id, training_seed, iterations, scheme, evaluate_every, config)
    chosen = arm(arm_id)
    hp = hyperparameters(model_id)
    settings = settings or PPOSettings()
    root = require_outside_repo(output_dir)
    run_dir = root / run_name(model_id, arm_id, training_seed)
    run_dir.mkdir(parents=True, exist_ok=False)
    wall_start = time.perf_counter()
    timings: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)

    init_stream, action_stream, minibatch_stream = scheme.streams(training_seed)
    agent = build_agent3(model_id, arm_id, torch_generator(init_stream))
    action_generator = torch_generator(action_stream)
    minibatch_rng = np.random.default_rng(minibatch_stream)
    optimizer = ppo.make_optimizer(agent, hp, settings)
    train_git_commit = git_commit()
    cache = StaticCostCache(static_cache) if chosen.reward_scaling else None

    entries = static = None
    if validate:
        started = time.perf_counter()
        entries = list(validation_entries) if validation_entries is not None else evaluate.validation_entries()
        static = evaluate.static_costs(entries)  # the frozen reward: F2 never reaches validation
        timings["static_reference"] += time.perf_counter() - started
    log_path = run_dir / "run_log.jsonl"
    log = log_path.open("x", encoding="utf-8")
    saved: list[dict] = []
    history: list[dict] = []
    trace_log: list[dict] = []

    def write_log(record: dict) -> None:
        log.write(json.dumps(record, sort_keys=True) + "\n")
        log.flush()

    def save_and_validate(iteration: int) -> None:
        if not checkpoint.all_finite(agent):
            raise ppo.NumericalFailure(f"non-finite parameters at iteration {iteration}; not saved")
        started = time.perf_counter()
        stem = checkpoint_stem(model_id, arm_id, training_seed, iteration)
        weights_path, weights_sha = checkpoint.save_weights(run_dir, stem, agent)
        checkpoint.save_optimizer(run_dir, stem, optimizer)
        params = adapter_params(agent, arm_id, hp, settings, training_seed, iteration, weights_sha,
                                checkpoint.parameters_sha256(agent), train_git_commit)
        timings["checkpoint"] += time.perf_counter() - started
        validation = None
        if validate:
            started = time.perf_counter()
            validation = evaluate.validate(RL3Controller(agent, params), entries, static)
            timings["validation"] += time.perf_counter() - started
            counts["validation"] += 1
        started = time.perf_counter()
        record = {"iteration": iteration, "weights": str(weights_path), "checkpoint_sha256": weights_sha,
                  "parameters_sha256": params["parameters_sha256"],
                  "validation_score": None if validation is None else validation["score"]}
        write_log({"event": "checkpoint", **record})
        checkpoint.write_json_new(checkpoint.sidecar_path(weights_path), {
            "params": params, "validation": validation, "run_log_sha256": checkpoint.file_sha256(log_path)})
        timings["checkpoint"] += time.perf_counter() - started
        counts["checkpoint"] += 1
        saved.append(record)

    status_failure = False
    failure_message = None
    adam_updates = completed = 0
    try:
        save_and_validate(0)
        for iteration in range(1, iterations + 1):
            iteration_start = time.perf_counter()
            episodes = list(range((iteration - 1) * settings.n_envs, iteration * settings.n_envs))
            drawn = [workloads.training_episode(scheme, training_seed, e) for e in episodes]
            resets = [scheme.reset_seed(training_seed, e) for e in episodes]
            drawn_at = time.perf_counter()
            buffer = collect_rollout(agent, [trace for trace, _ in drawn], resets, episodes, action_generator,
                                     settings)
            collected_at = time.perf_counter()
            if int(buffer.fallback_count.max()) != 0:
                raise RuntimeError("shield fallbacks during training: proposals must always be valid")
            raw_returns = buffer.reward.sum(axis=0).tolist()
            static_costs = scaled_returns = None
            if cache is not None:
                static_costs = cache.costs([trace for trace, _ in drawn])
                buffer = scale_rewards(buffer, static_costs)
                scaled_returns = buffer.reward.sum(axis=0).tolist()
            scaled_at = time.perf_counter()
            prepared = ppo.prepare_rollout(buffer, agent, settings)
            prepared_at = time.perf_counter()
            update = ppo.ppo_update(agent, optimizer, prepared, hp, settings, minibatch_rng)
            updated_at = time.perf_counter()
            if not checkpoint.all_finite(agent):
                raise ppo.NumericalFailure(f"non-finite parameters after iteration {iteration}")
            adam_updates += update["updates"]
            completed = iteration
            records = [{"episode": e, "reset_seed": reset, **record.as_dict()}
                       for e, (_, record), reset in zip(episodes, drawn, resets)]
            trace_log.extend(records)
            row = {"event": "iteration", "iteration": iteration, **{k: v for k, v in update.items()},
                   "episode_returns": raw_returns, "episode_returns_scaled": scaled_returns,
                   "static_costs": static_costs,
                   "override_rate": float(buffer.override_mask[buffer.train_mask].mean()),
                   "episodes": records,
                   "seconds": {"trace_draw": drawn_at - iteration_start, "rollout": collected_at - drawn_at,
                               "reward_scaling": scaled_at - collected_at, "gae": prepared_at - scaled_at,
                               "optimize": updated_at - prepared_at}}
            write_log(row)
            history.append(row)
            timings["trace_draw"] += drawn_at - iteration_start
            timings["rollout"] += collected_at - drawn_at
            timings["reward_scaling"] += scaled_at - collected_at
            timings["gae"] += prepared_at - scaled_at
            timings["optimize"] += updated_at - prepared_at
            timings["training"] += time.perf_counter() - iteration_start
            if progress is not None:
                progress(row)
            if iteration % evaluate_every == 0:
                save_and_validate(iteration)
    except ppo.NumericalFailure as error:
        status_failure, failure_message = True, str(error)
        write_log({"event": "numerical_failure", "message": failure_message})
    finally:
        log.close()

    last_finite = saved[-1] if saved else None
    selected = select_checkpoint(saved)
    final_score = saved[-1]["validation_score"] if saved and saved[-1]["iteration"] == iterations else None
    status = stats.run_status(status_failure, final_score, [row["entropy"] for row in history])
    timings["wall"] = time.perf_counter() - wall_start
    summary = {
        "spec_version": SPEC_LABEL, "model_id": model_id, "arm": arm_id, "reward_scaling": chosen.reward_scaling,
        "symmetric": chosen.symmetric, "hold_bias": chosen.hold_bias, "scheme": scheme.name,
        "training_seed": int(training_seed), "config_id": hp.config_id, "gamma": float(settings.gamma),
        "status": status, "failure": failure_message, "iterations_requested": iterations,
        "iterations_completed": completed, "adam_updates": adam_updates,
        "env_steps": completed * settings.steps_per_iteration,
        "final_parameters_sha256": checkpoint.parameters_sha256(agent), "checkpoints": saved,
        "last_finite_checkpoint": last_finite, "selected_checkpoint": selected,
        "static_cache": None if cache is None else {
            "path": None if cache.path is None else str(cache.path),
            "hits": sum(len(row["static_costs"]) for row in history) - cache.computed,
            "computed": cache.computed},
        "timings": dict(timings), "counts": dict(counts), "train_git_commit": train_git_commit,
        "torch_runtime_start": runtime_start, "torch_runtime_end": torch_runtime(), "run_dir": str(run_dir),
    }
    checkpoint.write_json_new(run_dir / "summary.json", {**summary, "history": history, "trace_log": trace_log})
    summary.update(history=history, trace_log=trace_log, agent=agent)
    return summary


# ------------------------------------------------------------------------ smoke training
def smoke(output_dir: Any, iterations: int = SMOKE_ITERATIONS, n_envs: int = 2,
          training_seed: int = SMOKE_SEED) -> list[dict]:
    if iterations > SMOKE_ITERATIONS:
        raise ValueError(f"smoke runs are at most {SMOKE_ITERATIONS} iterations")
    results = []
    for model_id in MODELS:
        for chosen in ARMS:
            results.append(train3(model_id, chosen.arm_id, training_seed, iterations, output_dir,
                                  settings=PPOSettings(n_envs=n_envs), validate=False))
    return results


# --------------------------------------------------------------------- D6 benchmark
def benchmark_one(model_id: str, arm_id: str, output_dir: Any, iterations: int = SMOKE_ITERATIONS) -> dict:
    """The complete pipeline for one model and arm in this process: 8 envs and full validation."""
    started = time.perf_counter()
    result = train3(model_id, arm_id, SMOKE_SEED, iterations, output_dir)
    finite = all(math.isfinite(row[key]) for row in result["history"]
                 for key in ("policy_loss", "value_loss", "entropy_loss", "total_loss"))
    return {
        "model_id": model_id, "arm": arm_id, "iterations": result["iterations_completed"],
        "env_steps": result["env_steps"], "adam_updates": result["adam_updates"], "status": result["status"],
        "losses_finite": finite, "timings": result["timings"], "counts": result["counts"],
        "static_cache": result["static_cache"], "peak_rss_bytes": peak_rss_bytes(),
        "in_process_seconds": time.perf_counter() - started,
        "validation_score_iteration0": result["checkpoints"][0]["validation_score"],
        "torch_runtime_start": result["torch_runtime_start"], "torch_runtime_end": result["torch_runtime_end"],
        "run_dir": result["run_dir"],
    }


def run_seconds(measured: dict, iterations: int = ITERATIONS, evaluate_every: int = EVALUATE_EVERY,
                cached_static: bool = True) -> float:
    """Projected seconds of one full run. With a precomputed campaign cache, F2's replays are free."""
    timings = measured["timings"]
    per_iteration = timings["training"] / measured["iterations"]
    if cached_static:
        per_iteration -= timings.get("reward_scaling", 0.0) / measured["iterations"]
    evaluations = iterations // evaluate_every + 1
    per_checkpoint = timings["checkpoint"] / measured["counts"]["checkpoint"]
    per_validation = timings["validation"] / measured["counts"]["validation"]
    return (iterations * per_iteration + evaluations * (per_checkpoint + per_validation)
            + timings["static_reference"] + measured["process_overhead_seconds"])


def projections(measured: dict[str, dict], seconds_per_replay: Optional[float], processes: int = 4,
                overrun: float = 1.0, n_candidates: Sequence[int] = (10, 12, 15, 20, 25)) -> dict:
    """Gates 3B and 3C at ``processes`` workers, longest runs first.

    3B: 2 models x 5 arms x 3 seeds. 3C: the primary pair for N seeds and the other model for 10,
    for every (primary model, primary arm, other arm) and every N candidate; the range is reported.
    ``seconds_per_replay`` adds the F2 cache precompute, which runs before the campaign.
    """
    episodes_per_seed = ITERATIONS * PPOSettings().n_envs

    def run(model_id: str, arm_id: str) -> float:
        return run_seconds(measured[f"{model_id}__{arm_id}"]) * overrun

    def precompute(seeds: int) -> float:
        return 0.0 if seconds_per_replay is None else seeds * episodes_per_seed * seconds_per_replay * overrun

    screening = [run(m, a.arm_id) for m in MODELS for a in ARMS for _ in range(3)]
    report = {"processes": processes, "overrun_factor": overrun, "episodes_per_seed": episodes_per_seed,
              "gate_3b": {"runs": len(screening), "serial_hours": sum(screening) / 3600.0,
                          "precompute_hours": precompute(3) / 3600.0,
                          "makespan_hours": (makespan(screening, processes) + precompute(3)) / 3600.0}}
    final = {}
    for n in n_candidates:
        spans = []
        for primary in MODELS:
            other = next(m for m in MODELS if m != primary)
            for primary_arm in ARMS:
                for other_arm in ARMS:
                    durations = [run(primary, primary_arm.arm_id)] * n + [run(other, other_arm.arm_id)] * 10
                    scaled = primary_arm.reward_scaling or other_arm.reward_scaling
                    spans.append(makespan(durations, processes) + (precompute(max(n, 10)) if scaled else 0.0))
        final[str(n)] = {"runs": n + 10, "makespan_hours_min": min(spans) / 3600.0,
                         "makespan_hours_max": max(spans) / 3600.0}
    report["gate_3c"] = final
    return report


def benchmark(output_dir: Any, iterations: int = SMOKE_ITERATIONS, processes: int = 4,
              overrun: float = 1.0, seconds_per_replay: Optional[float] = None) -> dict:
    """D6. Each model and arm runs in its own process, one after another, so peak RSS is per run."""
    if iterations > SMOKE_ITERATIONS:
        raise ValueError(f"Gate 3A benchmark runs are at most {SMOKE_ITERATIONS} iterations")
    configure_torch()
    root = require_outside_repo(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    measured: dict[str, dict] = {}
    for model_id in MODELS:
        for chosen in ARMS:
            key = f"{model_id}__{chosen.arm_id}"
            result_path = root / f"{key}.result.json"
            started = time.perf_counter()
            subprocess.run([sys.executable, "-B", "-m", "rl3.train", "benchmark-one", "--model", model_id,
                            "--arm", chosen.arm_id, "--output-dir", str(root / key), "--result", str(result_path),
                            "--iterations", str(iterations)], cwd=REPO_ROOT, check=True)
            process_seconds = time.perf_counter() - started
            result = json.loads(result_path.read_text(encoding="utf-8"))
            accounted = sum(result["timings"].get(name, 0.0)
                            for name in ("training", "checkpoint", "validation", "static_reference"))
            result["process_seconds"] = process_seconds
            result["process_overhead_seconds"] = max(0.0, process_seconds - accounted)
            measured[key] = result
    report = {"diagnostic": "D6", "spec_version": SPEC_LABEL, "iterations_per_run": iterations,
              "n_envs": PPOSettings().n_envs, "training_seed": SMOKE_SEED, "machine": machine_info(),
              "orchestrator_torch_runtime": torch_runtime(), "runs": measured,
              "peak_rss_bytes_max": max(r["peak_rss_bytes"] for r in measured.values()),
              "seconds_per_static_replay": seconds_per_replay,
              "projections": projections(measured, seconds_per_replay, processes, 1.0),
              "projections_with_overrun": projections(measured, seconds_per_replay, processes, overrun),
              "pass": all(r["losses_finite"] and r["iterations"] == iterations
                          and r["torch_runtime_start"] == r["torch_runtime_end"] == EXPECTED_TORCH_RUNTIME
                          for r in measured.values())}
    checkpoint.write_json_new(root / "d6_report.json", report)
    return report


# ---------------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="one Stage 3 training run")
    run.add_argument("--model", required=True, choices=sorted(MODELS))
    run.add_argument("--arm", required=True, choices=[a.arm_id for a in ARMS])
    run.add_argument("--seed", required=True, type=int)
    run.add_argument("--iterations", type=int, default=ITERATIONS)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--static-cache")
    smoke_cmd = commands.add_parser("smoke", help="2 iterations, 2 environments, every model and arm")
    smoke_cmd.add_argument("--output-dir", required=True)
    bench = commands.add_parser("benchmark", help="D6 throughput benchmark")
    bench.add_argument("--output-dir", required=True)
    bench.add_argument("--processes", type=int, default=4)
    bench.add_argument("--overrun", type=float, default=1.0)
    bench.add_argument("--seconds-per-replay", type=float)
    one = commands.add_parser("benchmark-one", help=argparse.SUPPRESS)
    one.add_argument("--model", required=True, choices=sorted(MODELS))
    one.add_argument("--arm", required=True, choices=[a.arm_id for a in ARMS])
    one.add_argument("--output-dir", required=True)
    one.add_argument("--result", required=True)
    one.add_argument("--iterations", type=int, default=SMOKE_ITERATIONS)
    args = parser.parse_args(argv)

    if args.command == "run":
        result = train3(args.model, args.arm, args.seed, args.iterations, args.output_dir,
                        static_cache=args.static_cache)
        print(json.dumps({k: result[k] for k in ("status", "iterations_completed", "adam_updates", "run_dir")}))
    elif args.command == "smoke":
        for result in smoke(args.output_dir):
            print(result["model_id"], result["arm"], result["status"], result["adam_updates"],
                  result["final_parameters_sha256"])
    elif args.command == "benchmark":
        report = benchmark(args.output_dir, processes=args.processes, overrun=args.overrun,
                           seconds_per_replay=args.seconds_per_replay)
        print(json.dumps({"pass": report["pass"], "report": str(Path(args.output_dir) / "d6_report.json")}))
    else:
        result = benchmark_one(args.model, args.arm, args.output_dir, args.iterations)
        checkpoint.write_json_new(require_outside_repo(args.result), result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
