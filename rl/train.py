"""Training entry point and the AT-E2E-5 throughput benchmark (SPEC_03 Sections 1.9, 5.5, 6.4, 6.6).

    python -B -m rl.train smoke --output-dir DIR       # AT-E2E-1 style: 2 iterations, 2 envs, every model
    python -B -m rl.train run --model M --seed S --config H1 --iterations K --output-dir DIR
    python -B -m rl.train benchmark --output-dir DIR   # AT-E2E-5: 10 iterations per primary model

Everything a run writes (checkpoints, logs, summaries) goes under ``--output-dir``, which
must be outside the repository. Nothing is ever overwritten.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from rl import checkpoint, evaluate, ppo, seeds, stats, workloads
from rl.collector import collect_rollout
from rl.controllers import RLController
from rl.models import build_agent
from rl.settings import (ACTION_SELECTION, ADAPTER_SCHEMA, ALL_MODELS, DEVICE, EXPECTED_TORCH_RUNTIME, FINAL,
                         GRID_BY_ID, PRIMARY_MODELS, SPEC_VERSION, STEP0_RULE, TUNING, VARIANTS, Budget, HyperParams,
                         ModelSpec, PPOSettings, check_variant, configure_torch, model_spec, require_default_config,
                         torch_runtime, variant_settings)

REPO_ROOT = Path(__file__).resolve().parents[1]
EVALUATE_EVERY = 20
BENCHMARK_ITERATIONS = 10
BENCHMARK_SEED = 12_000  # tests and smoke runs range (Section 4.4)
BENCHMARK_CONFIG = "H1"


def require_outside_repo(path: Any) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise ValueError(f"{resolved} is inside the repository; outputs must be written elsewhere")
    return resolved


def git_commit() -> str:
    """HEAD, with ``-dirty`` appended when the working tree has changes."""
    def git(*args: str) -> Optional[str]:
        try:
            result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    top, commit = git("rev-parse", "--show-toplevel"), git("rev-parse", "HEAD")
    if top is None or commit is None or Path(top).resolve() != REPO_ROOT:
        return "unavailable"
    status = git("status", "--porcelain")
    return commit + ("-dirty" if status else "")


def adapter_params(spec: ModelSpec, hp: HyperParams, settings: PPOSettings, training_seed: int, iteration: int,
                   checkpoint_sha256: str, parameters_sha256: str, train_git_commit: str) -> dict[str, Any]:
    """The flat Section 5.1 ``params``; inapplicable values are ``None``."""
    return {
        "adapter_schema": ADAPTER_SCHEMA, "spec_version": SPEC_VERSION, "model_id": spec.model_id,
        "training_seed": int(training_seed), "checkpoint_sha256": checkpoint_sha256,
        "parameters_sha256": parameters_sha256, "parameter_count": int(spec.total_params),
        "checkpoint_iteration": int(iteration), "env_steps_trained": int(iteration * settings.steps_per_iteration),
        "config_id": hp.config_id, "learning_rate": float(hp.learning_rate), "entropy_coef": float(hp.entropy_coef),
        "clip_epsilon": float(hp.clip_epsilon), "gamma": float(settings.gamma), "gae_lambda": float(settings.gae_lambda),
        "epochs": int(settings.epochs), "minibatches": int(settings.minibatches), "n_envs": int(settings.n_envs),
        "rollout_steps": int(settings.rollout_steps),
        "chunk_length": int(settings.chunk_length) if spec.recurrent else None,
        "window": spec.window, "hidden_dim": int(spec.hidden_dim), "gat_layers": spec.gat_layers,
        "gat_heads": spec.gat_heads, "gru_hidden": spec.gru_hidden, "value_scale": float(settings.value_scale),
        "max_grad_norm": float(settings.max_grad_norm), "train_git_commit": str(train_git_commit),
        "torch_version": str(torch.__version__), "device": DEVICE, "action_selection": ACTION_SELECTION,
        "step0_rule": STEP0_RULE,
    }


def train(model_id: str, training_seed: int, hp: HyperParams, iterations: int, output_dir: Any, *,
          settings: Optional[PPOSettings] = None, evaluate_every: int = EVALUATE_EVERY, validate: bool = True,
          validation_entries: Optional[Sequence[evaluate.Entry]] = None, config: Any = None,
          progress: Optional[Callable[[dict], None]] = None, variant: str = "primary") -> dict:
    """One training run. Checkpoints and validation happen at iteration 0 and every ``evaluate_every``.

    ``variant`` selects a secondary analysis (RL-34): its settings and a run-name suffix.
    """
    configure_torch()
    runtime_start = torch_runtime()  # recorded in the summary: the settings this run trained under
    require_default_config(config)
    settings = settings or variant_settings(variant)
    check_variant(variant, settings)
    spec = model_spec(model_id)
    seeds.run_kind(training_seed)
    if iterations < 0 or evaluate_every < 1:
        raise ValueError("iterations must be >= 0 and evaluate_every >= 1")
    suffix = VARIANTS[variant]["suffix"]
    run_dir = require_outside_repo(output_dir) / f"rl_{model_id}_s{training_seed}_{hp.config_id}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    wall_start = time.perf_counter()
    timings: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)

    init_stream, action_stream, minibatch_stream = seeds.training_streams(training_seed)
    agent = build_agent(model_id, seeds.torch_generator(init_stream))
    action_generator = seeds.torch_generator(action_stream)
    minibatch_rng = np.random.default_rng(minibatch_stream)
    optimizer = ppo.make_optimizer(agent, hp, settings)
    train_git_commit = git_commit()

    entries = static = None
    if validate:
        started = time.perf_counter()
        entries = list(validation_entries) if validation_entries is not None else evaluate.validation_entries()
        static = evaluate.static_costs(entries)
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
        stem = checkpoint.checkpoint_stem(model_id, training_seed, hp.config_id, iteration)
        weights_path, weights_sha = checkpoint.save_weights(run_dir, stem, agent)
        checkpoint.save_optimizer(run_dir, stem, optimizer)
        params = adapter_params(spec, hp, settings, training_seed, iteration, weights_sha,
                                checkpoint.parameters_sha256(agent), train_git_commit)
        timings["checkpoint"] += time.perf_counter() - started
        validation = None
        if validate:
            started = time.perf_counter()
            validation = evaluate.validate(RLController(agent, params), entries, static)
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
            drawn = [workloads.training_episode(training_seed, e) for e in episodes]
            resets = [seeds.training_reset_seed(training_seed, e) for e in episodes]
            drawn_at = time.perf_counter()
            buffer = collect_rollout(agent, [trace for trace, _ in drawn], resets, episodes, action_generator,
                                     settings)
            collected_at = time.perf_counter()
            if int(buffer.fallback_count.max()) != 0:
                raise RuntimeError("shield fallbacks during training: proposals must always be valid")
            prepared = ppo.prepare_rollout(buffer, agent, settings)
            prepared_at = time.perf_counter()
            update = ppo.ppo_update(agent, optimizer, prepared, hp, settings, minibatch_rng)
            updated_at = time.perf_counter()
            if not checkpoint.all_finite(agent):
                raise ppo.NumericalFailure(f"non-finite parameters after iteration {iteration}")
            adam_updates += update["updates"]
            completed = iteration
            for e, (trace, record), reset in zip(episodes, drawn, resets):
                trace_log.append({"episode": e, "reset_seed": reset, **record.as_dict()})
            row = {"event": "iteration", "iteration": iteration, **{k: v for k, v in update.items()},
                   "episode_returns": buffer.reward.sum(axis=0).tolist(),
                   "override_rate": float(buffer.override_mask[buffer.train_mask].mean()),
                   "episodes": [{"episode": e, "reset_seed": reset, **record.as_dict()}
                                for e, (_, record), reset in zip(episodes, drawn, resets)],
                   "seconds": {"trace_draw": drawn_at - iteration_start, "rollout": collected_at - drawn_at,
                               "gae": prepared_at - collected_at, "optimize": updated_at - prepared_at}}
            write_log(row)
            history.append(row)
            timings["trace_draw"] += drawn_at - iteration_start
            timings["rollout"] += collected_at - drawn_at
            timings["gae"] += prepared_at - collected_at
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
    scored = [record for record in saved if record["validation_score"] is not None]
    selected = min(scored, key=lambda record: (record["validation_score"], record["iteration"])) if scored else None
    final_score = saved[-1]["validation_score"] if saved and saved[-1]["iteration"] == iterations else None
    status = stats.run_status(status_failure, final_score, [row["entropy"] for row in history])
    timings["wall"] = time.perf_counter() - wall_start
    summary = {
        "model_id": model_id, "training_seed": int(training_seed), "config_id": hp.config_id,
        "variant": variant, "horizon_mode": settings.horizon_mode, "gamma": float(settings.gamma), "status": status,
        "failure": failure_message, "iterations_requested": iterations, "iterations_completed": completed,
        "adam_updates": adam_updates, "env_steps": completed * settings.steps_per_iteration,
        "final_parameters_sha256": checkpoint.parameters_sha256(agent), "checkpoints": saved,
        "last_finite_checkpoint": last_finite, "selected_checkpoint": selected,
        "timings": dict(timings), "counts": dict(counts), "train_git_commit": train_git_commit,
        "torch_runtime_start": runtime_start, "torch_runtime_end": torch_runtime(), "run_dir": str(run_dir),
    }
    checkpoint.write_json_new(run_dir / "summary.json", {**summary, "history": history, "trace_log": trace_log})
    summary.update(history=history, trace_log=trace_log, agent=agent)
    return summary


# ------------------------------------------------------------------------ smoke training
def smoke(output_dir: Any, models: Sequence[str] = ALL_MODELS, iterations: int = 2, n_envs: int = 2,
          training_seed: int = BENCHMARK_SEED) -> list[dict]:
    settings = PPOSettings(n_envs=n_envs)
    results = []
    for model_id in models:
        results.append(train(model_id, training_seed, GRID_BY_ID[BENCHMARK_CONFIG], iterations, output_dir,
                             settings=settings, validate=False))
    return results


# ------------------------------------------------------------------- AT-E2E-5 benchmark
def peak_rss_bytes() -> int:
    """``ru_maxrss`` is in bytes on macOS and in KiB on Linux."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def benchmark_one(model_id: str, output_dir: Any, iterations: int = BENCHMARK_ITERATIONS) -> dict:
    """The complete, unmodified pipeline for one model in this process, with timers."""
    started = time.perf_counter()
    result = train(model_id, BENCHMARK_SEED, GRID_BY_ID[BENCHMARK_CONFIG], iterations, output_dir)
    finite = all(math.isfinite(row[key]) for row in result["history"]
                 for key in ("policy_loss", "value_loss", "entropy_loss", "total_loss"))
    return {
        "model_id": model_id, "iterations": result["iterations_completed"], "env_steps": result["env_steps"],
        "adam_updates": result["adam_updates"], "status": result["status"], "losses_finite": finite,
        "timings": result["timings"], "counts": result["counts"], "peak_rss_bytes": peak_rss_bytes(),
        "in_process_seconds": time.perf_counter() - started,
        "validation_score_iteration0": result["checkpoints"][0]["validation_score"],
        "final_losses": {key: result["history"][-1][key] for key in ("policy_loss", "value_loss", "entropy_loss")},
        # Recorded inside this process, which is the one that trains and is timed.
        "torch_runtime_start": result["torch_runtime_start"], "torch_runtime_end": result["torch_runtime_end"],
        "run_dir": result["run_dir"],
    }


def machine_info() -> dict:
    def sysctl(name: str) -> Optional[str]:
        try:
            return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    import gymnasium
    info = {
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "gymnasium": gymnasium.__version__, "platform": platform.platform(), "machine": platform.machine(),
        "macos": platform.mac_ver()[0], "cpu": sysctl("machdep.cpu.brand_string"),
        "physical_cores": int(sysctl("hw.physicalcpu") or 0), "logical_cores": int(sysctl("hw.logicalcpu") or 0),
        "performance_cores": int(sysctl("hw.perflevel0.physicalcpu") or 0),
        "efficiency_cores": int(sysctl("hw.perflevel1.physicalcpu") or 0),
        "total_ram_bytes": int(sysctl("hw.memsize") or 0), "device": DEVICE, "git_commit": git_commit(),
    }
    info["available_ram_bytes"] = available_ram_bytes()
    return info


def available_ram_bytes() -> int:
    """Free, inactive, speculative and purgeable pages from ``vm_stat`` (macOS)."""
    try:
        text = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    page = int(text.split("page size of")[1].split()[0]) if "page size of" in text else 4096
    pages = 0
    for line in text.splitlines():
        key = line.split(":")[0].strip()
        if key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            pages += int(line.split(":")[1].strip().rstrip("."))
    return pages * page


def run_seconds(measured: dict, budget: Budget) -> float:
    """Projected wall-clock seconds of one run of ``budget`` from one model's measurement."""
    per_iteration = measured["timings"]["training"] / measured["iterations"]
    per_checkpoint = measured["timings"]["checkpoint"] / measured["counts"]["checkpoint"]
    per_validation = measured["timings"]["validation"] / measured["counts"]["validation"]
    return (budget.iterations * per_iteration + budget.evaluations() * (per_checkpoint + per_validation)
            + measured["timings"]["static_reference"] + measured["process_overhead_seconds"])


def makespan(durations: Sequence[float], processes: int) -> float:
    """Longest-processing-time-first assignment to ``processes`` identical workers."""
    loads = [0.0] * processes
    for duration in sorted(durations, reverse=True):
        loads[loads.index(min(loads))] += duration
    return max(loads)


def projections(measured: dict[str, dict], machine: dict) -> dict:
    gates = {
        "gate_2b_tuning": (TUNING, [(m, m, 16) for m in PRIMARY_MODELS]),
        "gate_2c_n5": (FINAL, [(m, m, 5) for m in PRIMARY_MODELS] + [("m3_gatv2_w8_complete", "m3_gatv2_w8", 5)]),
        "gate_2c_n10": (FINAL, [(m, m, 10) for m in PRIMARY_MODELS] + [("m3_gatv2_w8_complete", "m3_gatv2_w8", 10)]),
    }
    peak = max(result["peak_rss_bytes"] for result in measured.values())
    memory_bound = machine["available_ram_bytes"] // peak if peak else 0
    processes = min(machine["physical_cores"], memory_bound)
    report = {"peak_rss_bytes_max": peak, "available_ram_bytes": machine["available_ram_bytes"],
              "physical_cores": machine["physical_cores"], "memory_bound_processes": int(memory_bound),
              "P": int(processes), "parallel_feasible": processes >= 1, "gates": {}}
    for gate, (budget, plan) in gates.items():
        durations, per_model = [], {}
        for model_id, timing_from, runs in plan:
            seconds = run_seconds(measured[timing_from], budget)
            per_model[model_id] = {"runs": runs, "run_hours": seconds / 3600.0, "timing_from": timing_from}
            durations += [seconds] * runs
        entry = {"budget": budget.name, "iterations": budget.iterations, "evaluations": budget.evaluations(),
                 "runs": len(durations), "serial_hours": sum(durations) / 3600.0, "per_model": per_model}
        if processes >= 1:
            entry["parallel_hours_lpt"] = makespan(durations, processes) / 3600.0
            entry["parallel_hours_lower_bound"] = sum(durations) / processes / 3600.0
            if machine.get("performance_cores"):
                p_cores = min(machine["performance_cores"], processes)
                entry["parallel_hours_lpt_performance_cores_only"] = makespan(durations, p_cores) / 3600.0
        report["gates"][gate] = entry
    return report


def benchmark(output_dir: Any, models: Sequence[str] = PRIMARY_MODELS,
              iterations: int = BENCHMARK_ITERATIONS) -> dict:
    """AT-E2E-5. Each model runs in its own process, one after another, so peak RSS is per model.

    Torch settings are reported per model from inside the process that trained, not from this one.
    """
    configure_torch()
    root = require_outside_repo(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    measured: dict[str, dict] = {}
    for model_id in models:
        result_path = root / f"{model_id}.result.json"
        started = time.perf_counter()
        subprocess.run([sys.executable, "-B", "-m", "rl.train", "benchmark-one", "--model", model_id,
                        "--output-dir", str(root / model_id), "--result", str(result_path),
                        "--iterations", str(iterations)], cwd=REPO_ROOT, check=True)
        process_seconds = time.perf_counter() - started
        result = json.loads(result_path.read_text(encoding="utf-8"))
        accounted = sum(result["timings"].get(key, 0.0)
                        for key in ("training", "checkpoint", "validation", "static_reference"))
        result["process_seconds"] = process_seconds
        result["process_overhead_seconds"] = max(0.0, process_seconds - accounted)
        measured[model_id] = result
    machine = machine_info()
    complete = set(PRIMARY_MODELS) <= set(measured)  # projections need every primary model's timing
    report = {"benchmark": "AT-E2E-5", "spec_version": SPEC_VERSION, "iterations_per_model": iterations,
              "n_envs": PPOSettings().n_envs, "training_seed": BENCHMARK_SEED, "config_id": BENCHMARK_CONFIG,
              "machine": machine, "orchestrator_torch_runtime": torch_runtime(), "models": measured,
              "projections": projections(measured, machine) if complete else None,
              "pass": all(r["losses_finite"] and r["iterations"] == iterations
                          and r["torch_runtime_start"] == r["torch_runtime_end"] == EXPECTED_TORCH_RUNTIME
                          for r in measured.values())}
    checkpoint.write_json_new(root / "at_e2e_5_report.json", report)
    return report


# ---------------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="one training run")
    run.add_argument("--model", required=True, choices=ALL_MODELS)
    run.add_argument("--seed", required=True, type=int)
    run.add_argument("--config", required=True, choices=sorted(GRID_BY_ID))
    run.add_argument("--iterations", required=True, type=int)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--variant", default="primary", choices=sorted(VARIANTS))
    smoke_cmd = commands.add_parser("smoke", help="2 iterations, 2 environments, every model")
    smoke_cmd.add_argument("--output-dir", required=True)
    bench = commands.add_parser("benchmark", help="AT-E2E-5 throughput benchmark")
    bench.add_argument("--output-dir", required=True)
    bench.add_argument("--iterations", type=int, default=BENCHMARK_ITERATIONS)
    one = commands.add_parser("benchmark-one", help=argparse.SUPPRESS)
    one.add_argument("--model", required=True, choices=ALL_MODELS)
    one.add_argument("--output-dir", required=True)
    one.add_argument("--result", required=True)
    one.add_argument("--iterations", type=int, default=BENCHMARK_ITERATIONS)
    args = parser.parse_args(argv)

    if args.command == "run":
        result = train(args.model, args.seed, GRID_BY_ID[args.config], args.iterations, args.output_dir,
                       variant=args.variant)
        print(json.dumps({k: result[k] for k in ("status", "iterations_completed", "adam_updates", "run_dir")}))
    elif args.command == "smoke":
        for result in smoke(args.output_dir):
            print(result["model_id"], result["status"], result["adam_updates"], result["final_parameters_sha256"])
    elif args.command == "benchmark":
        report = benchmark(args.output_dir, iterations=args.iterations)
        print(json.dumps({"pass": report["pass"], "report": str(Path(args.output_dir) / "at_e2e_5_report.json")}))
    else:
        result = benchmark_one(args.model, args.output_dir, args.iterations)
        checkpoint.write_json_new(require_outside_repo(args.result), result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
