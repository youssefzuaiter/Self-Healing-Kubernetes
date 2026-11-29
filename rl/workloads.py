"""Training, validation and held-out traces, and the leakage guard (SPEC_03 Section 4).

Every trace is built by the frozen ``sim.workloads`` generators with ``horizon = 1800``,
except GEN-16..18, which are new ``WorkloadTrace`` objects built here.
Attempt ``a`` of an episode with identity ``workload_seed`` uses
``param_ss, gen_ss = np.random.SeedSequence([workload_seed, a]).spawn(2)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Mapping, Optional

import numpy as np

from rl import seeds
from sim import workloads as frozen
from sim.workloads import WorkloadTrace

HORIZON = 1800
MAX_ATTEMPTS = 100
NEAR_DUPLICATE_RPS = 10.0
REGIMES = ("constant", "step_jump", "gradual_ramp", "flash_crowd", "burst_and_drop", "db_bottleneck",
           "seeded_bursty_poisson")


def draw_parameters(regime: str, rng: np.random.Generator, generator_seed: int) -> dict:
    """Section 4.1 table, drawn in the listed order."""
    def uniform(low: float, high: float) -> float:
        return float(rng.uniform(low, high))

    def integer(low: int, high: int) -> int:
        return int(rng.integers(low, high, endpoint=True))

    if regime == "constant":
        return {"rate": uniform(50, 400)}
    if regime == "step_jump":
        return {"base_rate": uniform(50, 200), "jump_rate": uniform(200, 800), "jump_time": integer(120, 1500)}
    if regime == "gradual_ramp":
        return {"start_rate": uniform(50, 200), "end_rate": uniform(300, 900)}
    if regime == "flash_crowd":
        return {"base_rate": uniform(50, 200), "peak_rate": uniform(400, 1000), "start_time": integer(120, 1200),
                "duration": integer(30, 300)}
    if regime == "burst_and_drop":
        return {"base_rate": uniform(50, 200), "peak_rate": uniform(400, 900), "ramp_start": integer(120, 1000),
                "ramp_duration": integer(20, 180), "hold_duration": integer(60, 360)}
    if regime == "db_bottleneck":
        return {"base_rate": uniform(50, 200), "surge_rate": uniform(300, 600), "start_time": integer(120, 900),
                "duration": integer(180, 800)}
    if regime == "seeded_bursty_poisson":
        params = {"base_rate": uniform(80, 250), "burst_rate": uniform(400, 900), "burst_prob": uniform(0.005, 0.03),
                  "min_burst_len": integer(10, 30)}
        params["max_burst_len"] = integer(params["min_burst_len"], 90)
        params["seed"] = generator_seed
        return params
    raise ValueError(f"unknown regime {regime!r}")


def derive_streams(workload_seed: int, attempt: int) -> tuple[np.random.SeedSequence, np.random.SeedSequence]:
    return tuple(np.random.SeedSequence([int(workload_seed), int(attempt)]).spawn(2))


def generator_seed_for(workload_seed: int, attempt: int) -> int:
    """Stream 1: a plain non-negative int for the frozen Poisson generator."""
    return int(derive_streams(workload_seed, attempt)[1].generate_state(1, dtype=np.uint32)[0])


def draw_trace(workload_seed: int, attempt: int, regime: str) -> tuple[WorkloadTrace, int]:
    """One attempt: returns the trace and the derived ``generator_seed``."""
    param_ss, gen_ss = derive_streams(workload_seed, attempt)
    generator_seed = int(gen_ss.generate_state(1, dtype=np.uint32)[0])
    params = draw_parameters(regime, np.random.default_rng(param_ss), generator_seed)
    trace = getattr(frozen, regime)(**params, horizon=HORIZON)
    return trace, generator_seed


# ----------------------------------------------------------------------- held-out suite
def multi_burst() -> WorkloadTrace:
    windows = ((300, 360), (600, 660), (900, 960))
    values = np.full(HORIZON, 100.0)
    for start, end in windows:
        values[start:end] = 700.0
    return WorkloadTrace("multi_burst", {"base_rate": 100.0, "burst_rate": 700.0,
                                         "windows": [list(w) for w in windows], "horizon": HORIZON}, values)


def escalating_bursts() -> WorkloadTrace:
    bursts = ((240, 330, 400.0), (660, 750, 700.0), (1080, 1170, 1000.0))
    values = np.full(HORIZON, 100.0)
    for start, end, rate in bursts:
        values[start:end] = rate
    return WorkloadTrace("escalating_bursts", {"base_rate": 100.0, "bursts": [list(b) for b in bursts],
                                               "horizon": HORIZON}, values)


def triangle_wave() -> WorkloadTrace:
    t = np.arange(HORIZON, dtype=np.float64)
    values = 100.0 + 500.0 * (1.0 - np.abs(np.mod(t, 300.0) - 150.0) / 150.0)
    return WorkloadTrace("triangle_wave", {"base_rate": 100.0, "amplitude": 500.0, "period": 300,
                                           "horizon": HORIZON}, values)


@lru_cache(maxsize=1)
def heldout_suite() -> tuple[tuple[str, WorkloadTrace], ...]:
    """Section 4.3: the 7 canonical traces of ``benchmark_suite(42)`` and GEN-01..18."""
    canonical = tuple((f"CANON-{trace.name}", trace) for trace in frozen.benchmark_suite(seed=42))
    generalization = [(f"GEN-{i + 1:02d}", frozen.seeded_bursty_poisson(seed=300_000_000 + i)) for i in range(10)]
    generalization += [
        ("GEN-11", frozen.flash_crowd(start_time=30)),
        ("GEN-12", frozen.flash_crowd(start_time=1500, duration=240)),
        ("GEN-13", frozen.flash_crowd(peak_rate=1300.0)),
        ("GEN-14", frozen.step_jump(jump_rate=1000.0)),
        ("GEN-15", frozen.gradual_ramp(start_rate=700.0, end_rate=100.0)),
        ("GEN-16", multi_burst()),
        ("GEN-17", escalating_bursts()),
        ("GEN-18", triangle_wave()),
    ]
    return canonical + tuple(generalization)


@dataclass(frozen=True)
class Reference:
    """Traces a draw must not leak into: exact hashes, and same-generator near-duplicates."""

    forbidden_sha256: frozenset
    near_by_name: Mapping[str, tuple[np.ndarray, ...]] = field(default_factory=dict)


def reference_from(exact: tuple[WorkloadTrace, ...], near: tuple[WorkloadTrace, ...]) -> Reference:
    grouped: dict[str, list[np.ndarray]] = {}
    for trace in near:
        grouped.setdefault(trace.name, []).append(trace.values)
    return Reference(frozenset(trace.sha256 for trace in exact), {k: tuple(v) for k, v in grouped.items()})


@dataclass(frozen=True)
class TraceRecord:
    """Provenance of one episode's trace (Section 4.1)."""

    workload_seed: int
    attempt: int
    generator_seed: int
    regime: str
    sha256: str
    rejections: tuple = ()

    def as_dict(self) -> dict:
        return {"workload_seed": self.workload_seed, "attempt": self.attempt, "generator_seed": self.generator_seed,
                "regime": self.regime, "sha256": self.sha256, "rejections": [dict(r) for r in self.rejections]}


def rejection_reason(trace: WorkloadTrace, reference: Reference) -> Optional[str]:
    if trace.sha256 in reference.forbidden_sha256:
        return "sha256 equals a validation or test trace"
    for values in reference.near_by_name.get(trace.name, ()):
        distance = float(np.mean(np.abs(trace.values - values)))
        if distance < NEAR_DUPLICATE_RPS:
            return f"mean absolute difference {distance:.3f} req/s from a held-out {trace.name} trace"
    return None


def guarded_draw(workload_seed: int, regime: str, reference: Reference) -> tuple[WorkloadTrace, TraceRecord]:
    """Draw attempts 0, 1, ... under the same ``workload_seed`` until one passes the guard."""
    rejections = []
    for attempt in range(MAX_ATTEMPTS):
        trace, generator_seed = draw_trace(workload_seed, attempt, regime)
        reason = rejection_reason(trace, reference)
        if reason is None:
            return trace, TraceRecord(int(workload_seed), attempt, generator_seed, regime, trace.sha256,
                                      tuple(rejections))
        rejections.append({"attempt": attempt, "generator_seed": generator_seed, "sha256": trace.sha256,
                           "reason": reason})
    raise RuntimeError(f"workload seed {workload_seed}: every one of {MAX_ATTEMPTS} attempts was rejected")


@lru_cache(maxsize=1)
def heldout_reference() -> Reference:
    heldout = tuple(trace for _, trace in heldout_suite())
    return reference_from(heldout, heldout)


@lru_cache(maxsize=1)
def validation_suite() -> tuple[tuple[WorkloadTrace, TraceRecord], ...]:
    """Section 4.2: ``workload_seed = 200_000_000 + i``, regime ``i mod 7``, guarded against test traces only."""
    return tuple(guarded_draw(seeds.validation_workload_seed(i), REGIMES[i % len(REGIMES)], heldout_reference())
                 for i in range(seeds.VALIDATION_EPISODES))


@lru_cache(maxsize=1)
def training_reference() -> Reference:
    heldout = tuple(trace for _, trace in heldout_suite())
    validation = tuple(trace for trace, _ in validation_suite())
    return reference_from(validation + heldout, heldout)


def training_episode(training_seed: int, episode: int,
                     reference: Optional[Reference] = None) -> tuple[WorkloadTrace, TraceRecord]:
    """The trace of training episode ``e``: regime ``e mod 7``, identity from Section 4.4.

    It depends only on the training seed and the episode index, so every model sees the
    same traces in the same order.
    """
    regime = REGIMES[episode % len(REGIMES)]
    return guarded_draw(seeds.training_workload_seed(training_seed, episode), regime,
                        training_reference() if reference is None else reference)
