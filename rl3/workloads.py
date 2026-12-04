"""Stage 3 training traces, the sealed suite and the leakage references (SPEC_04 Sections 4.2, 4.3).

The parameter draws, generators and guard are Stage 2's (``rl.workloads``); only the seed
ranges and the reference sets change.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from rl import seeds as seeds2
from rl import workloads as workloads2
from rl.workloads import REGIMES, Reference, TraceRecord, guarded_draw, reference_from
from rl3 import seeds
from sim.workloads import WorkloadTrace


class Stage3Scheme:
    """Section 4.1 ranges; used by every Stage 3 run."""

    name = "STAGE3"

    @staticmethod
    def streams(training_seed: int):
        return seeds.training_streams(training_seed)

    @staticmethod
    def workload_seed(training_seed: int, episode: int) -> int:
        return seeds.training_workload_seed(training_seed, episode)

    @staticmethod
    def reset_seed(training_seed: int, episode: int) -> int:
        return seeds.training_reset_seed(training_seed, episode)

    def training_episode(self, training_seed: int, episode: int) -> tuple[WorkloadTrace, TraceRecord]:
        regime = REGIMES[episode % len(REGIMES)]
        return draw_training_trace(self.workload_seed(training_seed, episode), regime)


class Stage2Scheme:
    """SPEC_03 Section 4.4 exactly, for test seeds 12_000-12_999 only (AT3-EQ-1)."""

    name = "STAGE2"

    @staticmethod
    def _require_test_seed(training_seed: int) -> int:
        if seeds2.run_kind(training_seed) != "test":
            raise ValueError(f"scheme STAGE2 accepts only training seeds 12_000-12_999, got {training_seed}")
        return int(training_seed)

    def streams(self, training_seed: int):
        return seeds2.training_streams(self._require_test_seed(training_seed))

    def workload_seed(self, training_seed: int, episode: int) -> int:
        return seeds2.training_workload_seed(self._require_test_seed(training_seed), episode)

    def reset_seed(self, training_seed: int, episode: int) -> int:
        return seeds2.training_reset_seed(self._require_test_seed(training_seed), episode)

    def training_episode(self, training_seed: int, episode: int) -> tuple[WorkloadTrace, TraceRecord]:
        return workloads2.training_episode(self._require_test_seed(training_seed), episode)


STAGE3 = Stage3Scheme()
STAGE2 = Stage2Scheme()
SCHEMES = {"STAGE3": STAGE3, "STAGE2": STAGE2}


def training_episode(scheme, training_seed: int, episode: int) -> tuple[WorkloadTrace, TraceRecord]:
    """Episode ``e``'s trace: it depends only on the scheme, the training seed and ``e``, so every
    model and arm sees the same traces in the same order (AT3-SEED-2)."""
    return scheme.training_episode(training_seed, episode)


def validation_traces() -> tuple[WorkloadTrace, ...]:
    return tuple(trace for trace, _ in workloads2.validation_suite())


def heldout_traces() -> tuple[WorkloadTrace, ...]:
    return tuple(trace for _, trace in workloads2.heldout_suite())


@lru_cache(maxsize=1)
def sealed_reference() -> Reference:
    """Sealed draws avoid validation and Stage 2 held-out traces, exactly and as near-duplicates."""
    others = validation_traces() + heldout_traces()
    return reference_from(others, others)


@lru_cache(maxsize=1)
def sealed_suite() -> tuple[tuple[str, WorkloadTrace, TraceRecord], ...]:
    """Section 4.3: ``SEAL-ii``, workload seed ``800_000_000 + i``, regime ``i mod 7``.

    Building the traces is allowed before the test-open commit (the leakage guard needs them,
    S3-09); running anything on them is not.
    """
    suite = []
    for i in range(seeds.SEALED_COUNT):
        trace, record = guarded_draw(seeds.sealed_workload_seed(i), REGIMES[i % len(REGIMES)], sealed_reference())
        suite.append((f"SEAL-{i:02d}", trace, record))
    return tuple(suite)


def sealed_traces() -> tuple[WorkloadTrace, ...]:
    return tuple(trace for _, trace, _ in sealed_suite())


@lru_cache(maxsize=1)
def training_reference() -> Reference:
    """Exact: validation, Stage 2 held-out and sealed traces. Near: Stage 2 held-out and sealed."""
    near = heldout_traces() + sealed_traces()
    return reference_from(validation_traces() + near, near)


@lru_cache(maxsize=1)
def closed_sha256() -> frozenset:
    """Traces no Stage 3 code may run anything on before the test-open commit (AT3-SEAL-3)."""
    return frozenset(trace.sha256 for trace in sealed_traces() + heldout_traces())


def require_open_trace(trace: WorkloadTrace) -> WorkloadTrace:
    if trace.sha256 in closed_sha256():
        raise ValueError(f"trace {trace.name} ({trace.sha256[:12]}) is a sealed or Stage 2 held-out trace")
    return trace


def draw_training_trace(workload_seed: int, regime: str,
                        reference: Optional[Reference] = None) -> tuple[WorkloadTrace, TraceRecord]:
    """A guarded training-distribution draw; sealed workload seeds are refused."""
    seeds.require_not_sealed(workload_seed)
    return guarded_draw(workload_seed, regime, training_reference() if reference is None else reference)
