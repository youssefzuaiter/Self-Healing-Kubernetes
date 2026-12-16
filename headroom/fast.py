"""Python access to fast.c, which is compiled on first use into the artifacts folder."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

SOURCE = Path(__file__).with_name("fast.c")
BUILD = Path.home() / "rl_autoscaler_artifacts" / "headroom" / "build"
SUBSTEPS, NODES, SCALABLE, INITIAL_PODS = 5, 5, 4, 2
HPA_DEFAULT = (0.70, 0.10)
THRESHOLD_DEFAULT = (0.85, 0.70, 0.35, 0.25, 0.10)

_F64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_I32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    path = BUILD / f"fast-{digest}.so"
    if not path.exists():
        BUILD.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part")
        # No fused multiply-add: it would drift from NumPy's arithmetic.
        subprocess.run(["cc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-shared",
                        "-fPIC", "-o", str(part), str(SOURCE), "-lm"], check=True)
        part.replace(path)
    lib = ctypes.CDLL(str(path))
    out = [_I32, _I32, _F64]
    lib.run_rule.argtypes = [_F64, ctypes.c_int, ctypes.c_int, _F64, *out]
    lib.run_rows.argtypes = [_F64, ctypes.c_int, ctypes.c_int, _I32, *out]
    lib.planner.argtypes = [_F64, ctypes.c_int, ctypes.c_int, ctypes.c_int, _F64, *out]
    lib.search.argtypes = [_F64, ctypes.c_int, _I32, ctypes.c_int, ctypes.c_int64, ctypes.c_double, ctypes.c_double,
                           ctypes.c_uint64, _I32, ctypes.POINTER(ctypes.c_int64)]
    for name in ("run_rule", "run_rows", "planner", "search"):
        getattr(lib, name).restype = ctypes.c_double
    return lib


@dataclass(frozen=True)
class Run:
    cost: float
    approved: np.ndarray  # (steps, 4) approved deltas
    ready: np.ndarray     # (steps, 5) ready pods after each control step
    queue: np.ndarray     # (steps, 5) queued work after each control step

    @property
    def targets(self) -> np.ndarray:
        """Desired pods after each decision: a schedule that ``follow`` reproduces."""
        return (INITIAL_PODS + np.cumsum(self.approved, axis=0)).astype(np.int32)


def _trace(values) -> tuple[np.ndarray, int]:
    trace = np.ascontiguousarray(values, dtype=np.float64)
    steps, rest = divmod(trace.size, SUBSTEPS)
    if trace.ndim != 1 or rest or not 2 <= steps <= 360:
        raise ValueError(f"need 10 to 1800 whole control steps of traffic, got shape {trace.shape}")
    return trace, steps


def _run(call, values, *args) -> Run:
    trace, steps = _trace(values)
    approved, ready = np.empty((steps, SCALABLE), np.int32), np.empty((steps, NODES), np.int32)
    queue = np.empty((steps, NODES))
    return Run(call(trace, steps, *args, approved, ready, queue), approved, ready, queue)


def _hpa_params(target, tolerance: float) -> np.ndarray:
    return np.array([*np.broadcast_to(np.asarray(target, np.float64), (SCALABLE,)), tolerance], np.float64)


def _rows(values, rows) -> np.ndarray:
    array = np.ascontiguousarray(rows, dtype=np.int32)
    if array.shape != (_trace(values)[1], SCALABLE):
        raise ValueError(f"need one row of {SCALABLE} per control step, got {array.shape}")
    return array


def hold(values) -> Run:
    return _run(library().run_rule, values, 0, np.zeros(5))


def hpa(values, target=HPA_DEFAULT[0], tolerance: float = HPA_DEFAULT[1]) -> Run:
    return _run(library().run_rule, values, 1, _hpa_params(target, tolerance))


def threshold(values, params: Sequence[float] = THRESHOLD_DEFAULT) -> Run:
    return _run(library().run_rule, values, 2, np.array(params, np.float64))


def const_quota(values) -> Run:
    return _run(library().run_rule, values, 3, np.zeros(5))


def replay(values, proposals) -> Run:
    """Send raw proposals through the shield."""
    return _run(library().run_rows, values, 0, _rows(values, proposals))


def follow(values, targets) -> Run:
    """Move towards a schedule of desired pods as fast as the shield allows."""
    return _run(library().run_rows, values, 1, _rows(values, targets))


def planner(values, know_future: bool, lookahead: int = 24, target=HPA_DEFAULT[0],
            tolerance: float = HPA_DEFAULT[1]) -> Run:
    return _run(library().planner, values, lookahead, int(know_future), _hpa_params(target, tolerance))


def search(values, start, iterations: int, seed: int, t0: float = 1e-3, t1: float = 1e-6,
           free_nodes: Sequence[int] = (0, 1, 2, 3)) -> Run:
    trace, steps = _trace(values)
    best, accepted = np.empty((steps, SCALABLE), np.int32), ctypes.c_int64()
    library().search(trace, steps, _rows(values, start), sum(1 << n for n in free_nodes), iterations, t0, t1, seed,
                     best, ctypes.byref(accepted))
    return follow(values, best)
