"""The call graph and its edge masks (SPEC_03 Section 1.5).

Arrays are indexed ``[target, source]``: ``mask[i, j]`` is True when an edge ``j -> i``
exists, and ``attr[i, j]`` is its attribute ``e_ji = [w, is_forward, is_reverse, is_self]``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rl.settings import NUM_NODES, require_default_config

EDGE_SETS = ("call", "self_loop", "complete")
EDGE_DIM = 4


@dataclass(frozen=True)
class Graph:
    edge_set: str
    mask: np.ndarray  # [5, 5] bool, read-only
    attr: np.ndarray  # [5, 5, 4] float32, read-only
    edges: tuple[tuple[int, int], ...]  # (source, target), forward, then reverse, then self, then added

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def in_degrees(self) -> tuple[int, ...]:
        return tuple(int(count) for count in self.mask.sum(axis=1))


def build_graph(config: Any = None, edge_set: str = "call") -> Graph:
    """Build one of the three edge sets from ``config.call_multiplicity``."""
    cfg = require_default_config(config)
    if edge_set not in EDGE_SETS:
        raise ValueError(f"edge_set must be one of {EDGE_SETS}, got {edge_set!r}")
    multiplicity = np.array(cfg.call_multiplicity, dtype=np.float64)
    largest = float(multiplicity.max())
    mask = np.zeros((NUM_NODES, NUM_NODES), dtype=bool)
    attr = np.zeros((NUM_NODES, NUM_NODES, EDGE_DIM), dtype=np.float32)
    forward, reverse = [], []
    for u in range(NUM_NODES):
        for v in range(NUM_NODES):
            if multiplicity[u, v] > 0:
                if u == v:
                    raise ValueError("a self-call in call_multiplicity is not supported")
                forward.append((u, v, multiplicity[u, v] / largest))
                reverse.append((v, u, multiplicity[u, v] / largest))
    edges: list[tuple[int, int]] = []

    def add(source: int, target: int, values: tuple[float, float, float, float]) -> None:
        if mask[target, source]:
            raise ValueError(f"edge {source}->{target} would be added twice")
        mask[target, source] = True
        attr[target, source] = values
        edges.append((source, target))

    if edge_set == "call" or edge_set == "complete":
        for source, target, weight in forward:
            add(source, target, (weight, 1.0, 0.0, 0.0))
        for source, target, weight in reverse:
            add(source, target, (weight, 0.0, 1.0, 0.0))
    for node in range(NUM_NODES):
        add(node, node, (0.0, 0.0, 0.0, 1.0))
    if edge_set == "complete":
        for source in range(NUM_NODES):
            for target in range(NUM_NODES):
                if not mask[target, source]:
                    add(source, target, (0.0, 0.0, 0.0, 0.0))
    mask.setflags(write=False)
    attr.setflags(write=False)
    return Graph(edge_set, mask, attr, tuple(edges))
