"""Shared fixtures for the Stage 2 acceptance tests. Traces and resets use the test range 700_000_000+."""
from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from rl import seeds, workloads
from rl.collector import collect_rollout, default_env_factory
from rl.models import build_agent
from rl.ppo import feedforward_terms, minibatch_groups, recurrent_batch, recurrent_terms
from rl.settings import GRID_BY_ID, PPOSettings, configure_torch

ROOT = Path(__file__).resolve().parents[2]
SETTINGS2 = PPOSettings(n_envs=2)
HP = GRID_BY_ID["H6"]
TEST_SEED = 12_000

configure_torch()


@lru_cache(maxsize=None)
def smoke_trace(index: int):
    """Test-range trace ``index``, regime ``index mod 7``, drawn like a training trace."""
    regime = workloads.REGIMES[index % len(workloads.REGIMES)]
    return workloads.guarded_draw(seeds.RANGES["workload_test"][0] + index, regime, workloads.training_reference())[0]


def smoke_traces(count: int, start: int = 0) -> list:
    return [smoke_trace(start + i) for i in range(count)]


def smoke_resets(count: int, start: int = 0) -> list[int]:
    return [seeds.RANGES["reset_test"][0] + start + i for i in range(count)]


def make_agent(model_id: str, training_seed: int = TEST_SEED):
    return build_agent(model_id, seeds.torch_generator(seeds.training_streams(training_seed)[0]))


def rollout(agent, start: int = 0, n_envs: int = 2, action_seed: int = 1, env_factory=default_env_factory,
            settings: PPOSettings = SETTINGS2, compute_bootstrap=None):
    settings = PPOSettings(n_envs=n_envs) if settings.n_envs != n_envs else settings
    return collect_rollout(agent, smoke_traces(n_envs, start), smoke_resets(n_envs, start), list(range(n_envs)),
                           torch.Generator().manual_seed(action_seed), settings, env_factory=env_factory,
                           compute_bootstrap=compute_bootstrap)


def epoch_losses_and_grads(agent, prepared, hp=HP, settings=SETTINGS2, rng_seed: int = 0):
    """Loss and gradients of one epoch's minibatches, without optimizer steps."""
    units = len(prepared.chunks) if prepared.recurrent else prepared.slots
    results = []
    for group in minibatch_groups(units, settings.minibatches, np.random.default_rng(rng_seed)):
        agent.zero_grad(set_to_none=True)
        if prepared.recurrent:
            terms = recurrent_terms(agent, recurrent_batch(prepared, group), hp, settings)
        else:
            terms = feedforward_terms(agent, prepared, group, hp, settings)
        terms.total.backward()
        grads = {name: (None if p.grad is None else p.grad.detach().clone()) for name, p in agent.named_parameters()}
        results.append((terms.total.detach().clone(), terms.policy.detach().clone(), terms.value.detach().clone(),
                        terms.entropy_loss.detach().clone(), grads))
    agent.zero_grad(set_to_none=True)
    return results


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(torch.equal(a.contiguous().view(torch.uint8) if a.dim() else a.reshape(1).view(torch.uint8),
                            b.contiguous().view(torch.uint8) if b.dim() else b.reshape(1).view(torch.uint8)))


def assert_same_losses_and_grads(first, second) -> None:
    assert len(first) == len(second)
    for (t1, p1, v1, h1, g1), (t2, p2, v2, h2, g2) in zip(first, second):
        for x, y in ((t1, t2), (p1, p2), (v1, v2), (h1, h2)):
            assert bool(torch.isfinite(x)) and bitwise_equal(x, y)
        assert g1.keys() == g2.keys()
        for name in g1:
            if g1[name] is None or g2[name] is None:
                assert g1[name] is None and g2[name] is None, name
            else:
                assert bool(torch.isfinite(g1[name]).all()) and bitwise_equal(g1[name], g2[name]), name


def module_tree(relative: str) -> ast.Module:
    return ast.parse((ROOT / relative).read_text(encoding="utf-8"))
