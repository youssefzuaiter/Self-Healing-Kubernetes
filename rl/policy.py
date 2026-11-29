"""The factored categorical policy over ``MultiDiscrete([4, 4, 4, 4])`` (SPEC_03 Section 2.5).

Index ``j`` of head ``i`` means the raw delta ``j + action_min``. These functions see only
the policy's own sampled indices: no function here takes an approved action.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from rl.settings import NUM_CHOICES, NUM_SERVICES


def check_logits(logits: torch.Tensor) -> None:
    if logits.shape[-2:] != (NUM_SERVICES, NUM_CHOICES):
        raise ValueError(f"logits must end in ({NUM_SERVICES}, {NUM_CHOICES}), got {tuple(logits.shape)}")


def joint_log_prob(logits: torch.Tensor, action_index: torch.Tensor) -> torch.Tensor:
    """``log pi(a_raw | h) = sum_i log softmax(z_i)[j_i]`` for sampled indices ``j``."""
    check_logits(logits)
    if action_index.dtype != torch.int64 or action_index.shape != logits.shape[:-1]:
        raise ValueError("action_index must be int64 with the logits' shape minus the last dimension")
    per_head = F.log_softmax(logits, dim=-1).gather(-1, action_index.unsqueeze(-1)).squeeze(-1)
    return per_head.sum(dim=-1)


def joint_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Sum of the four head entropies, at most ``4 ln 4``."""
    check_logits(logits)
    log_probs = F.log_softmax(logits, dim=-1)
    return -(log_probs.exp() * log_probs).sum(dim=-1).sum(dim=-1)


def sample(logits: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Training: draw every head from its categorical with the run's action generator."""
    check_logits(logits)
    probs = torch.softmax(logits.detach(), dim=-1).reshape(-1, NUM_CHOICES)
    draws = torch.multinomial(probs, 1, replacement=True, generator=generator)
    return draws.reshape(logits.shape[:-1])


def greedy(logits: torch.Tensor) -> torch.Tensor:
    """Evaluation: per-head argmax; ``torch.argmax`` returns the lowest index on ties."""
    check_logits(logits)
    return torch.argmax(logits, dim=-1)
