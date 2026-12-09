"""The training arms of SPEC_04 Section 3, applied to unchanged Stage 2 agents.

F1 adds the fixed mask ``(0, 0, 0, -1e9)`` to the actor head's output through a forward hook,
so every path that produces logits (rollout, PPO loss, validation, evaluation) sees it and
the state dict stays exactly Stage 2's. F3 sets one bias after initialization and draws no
random numbers. F2 changes only the training reward (``rl3.reward``).
"""
from __future__ import annotations

from typing import Optional

import torch

from rl.models import Agent, build_agent
from rl.settings import HOLD_INDEX
from rl3.settings import F1_CHOICES, F1_MASK, arm, hold_bias, require_model

MASK_ATTRIBUTE = "stage3_f1_mask_handle"


def _mask_hook(module, inputs, output):
    return output + torch.tensor(F1_MASK, dtype=output.dtype)


def is_masked(agent: Agent) -> bool:
    return getattr(agent, MASK_ATTRIBUTE, None) is not None


def apply_mask(agent: Agent) -> Agent:
    """Idempotent: the mask is registered once on ``agent.actor.head``."""
    if not is_masked(agent):
        setattr(agent, MASK_ATTRIBUTE, agent.actor.head.register_forward_hook(_mask_hook))
    return agent


def set_hold_bias(agent: Agent) -> Agent:
    with torch.no_grad():
        agent.actor.head.output.bias[HOLD_INDEX] = hold_bias(F1_CHOICES)
    return agent


def prepare_agent(agent: Agent, arm_id: str, initialize: bool) -> Agent:
    """Apply an arm to a Stage 2 agent: F3's bias only at initialization, F1's mask always."""
    chosen = arm(arm_id)
    require_model(agent.model_id)
    if chosen.hold_bias and not chosen.symmetric:
        raise ValueError("F3 occurs only together with F1 (SPEC_04 Section 3.3)")
    if initialize and chosen.hold_bias:
        set_hold_bias(agent)
    if chosen.symmetric:
        apply_mask(agent)
    return agent


def build_agent3(model_id: str, arm_id: str, generator: Optional[torch.Generator], config: object = None) -> Agent:
    """A Stage 2 agent initialized with ``generator``, then the arm applied."""
    arm(arm_id)
    require_model(model_id)
    return prepare_agent(build_agent(model_id, generator, config), arm_id, initialize=generator is not None)
