"""The Stage 3 controller adapter (SPEC_04 S3-18): Stage 2's ``RLController`` with the arm applied.

``params`` are the SPEC_03 Section 5.1 keys plus ``arm`` and ``reward_scaling``, with
``adapter_schema`` 3.0.0 and ``spec_version`` "SPEC_04 1.0.0".
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from rl.controllers import PARAM_KEYS as STAGE2_PARAM_KEYS
from rl.controllers import RLController
from rl.controllers import check_params as check_stage2_params
from rl.models import Agent, FrameWindows
from rl.settings import ACTION_SELECTION, DEVICE, STEP0_RULE, HyperParams, PPOSettings, configure_torch
from rl.settings import require_default_config
from rl3.arms import is_masked, prepare_agent
from rl3.settings import ADAPTER_SCHEMA, SPEC_LABEL, arm, require_model
from sim.baselines import BaseController

PARAM_KEYS = STAGE2_PARAM_KEYS + ("arm", "reward_scaling")


def check_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Exactly the Stage 3 keys, plain JSON leaves, schema 3.0.0 and a known arm."""
    if not isinstance(params, Mapping) or set(params) != set(PARAM_KEYS):
        raise ValueError(f"Stage 3 adapter params must have exactly the keys {PARAM_KEYS}")
    check_stage2_params({key: params[key] for key in STAGE2_PARAM_KEYS})
    for key in ("arm", "reward_scaling"):
        if type(params[key]) not in (str, bool):
            raise ValueError(f"adapter param {key!r} must be a plain str or bool")
    if params["adapter_schema"] != ADAPTER_SCHEMA or params["spec_version"] != SPEC_LABEL:
        raise ValueError(f"Stage 3 params need adapter_schema {ADAPTER_SCHEMA} and spec_version {SPEC_LABEL}")
    if params["reward_scaling"] is not arm(params["arm"]).reward_scaling:
        raise ValueError("reward_scaling does not match the arm")
    return dict(params)


def adapter_params(agent: Agent, arm_id: str, hp: HyperParams, settings: PPOSettings, training_seed: int,
                   iteration: int, checkpoint_sha256: str, parameters_sha256: str,
                   train_git_commit: str) -> dict[str, Any]:
    spec = agent.spec
    return {
        "adapter_schema": ADAPTER_SCHEMA, "spec_version": SPEC_LABEL, "model_id": spec.model_id,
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
        "step0_rule": STEP0_RULE, "arm": arm(arm_id).arm_id, "reward_scaling": arm(arm_id).reward_scaling,
    }


def controller_prefix(model_id: str, arm_id: str) -> str:
    return f"rl3_{model_id}_{arm_id}_s"


class RL3Controller(RLController):
    """Deterministic evaluation of one Stage 3 checkpoint. ``propose`` and ``reset`` are Stage 2's."""

    def __init__(self, agent: Agent, params: Mapping[str, Any], config: Any = None,
                 name: Optional[str] = None) -> None:
        configure_torch()
        self.config = require_default_config(config)
        checked = check_params(params)
        if checked["model_id"] != agent.model_id:
            raise ValueError(f"params are for {checked['model_id']}, the agent is {agent.model_id}")
        require_model(agent.model_id)
        chosen = arm(checked["arm"])
        prepare_agent(agent, chosen.arm_id, initialize=False)  # re-applies the F1 mask; never the F3 bias
        if is_masked(agent) != chosen.symmetric:
            raise ValueError(f"arm {chosen.arm_id} and the agent's mask disagree")
        BaseController.__init__(self, checked)
        self.agent = agent.eval()
        prefix = controller_prefix(agent.model_id, chosen.arm_id)
        if name is not None and (not isinstance(name, str) or not name.startswith(prefix)):
            raise ValueError(f"a Stage 3 controller name must start with {prefix}, got {name!r}")
        self.controller_name = name or f"{prefix}{checked['training_seed']}"
        self.windows = None if agent.recurrent else FrameWindows(1, agent.window)
        self.hidden = agent.zero_state(1) if agent.recurrent else None
        self.expected_step = 0

    @classmethod
    def from_checkpoint(cls, weights_path: Path, name: Optional[str] = None) -> "RL3Controller":
        from rl3.checkpoint import load_checkpoint
        agent, sidecar = load_checkpoint(weights_path)
        return cls(agent, sidecar["params"], name=name)
