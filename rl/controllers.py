"""``BaseController`` adapter for every Stage 2 model (SPEC_03 Section 5.1).

The adapter reads only ``observation["node_features"]``. It never imports or receives the
environment or the shield: the frozen ``run_episode`` approves each proposal exactly once.
Inference is CPU, float32, ``torch.inference_mode()``, one thread, per-head ``argmax``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch

from rl.checkpoint import load_checkpoint
from rl.models import Agent, FrameWindows, as_frame
from rl.policy import greedy
from rl.settings import configure_torch, require_default_config
from sim.baselines import BaseController
from sim.config import SimulatorConfig

PARAM_KEYS = (
    "adapter_schema", "spec_version", "model_id", "training_seed", "checkpoint_sha256", "parameters_sha256",
    "parameter_count", "checkpoint_iteration", "env_steps_trained", "config_id", "learning_rate", "entropy_coef",
    "clip_epsilon", "gamma", "gae_lambda", "epochs", "minibatches", "n_envs", "rollout_steps", "chunk_length",
    "window", "hidden_dim", "gat_layers", "gat_heads", "gru_hidden", "value_scale", "max_grad_norm",
    "train_git_commit", "torch_version", "device", "action_selection", "step0_rule",
)
JSON_LEAVES = (type(None), bool, int, float, str)


def check_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Flat, exactly the Section 5.1 keys, leaves exactly ``None, bool, int, float, str``."""
    if not isinstance(params, Mapping) or tuple(sorted(params)) != tuple(sorted(PARAM_KEYS)):
        missing = sorted(set(PARAM_KEYS) - set(params)) if isinstance(params, Mapping) else PARAM_KEYS
        extra = sorted(set(params) - set(PARAM_KEYS)) if isinstance(params, Mapping) else ()
        raise ValueError(f"adapter params must have exactly the Section 5.1 keys; missing {missing}, extra {extra}")
    for key, value in params.items():
        if type(key) is not str or type(value) not in JSON_LEAVES:
            raise ValueError(f"adapter param {key!r} must be a plain JSON leaf, got {type(value).__name__}")
        if type(value) is float and not np.isfinite(value):
            raise ValueError(f"adapter param {key!r} must be finite")
    return dict(params)


class RLController(BaseController):
    """Deterministic evaluation policy for one trained model and training seed."""

    def __init__(self, agent: Agent, params: Mapping[str, Any], config: Any = None,
                 name: Optional[str] = None) -> None:
        configure_torch()
        self.config = require_default_config(config)
        checked = check_params(params)
        if checked["model_id"] != agent.model_id:
            raise ValueError(f"params are for {checked['model_id']}, the agent is {agent.model_id}")
        super().__init__(checked)
        self.agent = agent.eval()
        if name is not None and (not isinstance(name, str) or not name.startswith(f"rl_{agent.model_id}_s")):
            raise ValueError(f"a controller name must start with rl_{agent.model_id}_s, got {name!r}")
        # Held-out evaluation names every checkpoint uniquely (run variant, selected or last finite).
        self.controller_name = name or f"rl_{agent.model_id}_s{checked['training_seed']}"
        self.windows = None if agent.recurrent else FrameWindows(1, agent.window)
        self.hidden = agent.zero_state(1) if agent.recurrent else None
        self.expected_step = 0

    @classmethod
    def from_checkpoint(cls, weights_path: Path, name: Optional[str] = None) -> "RLController":
        agent, sidecar = load_checkpoint(weights_path)
        return cls(agent, sidecar["params"], name=name)

    @property
    def name(self) -> str:
        return self.controller_name

    def reset(self) -> None:
        """Clear the window, the hidden state and the expected step counter."""
        if self.windows is not None:
            self.windows.reset()
        if self.hidden is not None:
            self.hidden = self.agent.zero_state(1)
        self.expected_step = 0

    def propose(self, observation: Mapping[str, Any], config: SimulatorConfig,
                step_index: int) -> tuple[int, int, int, int]:
        require_default_config(config)
        if type(step_index) is not int or step_index != self.expected_step:
            raise ValueError(f"expected step_index {self.expected_step}, got {step_index!r}")
        frame = as_frame(observation["node_features"])[None]
        with torch.inference_mode():
            if self.hidden is not None:
                logits, self.hidden = self.agent.actor.step(torch.from_numpy(frame), self.hidden)
            else:
                window = torch.from_numpy(self.windows.push(frame))
                logits = self.agent.actor(window) if step_index > 0 else None
        self.expected_step += 1
        if step_index == 0:
            return (0, 0, 0, 0)  # Section 2.6: cold telemetry, the policy is not used
        indices = greedy(logits)[0].tolist()
        return tuple(int(index) + self.config.action_min for index in indices)
