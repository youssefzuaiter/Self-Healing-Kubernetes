"""Frozen Stage 2 settings: models, budgets, PPO constants and the tuning grid.

Values come from SPEC_03 Sections 1.7-1.9, 3.2, 5.1 and 6.3. Nothing here is tuned.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from sim.config import SimulatorConfig

SPEC_VERSION = "1.0.5"
ADAPTER_SCHEMA = "1.0.0"
DEVICE = "cpu"
ACTION_SELECTION = "argmax_lowest_index"
STEP0_RULE = "hold"
NUM_NODES = 5
NUM_FEATURES = 9
NUM_SERVICES = 4
NUM_CHOICES = 4
HOLD_INDEX = 1  # index j with delta j + action_min = 0


@dataclass(frozen=True)
class PPOSettings:
    """Section 3.2 fixed settings, identical for every model."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    value_scale: float = 100.0
    epochs: int = 5
    minibatches: int = 4
    max_grad_norm: float = 0.5
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-5
    weight_decay: float = 0.0
    n_envs: int = 8
    rollout_steps: int = 360
    chunk_length: int = 36
    advantage_eps: float = 1e-8
    # "terminal" is the primary rule (Section 3.3); "trunc_boot" is the TRUNC-BOOT sensitivity analysis.
    horizon_mode: str = "terminal"

    def __post_init__(self) -> None:
        if self.horizon_mode not in ("terminal", "trunc_boot"):
            raise ValueError(f"unknown horizon_mode {self.horizon_mode!r}")
        if self.weight_decay != 0.0:
            raise ValueError("Section 3.2: Adam uses no weight decay")

    @property
    def updates_per_iteration(self) -> int:
        return self.epochs * self.minibatches

    @property
    def steps_per_iteration(self) -> int:
        return self.n_envs * self.rollout_steps


@dataclass(frozen=True)
class HyperParams:
    """One tuning configuration (Section 1.9)."""

    config_id: str
    learning_rate: float
    entropy_coef: float
    clip_epsilon: float


GRID = (
    HyperParams("H1", 1e-4, 0.001, 0.1),
    HyperParams("H2", 1e-4, 0.001, 0.2),
    HyperParams("H3", 1e-4, 0.01, 0.1),
    HyperParams("H4", 1e-4, 0.01, 0.2),
    HyperParams("H5", 3e-4, 0.001, 0.1),
    HyperParams("H6", 3e-4, 0.001, 0.2),
    HyperParams("H7", 3e-4, 0.01, 0.1),
    HyperParams("H8", 3e-4, 0.01, 0.2),
)
GRID_BY_ID = {hp.config_id: hp for hp in GRID}


@dataclass(frozen=True)
class Budget:
    """A training budget. Validation and checkpoints share one schedule (Sections 1.9, 6.4)."""

    name: str
    iterations: int
    evaluate_every: int = 20
    validation_episodes: int = 21

    def evaluations(self) -> int:
        """Iteration 0 plus one after every ``evaluate_every`` iterations."""
        return 1 + self.iterations // self.evaluate_every

    def env_steps(self, settings: PPOSettings) -> int:
        return self.iterations * settings.steps_per_iteration

    def adam_updates(self, settings: PPOSettings) -> int:
        return self.iterations * settings.updates_per_iteration


TUNING = Budget("tuning", 120)
FINAL = Budget("final", 360)

# Run variants (Sections 3.2 and 3.3, RL-34). Primary runs use PPOSettings() unchanged; each
# secondary analysis changes exactly one setting, and its runs carry a name suffix so they
# never enter a primary table.
VARIANTS = {
    "primary": {"suffix": "", "settings": {}},
    "trunc_boot": {"suffix": "_tb", "settings": {"horizon_mode": "trunc_boot"}},  # TRUNC-BOOT
    "gamma_1": {"suffix": "_g1", "settings": {"gamma": 1.0}},  # GAMMA-1
}


def variant_settings(variant: str, **overrides: Any) -> PPOSettings:
    """The PPO settings of a run variant; ``overrides`` (for tests) may not touch the variant's own keys."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown run variant {variant!r}")
    own = VARIANTS[variant]["settings"]
    clash = sorted(set(own) & set(overrides))
    if clash:
        raise ValueError(f"overrides may not change the {variant} setting(s) {clash}")
    return PPOSettings(**own, **overrides)


def check_variant(variant: str, settings: PPOSettings) -> None:
    """Refuse settings whose horizon handling or discount differ from the variant's."""
    expected = variant_settings(variant)
    if (settings.horizon_mode, settings.gamma) != (expected.horizon_mode, expected.gamma):
        raise ValueError(f"settings (horizon_mode={settings.horizon_mode!r}, gamma={settings.gamma}) do not match "
                         f"the {variant} variant (horizon_mode={expected.horizon_mode!r}, gamma={expected.gamma})")


@dataclass(frozen=True)
class ModelSpec:
    """One model of Section 1.7, with its exact parameter counts from Section 1.8."""

    model_id: str
    kind: str  # "mlp", "gat" or "gat_gru"
    window: Optional[int]  # None for the recurrent model
    hidden_dim: int
    edges: Optional[str]  # "call", "self_loop", "complete" or None
    primary: bool
    actor_params: int
    critic_params: int
    learnable_params: int
    gat_layers: Optional[int]
    gat_heads: Optional[int]
    gru_hidden: Optional[int]

    @property
    def total_params(self) -> int:
        return self.actor_params + self.critic_params

    @property
    def recurrent(self) -> bool:
        return self.kind == "gat_gru"


MODELS = {
    spec.model_id: spec for spec in (
        ModelSpec("m1_mlp_w1", "mlp", 1, 102, None, True, 27_352, 25_807, 53_159, None, None, None),
        ModelSpec("m2_mlp_w8", "mlp", 8, 55, None, True, 26_911, 26_071, 52_982, None, None, None),
        ModelSpec("m3_gatv2_w8", "gat", 8, 64, "call", True, 26_564, 26_369, 52_933, 2, 4, None),
        ModelSpec("m3_gatv2_w8_selfloop", "gat", 8, 64, "self_loop", True, 26_564, 26_369, 35_269, 2, 4, None),
        ModelSpec("m4_gatv2_gru", "gat_gru", None, 48, "call", True, 27_172, 27_025, 54_197, 2, 4, 48),
        ModelSpec("m3_gatv2_w8_complete", "gat", 8, 64, "complete", False, 26_564, 26_369, 52_933, 2, 4, None),
    )
}
PRIMARY_MODELS = tuple(model_id for model_id, spec in MODELS.items() if spec.primary)
ALL_MODELS = tuple(MODELS)


def model_spec(model_id: str) -> ModelSpec:
    if model_id not in MODELS:
        raise ValueError(f"unknown model id {model_id!r}")
    return MODELS[model_id]


def require_default_config(config: Any = None) -> SimulatorConfig:
    """Section 0: Stage 2 refuses every config except the default ``SimulatorConfig()``."""
    if config is None:
        return SimulatorConfig()
    if type(config) is not SimulatorConfig or config != SimulatorConfig():
        raise ValueError("Stage 2 accepts only the default SimulatorConfig() (SPEC_03 Section 0)")
    return config


def configure_torch() -> None:
    """Section 6.3: CPU only, one thread, deterministic algorithms. MPS is never used."""
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # can only be set before the first parallel work; intra-op threads are what matter here
    torch.use_deterministic_algorithms(True)
    if str(torch.get_default_device()) != DEVICE:
        raise RuntimeError(f"the default torch device must be {DEVICE}, got {torch.get_default_device()}")
    if torch.get_num_threads() != 1 or not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError(f"torch is not single-threaded and deterministic: {torch_runtime()}")


def torch_runtime() -> dict:
    """The torch settings in effect in this process."""
    import torch

    return {"threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "default_device": str(torch.get_default_device())}


EXPECTED_TORCH_RUNTIME = {"threads": 1, "interop_threads": 1, "deterministic": True, "default_device": DEVICE}
