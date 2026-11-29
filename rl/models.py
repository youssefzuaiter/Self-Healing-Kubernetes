"""Actors and critics of the Stage 2 models (SPEC_03 Sections 1.3-1.8), in pure PyTorch.

Every model reads only ``observation["node_features"]`` frames, cast to float32. Actor and
critic are separate networks with no shared parameters, and the critic gets exactly the
actor's inputs. Inputs are checked for shape and dtype, so nothing else can be fed in.

Input conventions:
- feedforward models take windows ``[B, W, 5, 9]``, oldest frame first, zero padded;
- Model 4 takes frames ``[L, B, 5, 9]`` and a recurrent state ``[B, 5, 48]``.

Modules are built without running PyTorch's default initializers, then initialized from
an explicit ``torch.Generator``, so the global random generator is never used.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rl.graph import EDGE_DIM, Graph, build_graph
from rl.settings import NUM_CHOICES, NUM_FEATURES, NUM_NODES, NUM_SERVICES, ModelSpec, model_spec, require_default_config

HIDDEN_GAIN = math.sqrt(2.0)
ACTOR_OUTPUT_GAIN = 0.01
CRITIC_OUTPUT_GAIN = 1.0
GAT_HEADS = 4
GAT_LAYERS = 2
LEAKY_SLOPE = 0.2


# ----------------------------------------------------------------- observation frames
def as_frame(node_features: object) -> np.ndarray:
    """One observation's node features as a float32 ``[5, 9]`` array (Section 1.3)."""
    array = np.asarray(node_features)
    if array.shape != (NUM_NODES, NUM_FEATURES) or array.dtype.kind != "f":
        raise ValueError(f"node_features must be a float array of shape (5, 9), got {array.dtype} {array.shape}")
    return array.astype(np.float32)


class FrameWindows:
    """Per-environment windows of the last ``W`` frames, oldest first, zero padded (Section 1.4)."""

    def __init__(self, n_envs: int, window: int) -> None:
        if n_envs < 1 or window < 1:
            raise ValueError("n_envs and window must be >= 1")
        self.window = window
        self.frames = np.zeros((n_envs, window, NUM_NODES, NUM_FEATURES), dtype=np.float32)

    def reset(self) -> None:
        self.frames.fill(0.0)

    def push(self, frames: np.ndarray) -> np.ndarray:
        """Append ``[E, 5, 9]`` float32 frames and return a copy of the windows ``[E, W, 5, 9]``."""
        if frames.shape != self.frames.shape[:1] + self.frames.shape[2:] or frames.dtype != np.float32:
            raise ValueError(f"expected float32 frames of shape {(self.frames.shape[0], 5, 9)}, got {frames.shape}")
        self.frames[:, :-1] = self.frames[:, 1:].copy()
        self.frames[:, -1] = frames
        return self.frames.copy()


def build_windows(obs: np.ndarray, window: int) -> np.ndarray:
    """Windows ``[T, E, W, 5, 9]`` for every slot of a rollout ``obs [T, E, 5, 9]``.

    Built from the same float32 frames and zero padding as ``FrameWindows``, so the
    training-time windows are byte-identical to the collection-time ones.
    """
    if obs.ndim != 4 or obs.shape[2:] != (NUM_NODES, NUM_FEATURES) or obs.dtype != np.float32:
        raise ValueError(f"obs must be float32 [T, E, 5, 9], got {obs.dtype} {obs.shape}")
    steps, envs = obs.shape[:2]
    padded = np.concatenate([np.zeros((window - 1, envs, NUM_NODES, NUM_FEATURES), np.float32), obs], axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)  # [T, E, 5, 9, W]
    return np.array(np.moveaxis(windows, -1, 2), dtype=np.float32, order="C", copy=True)


def check_windows(windows: torch.Tensor, window: int) -> None:
    if not isinstance(windows, torch.Tensor) or windows.dtype != torch.float32:
        raise ValueError("model inputs must be float32 tensors")
    if windows.dim() != 4 or tuple(windows.shape[1:]) != (window, NUM_NODES, NUM_FEATURES):
        raise ValueError(f"expected windows [B, {window}, 5, 9], got {tuple(windows.shape)}")


def check_frames(frames: torch.Tensor, dims: int) -> None:
    if not isinstance(frames, torch.Tensor) or frames.dtype != torch.float32:
        raise ValueError("model inputs must be float32 tensors")
    if frames.dim() != dims or tuple(frames.shape[-2:]) != (NUM_NODES, NUM_FEATURES):
        raise ValueError(f"expected frames with {dims} dims ending in (5, 9), got {tuple(frames.shape)}")


# ------------------------------------------------------------------------- building blocks
def linear(inputs: int, outputs: int, bias: bool = True) -> nn.Linear:
    """A Linear layer whose default (global-RNG) initializer never runs."""
    return nn.utils.skip_init(nn.Linear, inputs, outputs, bias=bias)


def init_linear(layer: nn.Linear, gain: float, generator: torch.Generator) -> None:
    nn.init.orthogonal_(layer.weight, gain, generator=generator)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class MLPTrunk(nn.Module):
    """``in -> h -> h -> h`` with ELU: ``(in+1)h + 2(h^2+h)`` parameters."""

    def __init__(self, inputs: int, hidden: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([linear(inputs, hidden), linear(hidden, hidden), linear(hidden, hidden)])

    def initialize(self, generator: torch.Generator) -> None:
        for layer in self.layers:
            init_linear(layer, HIDDEN_GAIN, generator)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = F.elu(layer(x))
        return x


class GATv2Layer(nn.Module):
    """Section 1.6: dense masked GATv2 with edge attributes, ELU and a residual.

    ``s = a_m^T LeakyReLU(W_t x_i + W_s x_j + W_e e_ji)``, softmax over the sources of
    edges into ``i`` (including ``i``), ``x'_i = ELU(concat_m sum_j alpha W_s x_j + b) + x_i``.
    Parameters: ``d(2d + d_e + 2)``.
    """

    def __init__(self, dim: int, heads: int, graph: Graph) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.dim, self.heads, self.head_dim = dim, heads, dim // heads
        self.w_source = linear(dim, dim, bias=False)
        self.w_target = linear(dim, dim, bias=False)
        self.w_edge = linear(EDGE_DIM, dim, bias=False)
        self.attention = nn.Parameter(torch.empty(heads, self.head_dim))
        self.bias = nn.Parameter(torch.empty(dim))
        # Derived from the config, not learned: kept out of the state_dict.
        self.register_buffer("edge_mask", torch.tensor(graph.mask), persistent=False)
        self.register_buffer("edge_attr", torch.tensor(graph.attr, dtype=torch.float32), persistent=False)

    def initialize(self, generator: torch.Generator) -> None:
        for weight in (self.w_source.weight, self.w_target.weight, self.w_edge.weight, self.attention):
            nn.init.xavier_uniform_(weight, generator=generator)
        nn.init.zeros_(self.bias)

    def attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """``alpha[..., i, j, m]`` for target ``i``, source ``j`` and head ``m``."""
        return self.forward(x, return_attention=True)[1]

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        lead, nodes = x.shape[:-2], x.shape[-2]
        source = self.w_source(x).reshape(*lead, nodes, self.heads, self.head_dim)
        target = self.w_target(x).reshape(*lead, nodes, self.heads, self.head_dim)
        edge = self.w_edge(self.edge_attr).reshape(nodes, nodes, self.heads, self.head_dim)
        pre = target.unsqueeze(-3) + source.unsqueeze(-4) + edge  # [..., i, j, m, c]
        scores = torch.einsum("...ijmc,mc->...ijm", F.leaky_relu(pre, LEAKY_SLOPE), self.attention)
        scores = scores.masked_fill(~self.edge_mask.unsqueeze(-1), float("-inf"))
        alpha = torch.softmax(scores, dim=-2)
        messages = torch.einsum("...ijm,...jmc->...imc", alpha, source).reshape(*lead, nodes, self.dim)
        output = F.elu(messages + self.bias) + x
        return (output, alpha) if return_attention else output


class ActorHead(nn.Module):
    """Shared ``Linear(d, d), ELU, Linear(d, 4)`` on nodes 0-3: ``d^2 + d + 4d + 4`` parameters."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.hidden = linear(dim, dim)
        self.output = linear(dim, NUM_CHOICES)

    def initialize(self, generator: torch.Generator) -> None:
        init_linear(self.hidden, HIDDEN_GAIN, generator)
        init_linear(self.output, ACTOR_OUTPUT_GAIN, generator)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        return self.output(F.elu(self.hidden(nodes[..., :NUM_SERVICES, :])))


class CriticHead(nn.Module):
    """Mean over 5 nodes, ``Linear(d, d), ELU, Linear(d, 1)``: ``d^2 + d + d + 1`` parameters."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.hidden = linear(dim, dim)
        self.output = linear(dim, 1)

    def initialize(self, generator: torch.Generator) -> None:
        init_linear(self.hidden, HIDDEN_GAIN, generator)
        init_linear(self.output, CRITIC_OUTPUT_GAIN, generator)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        return self.output(F.elu(self.hidden(nodes.mean(dim=-2)))).squeeze(-1)


# ------------------------------------------------------------------------- Models 1 and 2
class MLPActor(nn.Module):
    def __init__(self, window: int, hidden: int) -> None:
        super().__init__()
        self.window = window
        self.trunk = MLPTrunk(window * NUM_NODES * NUM_FEATURES, hidden)
        self.output = linear(hidden, NUM_SERVICES * NUM_CHOICES)

    def initialize(self, generator: torch.Generator) -> None:
        self.trunk.initialize(generator)
        init_linear(self.output, ACTOR_OUTPUT_GAIN, generator)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        check_windows(windows, self.window)
        flat = windows.reshape(windows.shape[0], -1)  # [W, 5, 9] in row-major order
        return self.output(self.trunk(flat)).reshape(-1, NUM_SERVICES, NUM_CHOICES)


class MLPCritic(nn.Module):
    def __init__(self, window: int, hidden: int) -> None:
        super().__init__()
        self.window = window
        self.trunk = MLPTrunk(window * NUM_NODES * NUM_FEATURES, hidden)
        self.output = linear(hidden, 1)

    def initialize(self, generator: torch.Generator) -> None:
        self.trunk.initialize(generator)
        init_linear(self.output, CRITIC_OUTPUT_GAIN, generator)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        check_windows(windows, self.window)
        return self.output(self.trunk(windows.reshape(windows.shape[0], -1))).squeeze(-1)


# --------------------------------------------------------------- Model 3 and its variants
class WindowGraphEncoder(nn.Module):
    """Per node: 8 frames oldest first (72) plus identity (5), ``Linear(77, 64)``, ELU, 2 GATv2."""

    def __init__(self, window: int, dim: int, graph: Graph) -> None:
        super().__init__()
        self.window = window
        self.input = linear(window * NUM_FEATURES + NUM_NODES, dim)
        self.layers = nn.ModuleList([GATv2Layer(dim, GAT_HEADS, graph) for _ in range(GAT_LAYERS)])
        self.register_buffer("identity", torch.eye(NUM_NODES), persistent=False)

    def initialize(self, generator: torch.Generator) -> None:
        init_linear(self.input, HIDDEN_GAIN, generator)
        for layer in self.layers:
            layer.initialize(generator)

    def node_inputs(self, windows: torch.Tensor) -> torch.Tensor:
        check_windows(windows, self.window)
        batch = windows.shape[0]
        per_node = windows.permute(0, 2, 1, 3).reshape(batch, NUM_NODES, self.window * NUM_FEATURES)
        return torch.cat([per_node, self.identity.expand(batch, NUM_NODES, NUM_NODES)], dim=-1)

    def forward(self, windows: torch.Tensor, layers: int = GAT_LAYERS) -> torch.Tensor:
        x = F.elu(self.input(self.node_inputs(windows)))
        for layer in self.layers[:layers]:
            x = layer(x)
        return x


class GraphActor(nn.Module):
    def __init__(self, window: int, dim: int, graph: Graph) -> None:
        super().__init__()
        self.encoder = WindowGraphEncoder(window, dim, graph)
        self.head = ActorHead(dim)

    def initialize(self, generator: torch.Generator) -> None:
        self.encoder.initialize(generator)
        self.head.initialize(generator)

    def forward(self, windows: torch.Tensor, layers: int = GAT_LAYERS) -> torch.Tensor:
        return self.head(self.encoder(windows, layers))


class GraphCritic(nn.Module):
    def __init__(self, window: int, dim: int, graph: Graph) -> None:
        super().__init__()
        self.encoder = WindowGraphEncoder(window, dim, graph)
        self.head = CriticHead(dim)

    def initialize(self, generator: torch.Generator) -> None:
        self.encoder.initialize(generator)
        self.head.initialize(generator)

    def forward(self, windows: torch.Tensor, layers: int = GAT_LAYERS) -> torch.Tensor:
        return self.head(self.encoder(windows, layers))


# ------------------------------------------------------------------------------- Model 4
class RecurrentGraphCore(nn.Module):
    """Per step ``Linear(14, 48)``, ELU, two GATv2 layers, then one GRU shared by all nodes."""

    def __init__(self, dim: int, graph: Graph) -> None:
        super().__init__()
        self.dim = dim
        self.input = linear(NUM_FEATURES + NUM_NODES, dim)
        self.layers = nn.ModuleList([GATv2Layer(dim, GAT_HEADS, graph) for _ in range(GAT_LAYERS)])
        self.gru = nn.GRU(dim, dim, device="meta").to_empty(device="cpu")
        self.register_buffer("identity", torch.eye(NUM_NODES), persistent=False)

    def initialize(self, generator: torch.Generator) -> None:
        init_linear(self.input, HIDDEN_GAIN, generator)
        for layer in self.layers:
            layer.initialize(generator)
        dim = self.dim
        with torch.no_grad():
            for gate in range(3):  # PyTorch gate order r, z, n
                rows = slice(gate * dim, (gate + 1) * dim)
                nn.init.xavier_uniform_(self.gru.weight_ih_l0[rows], generator=generator)
                nn.init.orthogonal_(self.gru.weight_hh_l0[rows], HIDDEN_GAIN, generator=generator)
            nn.init.zeros_(self.gru.bias_ih_l0)
            nn.init.zeros_(self.gru.bias_hh_l0)

    def encode(self, frames: torch.Tensor, layers: int = GAT_LAYERS) -> torch.Tensor:
        identity = self.identity.expand(*frames.shape[:-2], NUM_NODES, NUM_NODES)
        x = F.elu(self.input(torch.cat([frames, identity], dim=-1)))
        for layer in self.layers[:layers]:
            x = layer(x)
        return x

    def sequence(self, frames: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """States after each step, ``[L, B, 5, d]``, starting from ``state [B, 5, d]``."""
        check_frames(frames, 4)
        steps, batch = frames.shape[:2]
        if tuple(state.shape) != (batch, NUM_NODES, self.dim) or state.dtype != torch.float32:
            raise ValueError(f"expected a float32 state [{batch}, 5, {self.dim}], got {tuple(state.shape)}")
        encoded = self.encode(frames).reshape(steps, batch * NUM_NODES, self.dim)
        output, _ = self.gru(encoded, state.reshape(1, batch * NUM_NODES, self.dim))
        return output.reshape(steps, batch, NUM_NODES, self.dim)


class RecurrentActor(nn.Module):
    def __init__(self, dim: int, graph: Graph) -> None:
        super().__init__()
        self.core = RecurrentGraphCore(dim, graph)
        self.head = ActorHead(dim)

    def initialize(self, generator: torch.Generator) -> None:
        self.core.initialize(generator)
        self.head.initialize(generator)

    def sequence(self, frames: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        states = self.core.sequence(frames, state)
        return self.head(states), states

    def step(self, frames: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        check_frames(frames, 3)
        logits, states = self.sequence(frames.unsqueeze(0), state)
        return logits[0], states[0]


class RecurrentCritic(nn.Module):
    def __init__(self, dim: int, graph: Graph) -> None:
        super().__init__()
        self.core = RecurrentGraphCore(dim, graph)
        self.head = CriticHead(dim)

    def initialize(self, generator: torch.Generator) -> None:
        self.core.initialize(generator)
        self.head.initialize(generator)

    def sequence(self, frames: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        states = self.core.sequence(frames, state)
        return self.head(states), states

    def step(self, frames: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        check_frames(frames, 3)
        values, states = self.sequence(frames.unsqueeze(0), state)
        return values[0], states[0]


# ------------------------------------------------------------------------------- agent
class Agent(nn.Module):
    """An actor and a critic with no shared parameters. ``state_dict`` names start with
    ``actor.`` or ``critic.``."""

    def __init__(self, spec: ModelSpec, actor: nn.Module, critic: nn.Module) -> None:
        super().__init__()
        self.spec = spec
        self.actor = actor
        self.critic = critic

    @property
    def model_id(self) -> str:
        return self.spec.model_id

    @property
    def recurrent(self) -> bool:
        return self.spec.recurrent

    @property
    def window(self) -> Optional[int]:
        return self.spec.window

    @property
    def state_dim(self) -> int:
        return self.spec.hidden_dim

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def zero_state(self, batch: int) -> torch.Tensor:
        if not self.recurrent:
            raise ValueError(f"{self.model_id} has no recurrent state")
        return torch.zeros(batch, NUM_NODES, self.state_dim, dtype=torch.float32)


def build_agent(model_id: str, generator: Optional[torch.Generator], config: object = None) -> Agent:
    """Build a model. With ``generator=None`` the parameters are NaN until a state_dict is loaded."""
    spec = model_spec(model_id)
    cfg = require_default_config(config)
    if spec.kind == "mlp":
        actor: nn.Module = MLPActor(spec.window, spec.hidden_dim)
        critic: nn.Module = MLPCritic(spec.window, spec.hidden_dim)
    elif spec.kind == "gat":
        graph = build_graph(cfg, spec.edges)
        actor, critic = GraphActor(spec.window, spec.hidden_dim, graph), GraphCritic(spec.window, spec.hidden_dim, graph)
    else:
        graph = build_graph(cfg, spec.edges)
        actor, critic = RecurrentActor(spec.hidden_dim, graph), RecurrentCritic(spec.hidden_dim, graph)
    agent = Agent(spec, actor, critic)
    counts = (sum(p.numel() for p in actor.parameters()), sum(p.numel() for p in critic.parameters()))
    if counts != (spec.actor_params, spec.critic_params):
        raise RuntimeError(f"{model_id}: parameter counts {counts} differ from Section 1.8")
    with torch.no_grad():
        if generator is None:
            for parameter in agent.parameters():
                parameter.fill_(float("nan"))
        else:
            actor.initialize(generator)
            critic.initialize(generator)
    return agent


def unused_selfloop_parameters(agent: Agent) -> list[tuple[str, torch.Tensor]]:
    """``W_t``, ``W_e`` and ``a`` of every GATv2 layer: never learn under self-loops only."""
    return [(name, parameter) for name, parameter in agent.named_parameters()
            if name.endswith(("w_target.weight", "w_edge.weight", "attention"))]
