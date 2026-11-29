"""Checkpoints: weights, JSON sidecar and hashes (SPEC_03 Section 6.4).

A checkpoint is ``torch.save`` of plain state_dicts ``{"actor": ..., "critic": ...}``, loaded
with ``weights_only=True``. ``checkpoint_sha256`` is the SHA-256 of that file.
``parameters_sha256`` hashes every tensor's name, dtype, shape and little-endian bytes in
sorted name order, so it does not depend on serialization. Files are created exclusively
and never overwritten. Optimizer state goes to a separate file, for resuming only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from rl.models import Agent, build_agent
from sim.runner import json_safe

WEIGHTS_SUFFIX = ".pt"
SIDECAR_SUFFIX = ".json"
OPTIMIZER_SUFFIX = ".optim.pt"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parameters_sha256(source: Agent | Mapping[str, torch.Tensor]) -> str:
    tensors = source.state_dict() if isinstance(source, Agent) else source
    digest = hashlib.sha256()
    for name in sorted(tensors):
        array = tensors[name].detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(tensors[name].dtype).encode("utf-8") + b"\0")
        digest.update(repr(tuple(array.shape)).encode("utf-8") + b"\0")
        digest.update(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes(order="C"))
    return digest.hexdigest()


def all_finite(agent: Agent) -> bool:
    return all(bool(torch.isfinite(parameter).all()) for parameter in agent.parameters())


def checkpoint_stem(model_id: str, training_seed: int, config_id: str, iteration: int) -> str:
    return f"{model_id}_s{training_seed}_{config_id}_it{iteration:04d}"


def save_weights(directory: Path, stem: str, agent: Agent) -> tuple[Path, str]:
    path = Path(directory) / f"{stem}{WEIGHTS_SUFFIX}"
    with path.open("xb") as stream:  # never overwrite
        torch.save({"actor": agent.actor.state_dict(), "critic": agent.critic.state_dict()}, stream)
    return path, file_sha256(path)


def save_optimizer(directory: Path, stem: str, optimizer: torch.optim.Optimizer) -> Path:
    path = Path(directory) / f"{stem}{OPTIMIZER_SUFFIX}"
    with path.open("xb") as stream:
        torch.save(optimizer.state_dict(), stream)
    return path


def write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(json_safe(payload), indent=2, sort_keys=True) + "\n"
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(text)


def sidecar_path(weights_path: Path) -> Path:
    path = Path(weights_path)
    return path.with_name(path.name[: -len(WEIGHTS_SUFFIX)] + SIDECAR_SUFFIX)


def load_checkpoint(weights_path: Path) -> tuple[Agent, dict]:
    """Load and verify a checkpoint. A file whose hash differs from its sidecar is refused."""
    weights_path = Path(weights_path)
    sidecar = json.loads(sidecar_path(weights_path).read_text(encoding="utf-8"))
    params = sidecar["params"]
    actual = file_sha256(weights_path)
    if actual != params["checkpoint_sha256"]:
        raise ValueError(f"{weights_path.name}: SHA-256 {actual} does not match the recorded "
                         f"{params['checkpoint_sha256']}; the file was changed")
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if set(state) != {"actor", "critic"}:
        raise ValueError(f"{weights_path.name}: expected actor and critic state_dicts")
    agent = build_agent(params["model_id"], None)
    agent.actor.load_state_dict(state["actor"], strict=True)
    agent.critic.load_state_dict(state["critic"], strict=True)
    if parameters_sha256(agent) != params["parameters_sha256"]:
        raise ValueError(f"{weights_path.name}: parameters_sha256 does not match the sidecar")
    if not all_finite(agent):
        raise ValueError(f"{weights_path.name}: non-finite parameters")
    agent.eval()
    return agent, sidecar
