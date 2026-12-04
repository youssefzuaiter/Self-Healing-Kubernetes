"""Stage 3 checkpoints are Stage 2 checkpoints with Stage 3 params in the sidecar (SPEC_04 Section 3.1)."""
from __future__ import annotations

from pathlib import Path

from rl.checkpoint import load_checkpoint as load_stage2_checkpoint
from rl.models import Agent
from rl3.arms import prepare_agent
from rl3.controllers import check_params


def load_checkpoint(weights_path: Path) -> tuple[Agent, dict]:
    """Stage 2's verified loader, then the sidecar's arm: the F1 mask is re-applied."""
    agent, sidecar = load_stage2_checkpoint(weights_path)
    params = check_params(sidecar["params"])
    return prepare_agent(agent, params["arm"], initialize=False), sidecar
