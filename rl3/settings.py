"""Fixed Stage 3 settings (SPEC_04). Nothing here is tuned."""
from __future__ import annotations

import math
from dataclasses import dataclass

SPEC_VERSION = "1.0.0"
SPEC_FILE = "docs/SPEC_04_STAGE3.md"
SPEC_SHA256 = "a0728f0b41aa414619f5c3a3b7cebb5b442c0c377861c1f59813e389ecf8ba53"  # Version 1.0.0
SPEC_LABEL = f"SPEC_04 {SPEC_VERSION}"
ADAPTER_SCHEMA = "3.0.0"
STAGE2_TAG = "stage-2-frozen"
STAGE2_COMMIT = "8404789d0d5414af9adbd8efe251013800f358e0"

# S3-01: the two models carried forward, with their RL-32 configurations. Dict order is the
# primary-pair tie order (Section 5.3: ties go to M4).
MODELS = {"m4_gatv2_gru": "H1", "m3_gatv2_w8_selfloop": "H4"}
ITERATIONS = 360  # S03-1.9 final-run budget, every Stage 3 run
EVALUATE_EVERY = 20
EPISODE_STEPS = 360


@dataclass(frozen=True)
class Arm:
    """One training arm of Section 3."""

    arm_id: str
    symmetric: bool  # F1: choices {-1, 0, +1}; +2 has probability exactly 0
    reward_scaling: bool  # F2: training reward divided by C_static / 360
    hold_bias: bool  # F3: initial hold probability about 0.7 (only with F1)


# S3-03: exactly these arms, in tie-breaking order.
ARMS = (
    Arm("F0", False, False, False),
    Arm("F1", True, False, False),
    Arm("F2", False, True, False),
    Arm("F12", True, True, False),
    Arm("F123", True, True, True),
)
ARMS_BY_ID = {arm.arm_id: arm for arm in ARMS}

F1_MASK = (0.0, 0.0, 0.0, -1e9)  # S3-04: added to every head's logits
P_HOLD = 0.7  # S3-05
F1_CHOICES = 3


def hold_bias(choices: int = F1_CHOICES, p_hold: float = P_HOLD) -> float:
    """``b = ln(p (n - 1) / (1 - p))``: with zero logits elsewhere, softmax gives ``p`` to hold."""
    return math.log(p_hold * (choices - 1) / (1.0 - p_hold))


# Screening and final runs (Sections 5 and 6).
SCREENING_SEEDS = (13_000, 13_001, 13_002)
FINAL_SEED_START = 14_000
OTHER_MODEL_SEEDS = 10
SEALED_COUNT = 28

# Statistics (Sections 5.4, 5.5, 6.3, 6.4).
MARGIN = 0.05
ALPHA_ONE_SIDED = 0.025
EXIT_MARGIN = 0.05
POWER_TARGET = 0.80
N_CANDIDATES = (10, 12, 15, 20, 25)
SIGMA_FLOOR = 0.06
POWER_REPLICATES = 200_000
POWER_SEED = 610_000_000
BOOTSTRAP_SEED = 600_000_001
BOOTSTRAP_RESAMPLES = 10_000

# Guards (Section 6.5).
G1_MAX_RATIO = 1.02
G2_MAX_MEDIAN_OVERRIDES = 120
G4_MAX_FAMILY_GAP = 0.10


def arm(arm_id: str) -> Arm:
    if arm_id not in ARMS_BY_ID:
        raise ValueError(f"unknown Stage 3 arm {arm_id!r}; the arms are {tuple(ARMS_BY_ID)}")
    return ARMS_BY_ID[arm_id]


def require_model(model_id: str) -> str:
    if model_id not in MODELS:
        raise ValueError(f"Stage 3 carries only {tuple(MODELS)}, got {model_id!r} (SPEC_04 S3-01)")
    return model_id
