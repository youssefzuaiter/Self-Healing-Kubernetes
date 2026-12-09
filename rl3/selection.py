"""Gate 3B selection rules (SPEC_04 Sections 5.2 to 5.4): checkpoints, arms, the primary pair, the exit rule."""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from rl3.settings import ARMS, EXIT_MARGIN, MODELS, SCREENING_SEEDS

PRIMARY_TIE_MODEL = "m4_gatv2_gru"  # S3-12: ties go to M4
BASELINES = ("sim_hpa", "tuned_reactive_threshold")


def select_checkpoint(saved: Sequence[Mapping]) -> Optional[dict]:
    """Section 5.2: the lowest ``S_val``, ties to the earliest checkpoint."""
    scored = [dict(record) for record in saved if record["validation_score"] is not None]
    return min(scored, key=lambda record: (record["validation_score"], record["iteration"])) if scored else None


def select_arms(scores: Mapping[tuple[str, str], Sequence[float]]) -> dict[str, dict]:
    """Per model, the arm with the lowest mean over its 3 seeds; ties to the earlier arm (Section 5.3)."""
    expected = {(model, arm.arm_id) for model in MODELS for arm in ARMS}
    if set(scores) != expected:
        raise ValueError(f"selection needs exactly every model and arm: missing {sorted(expected - set(scores))}, "
                         f"extra {sorted(set(scores) - expected)}")
    chosen = {}
    for model in MODELS:
        means = {}
        for arm in ARMS:
            values = [float(v) for v in scores[(model, arm.arm_id)]]
            if len(values) != len(SCREENING_SEEDS) or not all(np.isfinite(values)):
                raise ValueError(f"{model} {arm.arm_id}: need {len(SCREENING_SEEDS)} finite seed scores")
            means[arm.arm_id] = float(np.mean(values))
        order = {arm.arm_id: index for index, arm in enumerate(ARMS)}
        best = min(means, key=lambda arm_id: (means[arm_id], order[arm_id]))
        chosen[model] = {"arm": best, "mean": means[best], "scores": list(scores[(model, best)]), "means": means}
    return chosen


def select_primary(chosen: Mapping[str, Mapping]) -> dict:
    """The (model, arm) with the lowest per-model mean; ties go to M4. The other model keeps its arm."""
    if set(chosen) != set(MODELS):
        raise ValueError("primary-pair selection needs both Stage 3 models")
    model = min(MODELS, key=lambda m: (chosen[m]["mean"], 0 if m == PRIMARY_TIE_MODEL else 1))
    other = next(m for m in MODELS if m != model)
    return {"model_id": model, "arm": chosen[model]["arm"], "mean": chosen[model]["mean"],
            "scores": list(chosen[model]["scores"]), "other_model": other, "other_arm": chosen[other]["arm"],
            "other_mean": chosen[other]["mean"]}


def exit_threshold(baseline_scores: Mapping[str, float]) -> float:
    """``min_b S_val(b) + 0.05`` over both adaptive baselines (Section 5.4)."""
    if set(baseline_scores) != set(BASELINES):
        raise ValueError(f"the exit rule needs exactly the baselines {BASELINES}")
    return min(float(baseline_scores[b]) for b in BASELINES) + EXIT_MARGIN


def exit_rule(primary_mean: float, baseline_scores: Mapping[str, float]) -> dict:
    threshold = exit_threshold(baseline_scores)
    return {"rule": "continue only if the primary pair's mean S_val < min_b S_val(b) + 0.05",
            "baseline_scores": dict(baseline_scores), "threshold": threshold, "primary_mean": float(primary_mean),
            "continue": float(primary_mean) < threshold}
