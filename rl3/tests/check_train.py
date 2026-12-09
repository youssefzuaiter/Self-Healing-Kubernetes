"""AT3-EQ-1, AT3-EQ-2, AT3-SEED-2 and the Stage 3 training loop's arm handling (SPEC_04 Sections 3, 4.2)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from rl import checkpoint as checkpoint2
from rl import evaluate
from rl import train as train2
from rl.controllers import RLController
from rl.models import build_agent
from rl.settings import GRID_BY_ID, HOLD_INDEX, PPOSettings
from rl3 import arms, reward, settings, workloads
from rl3 import train as train3
from rl3.controllers import RL3Controller, adapter_params
from rl3.tests.helpers import ROOT, TEST_SEED, generator, range_trace
from sim.baselines import StaticBaseline
from sim.config import SimulatorConfig
from sim.runner import run_episode

MODELS = tuple(settings.MODELS)
STAGE2_TEST_SEED = 12_000
FLOAT32_LN_14_OVER_3 = 1.5404450893402100


def small(n_envs: int = 2) -> PPOSettings:
    return PPOSettings(n_envs=n_envs)


@pytest.fixture(scope="module")
def two_entries():
    return evaluate.validation_entries()[:2]


@pytest.mark.parametrize("model_id", MODELS)
def test_at3_eq_1_f0_under_scheme_stage2_reproduces_stage2_training(model_id, tmp_path, two_entries):
    hp = GRID_BY_ID[settings.MODELS[model_id]]
    stage2 = train2.train(model_id, STAGE2_TEST_SEED, hp, 2, tmp_path / "s2", settings=small(), evaluate_every=1,
                          validation_entries=two_entries)
    stage3 = train3.train3(model_id, "F0", STAGE2_TEST_SEED, 2, tmp_path / "s3", scheme=workloads.STAGE2,
                           settings=small(), evaluate_every=1, validation_entries=two_entries)
    assert [c["iteration"] for c in stage3["checkpoints"]] == [0, 1, 2]
    assert [c["parameters_sha256"] for c in stage3["checkpoints"]] == \
        [c["parameters_sha256"] for c in stage2["checkpoints"]]
    assert [c["validation_score"] for c in stage3["checkpoints"]] == \
        [c["validation_score"] for c in stage2["checkpoints"]]
    assert stage3["final_parameters_sha256"] == stage2["final_parameters_sha256"]
    for row3, row2 in zip(stage3["history"], stage2["history"], strict=True):
        assert row3["episode_returns"] == row2["episode_returns"]
        assert row3["episodes"] == row2["episodes"]
        assert row3["episode_returns_scaled"] is None
    assert stage3["status"] == stage2["status"]
    assert stage3["arm"] == "F0" and stage3["scheme"] == "STAGE2"


@pytest.mark.parametrize("arm_id", ("F0", "F2"))
def test_at3_eq_2_stage3_manifests_equal_stage2_manifests_on_the_same_weights(arm_id):
    agent = arms.build_agent3("m4_gatv2_gru", arm_id, generator())
    params3 = adapter_params(agent, arm_id, GRID_BY_ID["H1"], PPOSettings(), TEST_SEED, 0, "a" * 64,
                             checkpoint2.parameters_sha256(agent), "c" * 40)
    params2 = {key: params3[key] for key in params3 if key not in ("arm", "reward_scaling")}
    params2.update(adapter_schema="1.0.0", spec_version="1.0.5")
    trace = range_trace(5)
    m3 = run_episode(RL3Controller(agent, params3), trace, seed=0)
    m2 = run_episode(RLController(build_agent("m4_gatv2_gru", generator()), params2), trace, seed=0)
    for manifest in (m3, m2):
        manifest.pop("git")
        manifest["controller"].pop("params")
    assert m3["controller"].pop("name") == f"rl3_m4_gatv2_gru_{arm_id}_s{TEST_SEED}"
    assert m2["controller"].pop("name") == f"rl_m4_gatv2_gru_s{TEST_SEED}"
    assert m3 == m2


def test_at3_seed_2_one_training_seed_gives_one_trace_sequence_for_every_model_and_arm(tmp_path):
    sequences = {}
    for model_id in MODELS:
        for arm in settings.ARMS:
            result = train3.train3(model_id, arm.arm_id, TEST_SEED, 1, tmp_path / f"{model_id}_{arm.arm_id}",
                                   settings=small(), validate=False)
            sequences[(model_id, arm.arm_id)] = [row["sha256"] for row in result["trace_log"]]
    expected = [workloads.training_episode(workloads.STAGE3, TEST_SEED, e)[0].sha256 for e in range(2)]
    assert all(sequence == expected for sequence in sequences.values()), sequences


def test_f1_training_never_moves_the_plus_two_output_row(tmp_path):
    initial = arms.build_agent3("m4_gatv2_gru", "F1", generator())
    result = train3.train3("m4_gatv2_gru", "F1", TEST_SEED, 1, tmp_path, settings=small(), validate=False)
    trained = result["agent"].actor.head.output
    assert torch.equal(trained.weight[3], initial.actor.head.output.weight[3])
    assert torch.equal(trained.bias[3], initial.actor.head.output.bias[3])
    assert not torch.equal(trained.weight[:3], initial.actor.head.output.weight[:3])
    assert result["adam_updates"] > 0


def test_f123_training_starts_from_the_hold_bias_and_logs_raw_and_scaled_returns(tmp_path, two_entries):
    result = train3.train3("m3_gatv2_w8_selfloop", "F123", TEST_SEED, 1, tmp_path, settings=small(),
                           evaluate_every=1, validation_entries=two_entries)
    first = torch.load(result["checkpoints"][0]["weights"], map_location="cpu", weights_only=True)
    assert float(first["actor"]["head.output.bias"][HOLD_INDEX]) == FLOAT32_LN_14_OVER_3
    row = result["history"][0]
    traces = [workloads.training_episode(workloads.STAGE3, TEST_SEED, e)[0] for e in range(2)]
    fresh = [-run_episode(StaticBaseline(), trace, seed=0)["metrics"]["total_reward"] for trace in traces]
    assert row["static_costs"] == fresh
    for raw, scaled, cost in zip(row["episode_returns"], row["episode_returns_scaled"], fresh, strict=True):
        assert scaled == pytest.approx(raw / (cost / 360.0), rel=1e-12)
        assert scaled != pytest.approx(raw / cost, rel=1e-3)  # per step, not per episode
    assert result["static_cache"] == {"path": None, "hits": 0, "computed": 2}


def test_loading_a_trained_f123_checkpoint_keeps_its_trained_hold_bias(tmp_path):
    result = train3.train3("m4_gatv2_gru", "F123", TEST_SEED, 1, tmp_path, settings=small(), validate=False,
                           evaluate_every=1)
    weights = result["checkpoints"][1]["weights"]
    raw = torch.load(weights, map_location="cpu", weights_only=True)["actor"]["head.output.bias"]
    assert float(raw[HOLD_INDEX]) != FLOAT32_LN_14_OVER_3  # training moved it
    controller = RL3Controller.from_checkpoint(weights)
    assert torch.equal(controller.agent.actor.head.output.bias, raw)  # F3 acts at initialization only


def test_f2_validation_scores_equal_stage2_validation_of_the_same_weights(tmp_path, two_entries):
    result = train3.train3("m3_gatv2_w8_selfloop", "F2", TEST_SEED, 1, tmp_path, settings=small(),
                           evaluate_every=1, validation_entries=two_entries)
    for record in result["checkpoints"]:
        agent, sidecar = checkpoint2.load_checkpoint(record["weights"])  # the Stage 2 loader, frozen reward
        params2 = {key: value for key, value in sidecar["params"].items() if key not in ("arm", "reward_scaling")}
        params2.update(adapter_schema="1.0.0", spec_version="1.0.5")
        expected = evaluate.validate(RLController(agent, params2), two_entries)["score"]
        assert record["validation_score"] == expected


def test_a_campaign_static_cache_is_read_but_never_written_by_a_run(tmp_path):
    cache_path = tmp_path / "campaign" / "static_costs.json"
    reward.precompute("STAGE3", [TEST_SEED], 2, cache_path)
    before = cache_path.read_bytes()
    result = train3.train3("m3_gatv2_w8_selfloop", "F2", TEST_SEED, 1, tmp_path / "runs", settings=small(),
                           validate=False, static_cache=cache_path)
    assert result["static_cache"] == {"path": str(cache_path), "hits": 2, "computed": 0}
    assert cache_path.read_bytes() == before
    assert json.loads(before)["entries"] == {
        workloads.training_episode(workloads.STAGE3, TEST_SEED, e)[0].sha256: cost
        for e, cost in enumerate(result["history"][0]["static_costs"])}


def test_train3_records_the_arm_in_every_sidecar_and_names_runs_by_model_arm_and_seed(tmp_path):
    result = train3.train3("m4_gatv2_gru", "F12", TEST_SEED, 0, tmp_path, settings=small(), validate=False)
    assert result["run_dir"].endswith(f"rl3_m4_gatv2_gru_F12_s{TEST_SEED}")
    sidecar = json.loads(checkpoint2.sidecar_path(result["checkpoints"][0]["weights"]).read_text())
    assert sidecar["params"]["arm"] == "F12" and sidecar["params"]["reward_scaling"] is True
    assert sidecar["params"]["adapter_schema"] == "3.0.0" and sidecar["params"]["spec_version"] == "SPEC_04 1.0.2"
    controller = RL3Controller.from_checkpoint(result["checkpoints"][0]["weights"])
    assert arms.is_masked(controller.agent)


@pytest.mark.parametrize("bad", [
    dict(training_seed=15_000, scheme=workloads.STAGE2),  # STAGE2 is for 12_000-12_999 only
    dict(training_seed=12_000),  # Stage 2 seeds are not Stage 3 seeds
    dict(training_seed=10_000),
    dict(arm_id="F3"),
    dict(model_id="m1_mlp_w1"),
    dict(config=SimulatorConfig(cluster_quota=30)),
    dict(iterations=-1),
    dict(evaluate_every=0),
])
def test_train3_refuses_what_spec04_does_not_allow(bad, tmp_path):
    arguments = dict(model_id="m3_gatv2_w8_selfloop", arm_id="F0", training_seed=TEST_SEED, iterations=0,
                     output_dir=tmp_path, settings=small(), validate=False)
    arguments.update(bad)
    with pytest.raises(ValueError):
        train3.train3(**arguments)
    assert not any(tmp_path.iterdir())  # refused before anything was written


def test_train3_refuses_an_output_directory_inside_the_repository():
    with pytest.raises(ValueError):
        train3.train3("m3_gatv2_w8_selfloop", "F0", TEST_SEED, 0, ROOT / "rl3_outputs", settings=small(),
                      validate=False)
    assert not (ROOT / "rl3_outputs").exists()
