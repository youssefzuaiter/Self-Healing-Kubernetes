"""AT-ADP-1..5: the BaseController adapter and the frozen runner (SPEC_03 Sections 5.1 and 6.4)."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import torch

from rl.checkpoint import load_checkpoint, parameters_sha256, sidecar_path
from rl.controllers import PARAM_KEYS, RLController
from rl.settings import ALL_MODELS, GRID_BY_ID, PPOSettings, model_spec
from rl.tests.helpers import SETTINGS2, make_agent, smoke_traces
from rl.train import adapter_params, train
from sim.config import SimulatorConfig
from sim.runner import json_safe, run_benchmark_suite, run_episode


def params_for(model_id, training_seed=12_000):
    return adapter_params(model_spec(model_id), GRID_BY_ID["H3"], PPOSettings(), training_seed, 20,
                          "a" * 64, "b" * 64, "deadbeef")


class Recorder(RLController):
    """Records every proposal; behaves exactly like the adapter."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.proposals = []

    def propose(self, observation, config, step_index):
        proposal = super().propose(observation, config, step_index)
        self.proposals.append(proposal)
        return proposal


def test_at_adp_1_params_are_flat_json_native_and_unchanged_by_callers():
    for model_id in ALL_MODELS:
        controller = RLController(make_agent(model_id), params_for(model_id))
        params = controller.params
        assert tuple(params) == PARAM_KEYS
        assert all(type(key) is str and type(value) in (type(None), bool, int, float, str)
                   for key, value in params.items())
        assert type(params["torch_version"]) is str and params["torch_version"] == str(torch.__version__)
        assert json_safe(params) == params and json.loads(json.dumps(params)) == params
        params["model_id"] = "changed"
        params["new"] = 1
        assert controller.params == params_for(model_id)
        spec = model_spec(model_id)
        assert controller.params["chunk_length"] == (36 if spec.recurrent else None)
        assert controller.params["window"] == spec.window and controller.params["gru_hidden"] == spec.gru_hidden
        assert controller.name == f"rl_{model_id}_s12000"
    bad = dict(params_for("m1_mlp_w1"), learning_rate=np.float64(1e-4))
    with pytest.raises(ValueError):
        RLController(make_agent("m1_mlp_w1"), bad)
    with pytest.raises(ValueError):
        RLController(make_agent("m1_mlp_w1"), {**params_for("m1_mlp_w1"), "nested": {"a": 1}})


def test_at_adp_2_runner_manifests_are_schema_1_0_0_round_trip_and_repeat_byte_identically(tmp_path):
    traces = smoke_traces(2, start=3)
    for model_id in ("m1_mlp_w1", "m4_gatv2_gru"):
        manifest = run_episode(RLController(make_agent(model_id), params_for(model_id)), traces[0], seed=0)
        assert manifest["manifest_schema_version"] == "1.0.0"
        assert json.loads(json.dumps(manifest)) == manifest
        assert manifest["controller"]["params"] == params_for(model_id)
        assert manifest["metrics"]["shield_fallback_count"] == 0
        assert manifest["metrics"]["control_steps_executed"] == 360
    outputs = []
    for run in ("first", "second"):
        controllers = [RLController(make_agent(m), params_for(m)) for m in ("m2_mlp_w8", "m3_gatv2_w8")]
        run_benchmark_suite(controllers, traces, seed=0, output_dir=tmp_path / run)
        outputs.append({p.name: p.read_bytes() for p in sorted((tmp_path / run).iterdir())})
    assert len(outputs[0]) == 4 and outputs[0] == outputs[1]


def test_at_adp_3_step_zero_hold_step_counter_and_no_state_leak_between_episodes():
    agent = make_agent("m1_mlp_w1")
    with torch.no_grad():
        agent.actor.output.weight.zero_()
        agent.actor.output.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 9.0] * 4))  # always +2 after step 0
    controller = Recorder(agent, params_for("m1_mlp_w1"))
    manifest = run_episode(controller, smoke_traces(1, start=1)[0], seed=0)
    assert controller.proposals[0] == (0, 0, 0, 0) and set(controller.proposals[1:]) == {(2, 2, 2, 2)}
    assert all(type(x) is int for proposal in controller.proposals for x in proposal)
    assert manifest["metrics"]["control_steps_executed"] == 360
    observation = {"node_features": np.zeros((5, 9))}
    controller.reset()
    for wrong in (1, -1, np.int64(0), True, 0.0):
        with pytest.raises(ValueError):
            controller.propose(observation, SimulatorConfig(), wrong)
    controller.propose(observation, SimulatorConfig(), 0)
    with pytest.raises(ValueError):
        controller.propose(observation, SimulatorConfig(), 0)
    controller.propose(observation, SimulatorConfig(), 1)

    for model_id in ("m2_mlp_w8", "m4_gatv2_gru"):
        traces = smoke_traces(2, start=5)
        reused = Recorder(make_agent(model_id), params_for(model_id))
        run_episode(reused, traces[0], seed=0)
        reused.proposals.clear()
        run_episode(reused, traces[1], seed=0)
        fresh = Recorder(make_agent(model_id), params_for(model_id))
        run_episode(fresh, traces[1], seed=0)
        assert reused.proposals == fresh.proposals and len(fresh.proposals) == 360


def test_at_adp_4_two_training_seeds_of_one_model_write_different_files(tmp_path):
    controllers = [RLController(make_agent("m3_gatv2_w8", seed), params_for("m3_gatv2_w8", seed))
                   for seed in (12_000, 12_001)]
    assert controllers[0].name != controllers[1].name
    run_benchmark_suite(controllers, smoke_traces(1, start=2), seed=0, output_dir=tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert len(names) == 2
    assert names[0].startswith("rl_m3_gatv2_w8_s12000__") and names[1].startswith("rl_m3_gatv2_w8_s12001__")


def test_at_adp_5_a_loaded_checkpoint_reproduces_actions_and_a_tampered_file_is_refused(tmp_path):
    for model_id in ("m1_mlp_w1", "m3_gatv2_w8_selfloop", "m4_gatv2_gru"):
        result = train(model_id, 12_003, GRID_BY_ID["H8"], 1, tmp_path / model_id, settings=SETTINGS2,
                       evaluate_every=1, validate=False)
        saved = result["checkpoints"][-1]
        assert saved["iteration"] == 1 and saved["parameters_sha256"] == parameters_sha256(result["agent"])
        loaded = RLController.from_checkpoint(saved["weights"])
        sidecar = json.loads(sidecar_path(saved["weights"]).read_text())
        in_memory = Recorder(result["agent"], sidecar["params"])
        from_disk = Recorder(loaded.agent, sidecar["params"])
        for trace in smoke_traces(2, start=4):
            run_episode(in_memory, trace, seed=0)
            run_episode(from_disk, trace, seed=0)
        assert in_memory.proposals == from_disk.proposals and len(in_memory.proposals) == 720
        assert loaded.params["checkpoint_sha256"] == saved["checkpoint_sha256"]

        tampered_dir = tmp_path / f"{model_id}_tampered"
        tampered_dir.mkdir()
        weights = tampered_dir / "copy.pt"
        shutil.copy(saved["weights"], weights)
        shutil.copy(sidecar_path(saved["weights"]), sidecar_path(weights))
        load_checkpoint(weights)  # an exact copy loads
        data = bytearray(weights.read_bytes())
        data[len(data) // 2] ^= 0x01
        weights.write_bytes(bytes(data))
        with pytest.raises(ValueError):
            load_checkpoint(weights)
        with pytest.raises(ValueError):
            RLController.from_checkpoint(weights)
        shutil.copy(saved["weights"], weights)
        forged = json.loads(sidecar_path(weights).read_text())
        forged["params"]["parameters_sha256"] = "0" * 64
        sidecar_path(weights).write_text(json.dumps(forged))
        with pytest.raises(ValueError):
            load_checkpoint(weights)
