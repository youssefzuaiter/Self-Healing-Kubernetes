"""AT-MOD-1..10: model shapes, budgets, graph, GATv2 and isolation (SPEC_03 Sections 1.3-1.8)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from rl.controllers import RLController
from rl.graph import build_graph
from rl.models import FrameWindows, GATv2Layer, build_windows, unused_selfloop_parameters
from rl.ppo import prepare_rollout
from rl.settings import ALL_MODELS, GRID_BY_ID, MODELS, PPOSettings, model_spec
from rl.tests.helpers import HP, SETTINGS2, epoch_losses_and_grads, make_agent, rollout, smoke_traces
from rl.train import adapter_params
from sim.env import MicroserviceMeshEnv

GRAPH_FAMILY = ("m3_gatv2_w8", "m3_gatv2_w8_selfloop", "m3_gatv2_w8_complete")


def inputs(agent, batch: int, fill=None, generator=None):
    shape = (batch, 5, 9) if agent.recurrent else (batch, agent.window, 5, 9)
    if fill is not None:
        return torch.full(shape, float(fill))
    return torch.rand(shape, generator=generator)


def forward(agent, x):
    if agent.recurrent:
        state = agent.zero_state(x.shape[0])
        logits, h_actor = agent.actor.step(x, state)
        values, h_critic = agent.critic.step(x, state)
        return logits, values, h_actor, h_critic
    return agent.actor(x), agent.critic(x), None, None


def test_at_mod_1_exact_input_logit_value_and_hidden_shapes():
    for model_id in ALL_MODELS:
        agent = make_agent(model_id)
        for batch in (1, 20):
            logits, values, h_actor, h_critic = forward(agent, inputs(agent, batch, generator=torch.Generator().manual_seed(batch)))
            assert logits.shape == (batch, 4, 4) and logits.dtype == torch.float32
            assert values.shape == (batch,) and values.dtype == torch.float32
            if agent.recurrent:
                assert h_actor.shape == h_critic.shape == (batch, 5, 48)
                frames = torch.rand(36, batch, 5, 9)
                seq_logits, states = agent.actor.sequence(frames, agent.zero_state(batch))
                seq_values, _ = agent.critic.sequence(frames, agent.zero_state(batch))
                assert seq_logits.shape == (36, batch, 4, 4) and states.shape == (36, batch, 5, 48)
                assert seq_values.shape == (36, batch)
            else:
                expected_input = {1: (batch, 1, 5, 9), 8: (batch, 8, 5, 9)}[agent.window]
                assert tuple(inputs(agent, batch).shape) == expected_input


def test_at_mod_2_exact_parameter_counts_of_section_1_8():
    expected = {"m1_mlp_w1": (27_352, 25_807, 53_159), "m2_mlp_w8": (26_911, 26_071, 52_982),
                "m3_gatv2_w8": (26_564, 26_369, 52_933), "m3_gatv2_w8_selfloop": (26_564, 26_369, 52_933),
                "m4_gatv2_gru": (27_172, 27_025, 54_197), "m3_gatv2_w8_complete": (26_564, 26_369, 52_933)}

    def mlp(inputs_, h):
        return (inputs_ + 1) * h + 2 * (h * h + h)

    def gat(d):
        return d * (2 * d + 6)

    formula = {
        "m1_mlp_w1": (mlp(45, 102) + 16 * 103, mlp(45, 102) + 103),
        "m2_mlp_w8": (mlp(360, 55) + 16 * 56, mlp(360, 55) + 56),
        "m3_gatv2_w8": (78 * 64 + 2 * gat(64) + 64 * 64 + 64 + 4 * 64 + 4, 78 * 64 + 2 * gat(64) + 64 * 64 + 64 + 64 + 1),
        "m4_gatv2_gru": (15 * 48 + 2 * gat(48) + 3 * 48 * (2 * 48 + 2) + 48 * 48 + 48 + 4 * 48 + 4,
                         15 * 48 + 2 * gat(48) + 3 * 48 * (2 * 48 + 2) + 48 * 48 + 48 + 48 + 1),
    }
    for model_id, (actor_count, critic_count, total) in expected.items():
        agent = make_agent(model_id)
        counted = (sum(p.numel() for p in agent.actor.parameters()), sum(p.numel() for p in agent.critic.parameters()))
        assert counted == (actor_count, critic_count) and sum(counted) == total == agent.parameter_count()
        assert formula.get(model_id, formula.get("m3_gatv2_w8")) == counted
        assert abs(total - 53_000) <= 0.03 * 53_000
        assert MODELS[model_id].total_params == total
    selfloop = make_agent("m3_gatv2_w8_selfloop")
    unused = sum(p.numel() for _, p in unused_selfloop_parameters(selfloop))
    assert unused == 4 * (64 * 64 + 5 * 64) == 17_664
    assert selfloop.parameter_count() - unused == 35_269 == MODELS["m3_gatv2_w8_selfloop"].learnable_params


def test_at_mod_3_edges_attributes_directions_and_attention():
    call = build_graph(None, "call")
    forward_edges = {(0, 1): 1.0, (0, 2): 0.8, (0, 3): 0.2, (1, 4): 0.3, (2, 4): 0.5, (3, 4): 1.0}
    assert call.num_edges == 17 and call.in_degrees() == (4, 3, 3, 3, 4)
    assert set(call.edges) == set(forward_edges) | {(v, u) for u, v in forward_edges} | {(i, i) for i in range(5)}
    for (u, v), w in forward_edges.items():
        np.testing.assert_allclose(call.attr[v, u], [w, 1, 0, 0], rtol=0, atol=1e-7)  # forward u -> v
        np.testing.assert_allclose(call.attr[u, v], [w, 0, 1, 0], rtol=0, atol=1e-7)  # reverse v -> u
    for i in range(5):
        np.testing.assert_array_equal(call.attr[i, i], [0, 0, 0, 1])
    selfloop, complete = build_graph(None, "self_loop"), build_graph(None, "complete")
    assert selfloop.num_edges == 5 and np.array_equal(selfloop.mask, np.eye(5, dtype=bool))
    assert complete.num_edges == 25 and complete.mask.all()
    added = {(s, t) for s in range(5) for t in range(5)} - set(call.edges)
    assert added == {(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (0, 4), (4, 0)}
    for s, t in added:
        np.testing.assert_array_equal(complete.attr[t, s], [0, 0, 0, 0])
        assert not call.mask[t, s]
    for graph in (call, selfloop, complete):
        layer = GATv2Layer(16, 4, graph)
        layer.initialize(torch.Generator().manual_seed(3))
        alpha = layer.attention_weights(torch.randn(7, 5, 16, generator=torch.Generator().manual_seed(4)))
        assert alpha.shape == (7, 5, 5, 4)
        mask = torch.tensor(graph.mask)[None, :, :, None].expand_as(alpha)
        assert torch.all(alpha[~mask] == 0.0) and torch.all(alpha[mask] > 0.0)
        torch.testing.assert_close(alpha.sum(dim=2), torch.ones(7, 5, 4), rtol=0, atol=1e-6)


def reference_gatv2(x, ws, wt, we, a, b, mask, attr, heads):
    """Section 1.6 written out with explicit loops in float64."""
    nodes, dim = x.shape
    width = dim // heads
    source, target = x @ ws.T, x @ wt.T
    messages = np.zeros((nodes, dim))
    for i in range(nodes):
        for m in range(heads):
            cols = slice(m * width, (m + 1) * width)
            scores = {}
            for j in range(nodes):
                if mask[i, j]:
                    pre = target[i, cols] + source[j, cols] + (we @ attr[i, j])[cols]
                    scores[j] = float(a[m] @ np.where(pre > 0, pre, 0.2 * pre))
            top = max(scores.values())
            weights = {j: math.exp(s - top) for j, s in scores.items()}
            total = sum(weights.values())
            for j, weight in weights.items():
                messages[i, cols] += weight / total * source[j, cols]
    pre_activation = messages + b
    return np.where(pre_activation > 0, pre_activation, np.expm1(pre_activation)) + x


def test_at_mod_4_one_gatv2_layer_equals_a_hand_computed_result():
    for edge_set in ("call", "self_loop", "complete"):
        graph = build_graph(None, edge_set)
        layer = GATv2Layer(8, 4, graph)
        generator = torch.Generator().manual_seed(11)
        layer.initialize(generator)
        with torch.no_grad():
            layer.bias.copy_(torch.randn(8, generator=generator))
            layer.attention.mul_(3.0)  # sharpen attention so the weights are far from uniform
        x = torch.randn(3, 5, 8, generator=generator)
        got = layer(x).detach().numpy()
        p = {name: t.detach().double().numpy() for name, t in layer.named_parameters()}
        for b in range(3):
            expected = reference_gatv2(x[b].double().numpy(), p["w_source.weight"], p["w_target.weight"],
                                       p["w_edge.weight"], p["attention"], p["bias"], graph.mask,
                                       graph.attr.astype(np.float64), 4)
            np.testing.assert_allclose(got[b], expected, rtol=1e-5, atol=1e-5)


def test_at_mod_5_message_passing_reaches_the_gateway_after_two_layers_only():
    generator = torch.Generator().manual_seed(5)
    windows = torch.rand(4, 8, 5, 9, generator=generator)
    changed = windows.clone()
    changed[:, :, 4, :] = torch.rand(4, 8, 9, generator=generator)
    m3, selfloop, complete = (make_agent(m) for m in GRAPH_FAMILY)
    with torch.no_grad():
        assert torch.equal(m3.actor(windows, layers=1)[:, 0], m3.actor(changed, layers=1)[:, 0])
        assert torch.equal(m3.actor.encoder(windows, 1)[:, 0], m3.actor.encoder(changed, 1)[:, 0])
        assert not torch.equal(m3.actor.encoder(windows, 2)[:, 0], m3.actor.encoder(changed, 2)[:, 0])
        assert not torch.allclose(m3.actor(windows)[:, 0], m3.actor(changed)[:, 0], rtol=0, atol=1e-9)
        for layers in (1, 2):
            assert torch.equal(selfloop.actor(windows, layers=layers)[:, 0], selfloop.actor(changed, layers=layers)[:, 0])
        assert not torch.equal(complete.actor.encoder(windows, 1)[:, 0], complete.actor.encoder(changed, 1)[:, 0])
        m4 = make_agent("m4_gatv2_gru")
        frames, frames_changed = windows[:, -1], changed[:, -1]
        assert torch.equal(m4.actor.core.encode(frames, 1)[:, 0], m4.actor.core.encode(frames_changed, 1)[:, 0])
        assert not torch.equal(m4.actor.core.encode(frames, 2)[:, 0], m4.actor.core.encode(frames_changed, 2)[:, 0])
        state = m4.zero_state(4)
        assert not torch.equal(m4.actor.step(frames, state)[0][:, 0], m4.actor.step(frames_changed, state)[0][:, 0])


def test_at_mod_6_gradients_finite_nonzero_isolated_and_selfloop_exception():
    for model_id in ALL_MODELS:
        agent = make_agent(model_id)
        prepared = prepare_rollout(rollout(agent), agent, SETTINGS2)
        unused = {name for name, _ in unused_selfloop_parameters(agent)} if model_id == "m3_gatv2_w8_selfloop" else set()
        ever_nonzero = {name: False for name, _ in agent.named_parameters()}
        for seed in range(2):
            for *_, grads in epoch_losses_and_grads(agent, prepared, rng_seed=seed):
                for name, grad in grads.items():
                    if name in unused:  # (a) None or all-zero after the full PPO loss
                        assert grad is None or not grad.any(), name
                        continue
                    assert grad is not None and bool(torch.isfinite(grad).all()), name
                    ever_nonzero[name] |= bool(grad.any())
        assert all(ever_nonzero[name] for name in ever_nonzero if name not in unused), \
            [name for name, nonzero in ever_nonzero.items() if not nonzero and name not in unused]
        assert sum(agent.get_parameter(name).numel() for name in unused) == (17_664 if unused else 0)

        # Actor gradients never reach the critic, nor the reverse.
        from rl.ppo import feedforward_terms, recurrent_batch, recurrent_terms
        for part in ("actor", "critic"):
            agent.zero_grad(set_to_none=True)
            if agent.recurrent:
                terms = recurrent_terms(agent, recurrent_batch(prepared, range(len(prepared.chunks))), HP, SETTINGS2)
            else:
                terms = feedforward_terms(agent, prepared, range(prepared.slots), HP, SETTINGS2)
            (terms.policy + terms.entropy_loss if part == "actor" else terms.value).backward()
            other = agent.critic if part == "actor" else agent.actor
            own = agent.actor if part == "actor" else agent.critic
            assert all(p.grad is None for p in other.parameters())
            assert any(p.grad is not None and p.grad.any() for p in own.parameters())
        agent.zero_grad(set_to_none=True)

    # (b) From initialization, a fresh Adam(weight_decay=0.0) step leaves the 17,664 bitwise unchanged.
    agent = make_agent("m3_gatv2_w8_selfloop")
    prepared = prepare_rollout(rollout(agent), agent, SETTINGS2)
    initial = {name: p.detach().clone() for name, p in agent.named_parameters()}
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4, betas=(0.9, 0.999), eps=1e-5, weight_decay=0.0)
    from rl.ppo import feedforward_terms
    terms = feedforward_terms(agent, prepared, range(prepared.slots), HP, SETTINGS2)
    optimizer.zero_grad(set_to_none=True)
    terms.total.backward()
    optimizer.step()
    unused_names = [name for name, _ in unused_selfloop_parameters(agent)]
    assert sum(initial[n].numel() for n in unused_names) == 17_664
    for name in unused_names:
        before, after = initial[name], agent.get_parameter(name).detach()
        assert torch.equal(before.view(torch.int32), after.view(torch.int32)), name
    assert any(not torch.equal(initial[n], p.detach()) for n, p in agent.named_parameters() if n not in unused_names)


def test_at_mod_7_no_nan_or_inf_for_zero_one_and_random_inputs():
    for model_id in ALL_MODELS:
        agent = make_agent(model_id)
        with torch.no_grad():
            for fill in (0.0, 1.0, None):
                x = inputs(agent, 6, fill=fill, generator=torch.Generator().manual_seed(9))
                for output in forward(agent, x):
                    if output is not None:
                        assert bool(torch.isfinite(output).all()), (model_id, fill)
                if agent.recurrent:
                    frames = torch.full((50, 6, 5, 9), 1.0) if fill == 1.0 else torch.rand(50, 6, 5, 9)
                    for net in (agent.actor, agent.critic):
                        out, states = net.sequence(frames, torch.randn(6, 5, 48))
                        assert bool(torch.isfinite(out).all() and torch.isfinite(states).all())


def test_at_mod_8_windows_order_padding_reset_and_identical_bytes_across_models():
    frames = np.stack([np.full((1, 5, 9), k + 1, dtype=np.float32) for k in range(10)])  # frame k holds k + 1
    windows = FrameWindows(1, 8)
    for k in range(10):
        window = windows.push(frames[k])[0]
        expected = [0.0] * max(0, 7 - k) + [float(j + 1) for j in range(max(0, k - 7), k + 1)]
        assert [float(w[0, 0]) for w in window] == expected  # oldest first, zero padded
    windows.reset()
    assert not windows.frames.any()
    obs = np.random.default_rng(0).random((40, 3, 5, 9)).astype(np.float32)
    built = build_windows(obs, 8)
    pushed = FrameWindows(3, 8)
    for k in range(40):
        assert built[k].tobytes() == pushed.push(obs[k]).tobytes()

    # Models 2, 3, 3-self-loop and 3-complete receive byte-identical windows, in evaluation and training.
    env = MicroserviceMeshEnv(traffic_trace=smoke_traces(1, start=3)[0].values)
    observation, _ = env.reset(seed=0)
    observations = []
    for k in range(30):
        observations.append(observation)
        observation, *_ = env.step(env.shield.approve((1, 0, -1, 2) if k % 4 else (0, 0, 0, 0)))
    seen = {}
    windowed = ("m2_mlp_w8",) + GRAPH_FAMILY
    for model_id in windowed:
        agent = make_agent(model_id)
        captured = []
        agent.actor.register_forward_pre_hook(lambda module, args: captured.append(args[0].numpy().tobytes()))
        params = adapter_params(model_spec(model_id), GRID_BY_ID["H1"], PPOSettings(), 12_000, 0, "0" * 64, "0" * 64, "x")
        controller = RLController(agent, params)
        for k, obs_k in enumerate(observations):
            controller.propose(obs_k, env.config, k)
        seen[model_id] = captured
    assert len(seen["m2_mlp_w8"]) == 29
    assert all(seen[m] == seen["m2_mlp_w8"] for m in windowed)
    buffer = rollout(make_agent("m2_mlp_w8"))
    prepared = {m: prepare_rollout(buffer, make_agent(m), SETTINGS2).windows for m in windowed}
    assert all(prepared[m].numpy().tobytes() == prepared["m2_mlp_w8"].numpy().tobytes() for m in windowed)


def test_at_mod_9_forbidden_inputs_cannot_reach_a_model():
    for model_id in ALL_MODELS:
        agent = make_agent(model_id)
        good = inputs(agent, 2)
        bad_inputs = [good.double(), torch.cat([good, good[..., :1]], dim=-1), good[..., :8], good.unsqueeze(0)]
        for bad in bad_inputs:
            with pytest.raises(ValueError):
                forward(agent, bad)
    # The adapter ignores everything in the observation except node_features.
    env = MicroserviceMeshEnv(traffic_trace=smoke_traces(1, start=6)[0].values)
    observation, _ = env.reset(seed=0)
    observations = []
    for k in range(20):
        observations.append(observation)
        observation, *_ = env.step(env.shield.approve((2, -1, 1, 0)))
    for model_id in ALL_MODELS:
        params = adapter_params(model_spec(model_id), GRID_BY_ID["H1"], PPOSettings(), 12_000, 0, "0" * 64, "0" * 64, "x")
        plain, noisy = RLController(make_agent(model_id), params), RLController(make_agent(model_id), params)
        for k, obs_k in enumerate(observations):
            extra = {"node_features": obs_k["node_features"], "call_multiplicity": np.full((5, 5), 9.0),
                     "step_index": 999, "info": {"reward_components": None}, "time": -1}
            assert plain.propose({"node_features": obs_k["node_features"]}, env.config, k) == noisy.propose(extra, env.config, k)
    # The collector never feeds info to a model: garbage in info changes nothing.
    def garbage_factory(values, config):
        env_ = MicroserviceMeshEnv(traffic_trace=values, config=config)
        original = env_.step

        def step(token):
            obs_, reward, terminated, truncated, info = original(token)
            info = {"fallback_count": info["fallback_count"], "reward_components": {"total_cost": float("nan")},
                    "substeps": {}, "approved_delta": np.full(4, 7), "step_index": -5}
            obs_ = {"node_features": obs_["node_features"], "call_multiplicity": np.full((5, 5), float("nan"))}
            return obs_, reward, terminated, truncated, info

        env_.step = step
        return env_

    for model_id in ("m1_mlp_w1", "m3_gatv2_w8", "m4_gatv2_gru"):
        base = rollout(make_agent(model_id))
        noisy = rollout(make_agent(model_id), env_factory=garbage_factory)
        for field in ("obs", "action_index", "old_log_prob", "old_value", "reward"):
            assert np.array_equal(getattr(base, field), getattr(noisy, field)), (model_id, field)


def test_at_mod_10_graph_family_has_identical_parameters_and_differs_only_in_edges():
    agents = {m: make_agent(m) for m in GRAPH_FAMILY}
    reference = agents["m3_gatv2_w8"]
    for model_id, agent in agents.items():
        names = [(n, tuple(p.shape), p.dtype) for n, p in agent.named_parameters()]
        assert names == [(n, tuple(p.shape), p.dtype) for n, p in reference.named_parameters()]
        for (n1, p1), (n2, p2) in zip(agent.named_parameters(), reference.named_parameters()):
            assert torch.equal(p1, p2), (model_id, n1)
        assert repr(agent.actor) == repr(reference.actor) and repr(agent.critic) == repr(reference.critic)
        buffers, ref_buffers = dict(agent.named_buffers()), dict(reference.named_buffers())
        assert buffers.keys() == ref_buffers.keys()
        for name, buffer in buffers.items():
            same = torch.equal(buffer, ref_buffers[name])
            if name.endswith("edge_mask"):
                assert same == (model_id == "m3_gatv2_w8"), (model_id, name)
            elif name.endswith("edge_attr"):
                # Self-loops drop the call-edge attributes; the 8 added complete edges carry e = [0, 0, 0, 0],
                # which is what Model 3 already stores for those non-edges, so only the mask differs there.
                assert same == (model_id != "m3_gatv2_w8_selfloop"), (model_id, name)
            else:
                assert same, (model_id, name)
        assert set(agent.state_dict()) == {n for n, _ in agent.named_parameters()}  # masks are not state
