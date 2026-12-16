"""Tests for the retraining step. Run with the other check files (same command)."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch

from headroom import fast, finetune, pilot, retrain
from rl import evaluate, seeds as seeds2
from rl.workloads import REGIMES
from rl3 import seeds as seeds3
from rl3 import workloads as workloads3

TINY = retrain.Settings(rounds=2, natural=7, near=4, epochs=1, teacher=pilot.Teacher(4, 0.9, False))


def test_new_seed_blocks_overlap_nothing():
    blocks = [pilot.TRAIN_SEEDS, pilot.DEV_SEEDS, pilot.TEST_SEEDS, retrain.DEV_SEEDS, retrain.CHECK_SEEDS,
              retrain.NEAR_SEEDS]
    taken = [(low, high) for table in (seeds2.RANGES, seeds3.RANGES) for low, high in table.values()]
    for i, block in enumerate(blocks):
        assert all(block.stop <= low or block.start > high for low, high in taken)
        assert all(block.stop <= other.start or other.stop <= block.start for other in blocks[:i])


def test_judging_traces_are_balanced_new_and_in_no_other_set():
    check, dev = retrain.traces("check"), retrain.traces("dev")
    assert (len(check), len(dev)) == (420, 210)
    assert all(sum(trace.name == name for trace in check) == 60 for name in REGIMES)
    hashes = [trace.sha256 for trace in (*check, *dev, *pilot.dev_traces())]
    assert len(set(hashes)) == len(hashes)
    closed = workloads3.closed_sha256() | {trace.sha256 for trace, _ in evaluate.validation_entries()}
    assert not closed & set(hashes)


def test_near_limit_traces_hold_their_peak_just_under_the_database_limit():
    chosen = [retrain.near_seeds(run, 40) for run in (3, 4)]
    assert chosen[0] == retrain.near_seeds(3, 60)[:40]
    assert not {seed for seed, _ in chosen[0]} & {seed for seed, _ in chosen[1]}
    for seed, regime in chosen[0]:
        assert seed in retrain.NEAR_SEEDS
        values = pilot.trace_for(seed, regime).values
        assert 295 < max(values[i:i + 60].mean() for i in range(0, 1741)) < 340
    assert {regime for _, regime in chosen[0]} == set(retrain.NEAR_TYPES)


def test_every_round_has_the_chosen_mix_and_no_trace_repeats():
    plan = [retrain.round_episodes(retrain.Settings(), 3, i) for i in range(retrain.Settings().rounds)]
    seeds = [seed for episodes in plan for seed, _ in episodes]
    assert len(set(seeds)) == len(seeds)
    for episodes in plan:
        near = [seed for seed, _ in episodes if seed in retrain.NEAR_SEEDS]
        assert (len(near), len(episodes) - len(near)) == (retrain.Settings().near, retrain.Settings().natural)
    earlier = {pilot.train_seed(run, e) for run in (0, 1, 2, 10) for e in range(672)}
    earlier |= {finetune.episode_seed(run, i) for run in (0, 1, 2, 11) for i in range(1_540)}
    final = {seed for run in retrain.RUNS for i in range(12)
             for seed, _ in retrain.round_episodes(retrain.Settings(), run, i)}
    assert not earlier & final


def test_an_interrupted_run_continues_to_the_same_network(tmp_path):
    whole, _ = retrain.train(TINY, 12, tmp_path / "whole.pt")

    class Interrupted(Exception):
        pass

    def stop(entry):
        if entry["round"] == 1:
            raise Interrupted

    with pytest.raises(Interrupted):
        retrain.train(TINY, 12, tmp_path / "cut.pt", log=stop)
    resumed, history = retrain.train(TINY, 12, tmp_path / "cut.pt")
    assert pilot.parameters_sha256(resumed) == pilot.parameters_sha256(whole)
    assert [entry["round"] for entry in history] == [0, 1]
    with pytest.raises(ValueError, match="different"):
        retrain.train(dataclasses.replace(TINY, epochs=2), 12, tmp_path / "cut.pt")


def test_rule_tuning_finds_the_best_listed_setting():
    traces = retrain.traces("dev")[:14]
    best = retrain.tune_rule(traces)
    score = retrain.ratios(lambda v: fast.hpa(v, best["targets"], best["tolerance"]), traces).mean()
    assert score == pytest.approx(best["score"], abs=1e-12)
    for target in (0.6, 0.7, 0.75, 0.8, 0.9):
        assert score <= retrain.ratios(lambda v: fast.hpa(v, target), traces).mean() + 1e-12


def test_network_scores_use_the_frozen_simulator():
    agent = pilot.build_agent("m4_gatv2_gru", torch.Generator().manual_seed(0))
    trace = retrain.traces("dev")[3]
    cost, _ = evaluate.episode_cost(pilot.controller(agent, 0), trace, 0)
    expected = np.log(cost / fast.hold(trace.values).cost)
    assert retrain._network_ratio((agent, "dev", 3)) == pytest.approx(expected, rel=1e-9)


def test_judging_needs_every_network_and_the_fixed_rule_and_happens_once(tmp_path):
    with pytest.raises(FileNotFoundError):
        retrain.judge(tmp_path, tmp_path)
    (tmp_path / "check.json").write_text("{}")
    with pytest.raises(FileExistsError):
        retrain.judge(tmp_path, tmp_path)


def test_verdict_needs_two_standard_errors():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.1, 400)
    noise -= noise.mean()
    for shift, clear in ((-0.02, True), (-0.005, False), (0.02, False)):
        result = retrain.compare(noise + shift, np.zeros(400))
        assert result["difference"] == pytest.approx(shift)
        assert result["standard_error"] == pytest.approx(0.1 / 20, rel=0.1)
        assert result["clearly_lower"] is clear
    json.dumps(result)
