# SPEC 04 — Stage 3: Training Fixes for Over-Provisioning and One Confirmatory Test

Topology-Aware Spatio-Temporal Graph RL Autoscaler for Kubernetes Microservices.

Version 1.0.2. **Specification only: no Stage 3 code exists and none
is authorized.** Stage 3 builds on Git tag `stage-1b-frozen` (14 files) and on tag
`stage-2-frozen`, to be created at commit `8404789d0d5414af9adbd8efe251013800f358e0`.
It modifies nothing in either. This document is drafted from the signed Stage 3 plan
(`STAGE3_PLAN_as_drafted.md`, SHA-256
`6a87c73e0814b64116aec97bd38075fa3f0ba21718d73591c5747e158f52d96b`, signed 2026-12-04).
Section 9 is this document's decision register.

Notation and claim marks follow SPEC_03: **[code]** read from frozen source, **[test]**
covered by a frozen test, **[derived]** proved here and checked by the test named,
**[measured]** from a Stage 2 run. Section numbers prefixed `S03-` refer to
`docs/SPEC_03_RL_TRAINING.md` 1.0.5.

---

## 0. Frozen interfaces

Everything in S03-0 holds unchanged: environment, shield, reward, runner, manifests and the
default `SimulatorConfig()`. Stage 3 also relies on these Stage 2 interfaces, read-only:

| Contract | Source |
|---|---|
| `build_agent(model_id, generator, config=None) -> Agent`; actor output layer `Linear(d, 4)` initialized orthogonal with gain 0.01 and **zero bias** | `rl/models.py:28, 99-102, 167-177, 409` [code] |
| M4 and M3-self-loop keep their actor head at `agent.actor.head` (`RecurrentActor`, `GraphActor`) | `rl/models.py:262-275, 333-351` [code] |
| `HOLD_INDEX = 1`, `NUM_CHOICES = 4`, `PPOSettings()`: γ 0.99, λ 0.95, `value_scale` 100, 5 epochs × 4 minibatches, 8 envs × 360 steps | `rl/settings.py:16-41` [code] |
| `collect_rollout(...) -> RolloutBuffer` with `reward [T, E] float64` from `env.step` | `rl/collector.py:63-156` [code] |
| `prepare_rollout`, `ppo_update`, `make_optimizer`, GAE | `rl/ppo.py` [code] |
| `sample`, `greedy`, `joint_log_prob`, `joint_entropy` over 4 choices | `rl/policy.py` [code] |
| `validation_suite()`: the 21 S03-4.2 traces; `heldout_suite()`: the 25 S03-4.3 traces; `guarded_draw`, `reference_from`, `draw_trace` | `rl/workloads.py` [code] |
| `evaluate.validate`, `evaluate.static_costs`, `StaticBaseline` through frozen `run_episode` | `rl/evaluate.py:27-60` [code] |
| `stats.t_quantile`, `t_two_sided_p`, `one_sample_t_interval`, `bootstrap_ci`, `run_status` | `rl/stats.py` [code] |
| RL-32 configurations: `m4_gatv2_gru` H1 (lr 1e-4, c_H 0.001, ε 0.1); `m3_gatv2_w8_selfloop` H4 (lr 1e-4, c_H 0.01, ε 0.2) | S03-7.1, RL-32 |

Stage 3 refuses any config other than the default `SimulatorConfig()`, as Stage 2 does.

---

## 1. Purpose and claims

### 1.1 Stage 2 findings that motivate Stage 3 [measured]

From `results/gate2c/GATE2C_RESULTS_REPORT.md`, canonical suite, selected checkpoints:

- Every learned model's S was above every frozen baseline's (all 18 claim-4 intervals above 0).
- Learned SLO + failure cost (1,554–1,583) is inside the adaptive baselines' range
  (1,573–1,581). Resource cost is 146.7–179.2, against 101.0 (`sim_hpa`) and 103.5
  (`tuned_reactive_threshold`).
- About 75% of `S(M4) − S(sim_hpa)` comes from the constant trace and 14% from the flash
  crowd: the learned models over-provision at low load.
- Shield overrides per episode are 163–356 for learned models, against 107 and 119.

### 1.2 Stage 3 claim

**One confirmatory claim (Section 6.3):** the Stage 3 primary controller's cost relative to
`static` on the sealed suite is no worse than that of both `sim_hpa` and
`tuned_reactive_threshold` by more than 0.05. If, and only if, that holds, a second step
tests whether it is lower than both. Everything else in Stage 3 is descriptive.

The baselines were not tuned on the training distribution and the RL controllers were.
That asymmetry is stated next to every result.

### 1.3 Scope

In scope: models `m4_gatv2_gru` (M4) and `m3_gatv2_w8_selfloop` (M3-self-loop), training
arms F0–F3 (Section 3), screening on the validation suite, final runs, one sealed
evaluation.

Out of scope: real clusters and `kubernetes`; any simulator, reward, config or Stage 2 code
change; new architectures; a hyperparameter search; re-testing `D_msg` or `D_rec`; reusing
the Stage 2 held-out suite as fresh data.

---

## 2. Software layout and the frozen boundary

- All Stage 3 code lives in a new top-level package `rl3/`, with tests in
  `rl3/tests/check_*.py`, run in their own pytest process like `rl/tests`.
- `rl3/` may import public names from `sim/` and `rl/`. It never edits them, never uses a
  private attribute (a name starting with `_`), and neither `sim/` nor `rl/` imports `rl3`.
- `rl3/settings.py` reports `SPEC_VERSION = "1.0.0"`, and a test pins the SHA-256 of
  `docs/SPEC_04_STAGE3.md`.
- Every output goes outside the repository (`rl.train.require_outside_repo`). A clean tree
  is required for every training and evaluation run.
- Dependencies are unchanged: `requirements.txt` plus `requirements-rl.txt`
  (`torch==2.15.0`, CPU only). Torch is configured as S03-6.3 requires (`configure_torch`).
- **Reuse rule.** Stage 2 functions are reused unchanged wherever the arms allow:
  `collect_rollout`, `prepare_rollout`, `ppo_update`, `make_optimizer`, the validation path
  and the checkpoint helpers. `rl3/` adds its own training loop, because `rl.train.train`
  has no hooks for the arms.

---

## 3. Training arms

All arms use `PPOSettings()` unchanged (S03-3.2, terminal horizon, γ 0.99), the RL-32
configuration of their model, and the S03-1.9 final-run budget of 360 PPO iterations, with
validation at iteration 0 and after every 20th iteration. The step-0 hold of S03-2.6 applies
to every arm.

| Arm ID | F1 symmetric choices | F2 endpoint-aligned reward | F3 hold-biased start |
|---|:-:|:-:|:-:|
| `F0` | – | – | – |
| `F1` | ✓ | – | – |
| `F2` | – | ✓ | – |
| `F12` | ✓ | ✓ | – |
| `F123` | ✓ | ✓ | ✓ |

The arm order above is the tie-breaking order (Section 5.3). No other arm exists.

### 3.1 F1, symmetric choices

Each head is a categorical over indices {0, 1, 2}, meaning deltas {−1, 0, +1}. Index 3 (+2)
has probability exactly 0.

- **Implementation (S3-04).** A fixed additive mask `(0, 0, 0, −1e9)` is added to every
  head's logits on every path that produces logits: rollout sampling, the PPO loss,
  validation and held-out evaluation. In float32, `softmax` then gives index 3 a
  probability of exactly 0. `log_softmax` stays finite (about −1e9), the entropy term
  `p·log p` is exactly 0, and the gradient reaching the index-3 output row is exactly 0
  [derived, `AT3-ARM-1`]. Stage 2's 4-choice policy and PPO functions therefore work
  unchanged.
- Entropy is at most `4 ln 3 = 4.394`. The S03-5.5 collapse rule is unchanged.
- The environment, the shield and `convert_proposal` are untouched. Proposals are still 4
  plain `int` in [−1, 2]; +2 simply never occurs.
- **Checkpoints** store the state dict of the unwrapped Stage 2 agent, so
  `build_agent(...).load_state_dict` accepts them. The arm is recorded in the sidecar and the
  mask is re-applied when the checkpoint is loaded. The index-3 output row stays at its
  initial values; it is counted in `parameter_count` and reported as untrainable, as S03-1.8
  does for Model 3-self-loop.

### 3.2 F2, endpoint-aligned training reward

For a training episode on trace w:

$$\tilde r_k = \frac{r_k}{\bar c_w},\qquad \bar c_w = \frac{C_{static,w}}{360},\qquad C_{static,w} = -\sum_{k=0}^{359} r^{static}_k(w)$$

- `C_static,w` is the total cost of frozen `StaticBaseline` on the same trace through frozen
  `run_episode`, with any reset seed, because physics ignores it (S03-0).
- The scaled reward replaces `buffer.reward` after `collect_rollout` returns and before
  `prepare_rollout`. Nothing else in the buffer changes.
- The undiscounted sum of `r̃_k` over the episode is `−360 · C_policy / C_static`: the cost
  ratio, which is the first-order form of `ln(C_policy / C_static)` near 1 [derived]. A
  policy that matches `static` earns about −1 per step on every trace.
- `value_scale` stays 100 (S3-06). A policy that matches `static` has a discounted return
  near −100 at most steps (γ = 0.99), so value targets after dividing by 100 are near −1.
  Stage 2's targets ran from about −0.2 to −11, so 100 remains a reasonable scale.
- **Training only.** Validation, checkpoint selection, every statistic and every manifest
  use the frozen reward. The run log records both the raw and the scaled episode returns.
- **Static cache (S3-07).** `C_static,w` is cached by trace SHA-256 in one JSON file per
  campaign directory, written atomically. A cached entry is reused only if its trace SHA-256
  matches. Every new entry is computed by a fresh replay. The cache refuses any sealed or
  Stage 2 held-out trace SHA-256 (`AT3-SEAL-3`).

### 3.3 F3, hold-biased start

After `build_agent` has initialized every parameter with the run's initialization stream,
set the actor output bias at `HOLD_INDEX` to

$$b = \ln\frac{p_{hold}\,(n-1)}{1-p_{hold}},\qquad p_{hold} = 0.7$$

where n is the number of allowed choices. F3 occurs only together with F1 (n = 3), so
`b = ln(14/3) = 1.540445` (S3-05). The other biases stay 0. This step consumes no random
numbers, so every other parameter equals that arm's F1 initialization for the same seed.
The output weights are small (gain 0.01), so the initial probability of holding is close to
0.7; `AT3-ARM-3` bounds it.

---

## 4. Seeds, workloads and the sealed suite

### 4.1 Seed ranges

All ranges are disjoint from each other and from S03-4.4 [derived, `AT3-SEED-1`].

| Group | Purpose | Range |
|---|---|---|
| (a) | Training seeds, screening (Gate 3B) | 13_000 – 13_999 (used: 13_000, 13_001, 13_002) |
| (a) | Training seeds, final (Gate 3C) | 14_000 – 14_999 (used: 14_000 .. 14_000 + max(N, 10) − 1) |
| (a) | Training seeds, tests and smoke runs | 15_000 – 15_999 |
| (b) | Workload generation, training | 120_000_000 – 139_999_999 |
| (c) | Environment reset, training | 420_000_000 – 439_999_999 |
| (d) | Sealed workload generation | 800_000_000 – 800_000_999 (used: 800_000_000 .. 800_000_027) |
| (d) | Sealed and continuity environment reset | 0 only |
| – | Bootstrap analysis | 600_000_001 |
| – | Power calculation | 610_000_000 |
| – | Workloads in tests and smoke runs | 710_000_000 – 710_499_999 |
| – | Resets in tests and smoke runs | 710_500_000 – 710_999_999 |

Offsets follow S03-4.4. Final: `(s − 14_000)·10_000 + e`. Screening:
`10_000_000 + (s − 13_000)·10_000 + e`. Workload seed = `120_000_000 + offset`, reset seed
= `420_000_000 + offset`, `e < 10_000`. The validation suite is Stage 2's, unchanged:
workload seeds `200_000_000 + i` and reset seeds `500_000_000 + i`.

**Seed schemes (S3-08).** The `rl3` training loop takes a seed scheme. `STAGE3` is the
table above and is used by every Stage 3 run. `STAGE2` reproduces S03-4.4 exactly and is
accepted only for training seeds 12_000–12_999, for the equivalence test `AT3-EQ-1`.

### 4.2 Training distribution

As S03-4.1: episode e has regime `e mod 7`, parameters drawn from the S03-4.1 table with
the same streams, and frozen generators with horizon 1800. Only the seed ranges and the
leakage reference change. For the same training seed, every model and arm sees identical
traces in identical order [`AT3-SEED-2`].

### 4.3 Sealed suite

- 28 traces: trace i has workload seed `800_000_000 + i` and regime `i mod 7`, for
  `i = 0..27`, drawn by `guarded_draw` with the S03-4.1 parameter ranges. That gives 4 traces
  per training family, the canonical suite's family mix.
- The sealed draws are guarded, exactly and near-duplicate (S03-4.1, 10 req/s), against the
  21 validation traces and the 25 Stage 2 held-out traces.
- **Stage 3 training reference.** Exact match against validation, Stage 2 held-out and
  sealed traces; near-duplicate against Stage 2 held-out and sealed traces.
- **Access rule (S3-09).** The sealed traces may be *built* before the test-open commit,
  because the leakage guard needs them. No learned controller, baseline, `CONST-QUOTA`
  reference or `static` replay runs on a sealed trace before the Stage 3 test-open commit.
  After it, the sealed evaluation runs once. A rerun needs written authorization and is
  reported. Tuning is closed at the test-open commit.
- **Known limit.** The sealed suite is in-distribution. A pass shows performance on new
  draws from the training distribution, not generalization.

---

## 5. Gate 3B: screening and selection

### 5.1 Runs

2 models × 5 arms × seeds 13_000–13_002 = **30 runs**, each 360 iterations with 19
validation evaluations. Every run is reported, with status per S03-5.5.

### 5.2 Within-run checkpoint selection

As S03-4.2: the checkpoint with the lowest `S_val` on the 21 validation traces, ties to the
earliest. The last finite checkpoint is reported as a secondary result.

### 5.3 Arm and primary-pair selection (S3-12)

- A run's score is its selected checkpoint's `S_val`.
- **Per model:** the arm with the lowest mean score over its 3 seeds. Ties go to the earlier
  arm in the Section 3 table.
- **Primary pair:** the (model, arm) with the lowest per-model mean. Ties go to M4. The other
  model keeps its own selected arm for the secondary results.

### 5.4 Exit rule (S3-13)

Let `S_val(b)` be each adaptive baseline's validation score on the same 21 traces
(diagnostic D4). Stage 3 continues to Gate 3C only if the primary pair's mean score is below
`min_b S_val(b) + 0.05`. Otherwise Stage 3 stops after Gate 3B: the sealed suite stays
unspent and the findings are reported as exploratory.

### 5.5 Power calculation and N (S3-14)

- `σ_plan = max(SD of the primary pair's three scores, 0.06)`. The floor is Stage 2's seed
  SD on the canonical suite (M4 0.0555, M3-self-loop 0.0609) [measured].
- For each N in {10, 12, 15, 20, 25}, simulate 200,000 replicates of N independent
  `Normal(0, σ_plan)` differences with a generator seeded 610_000_000. Apply the step-1 test
  of Section 6.3 (margin 0.05, one-sided α = 0.025, critical value from `stats.t_quantile`)
  and record the fraction rejected.
- **N** is the smallest N with power ≥ 0.80. If none reaches it, Stage 3 stops before 3C
  unless the principal engineer signs a written change.
- Planning values: σ = 0.06 gives N = 15 (power 0.85); σ = 0.08 gives N = 25 (0.85). The
  power of step 2 (true difference −0.05, margin 0) is reported too.

N and the primary pair are written into the Gate 3B report and fixed before Gate 3C starts.

---

## 6. Gate 3C: final runs, sealed evaluation and analysis

### 6.1 Final runs

- Primary pair: seeds `14_000 .. 14_000 + N − 1`.
- Other model with its selected arm: seeds 14_000 .. 14_009.
- 360 iterations each, selection as in Section 5.2.

### 6.2 Test-open commit and sealed evaluation

The Stage 3 test-open manifest `rl3/test_open_manifest.json` lists:

- every final run's selected and last finite checkpoint, with SHA-256;
- the primary pair, N and the arms;
- the SHA-256 of `rl3/settings.py` and of every `rl3/` module the analysis imports;
- the 28 sealed trace SHA-256 values.

The sealed evaluation refuses to run unless that manifest is committed at `HEAD` with a
clean tree and every listed checkpoint's SHA-256 matches. It writes a ledger entry for every
evaluation.

One evaluation runs these controllers through frozen `run_benchmark_suite` with
environment-reset seed 0:

| Controllers | Traces | Role |
|---|---|---|
| Primary pair, N selected checkpoints | sealed 28 | **primary** |
| Primary pair, N last finite checkpoints | sealed 28 | secondary |
| Other model, 10 selected checkpoints | sealed 28 | secondary |
| `static`, `sim_hpa`, `tuned_reactive_threshold`, `CONST-QUOTA` reference | sealed 28 | reference |
| The 20 Stage 2 primary selected checkpoints of M4 and M3-self-loop (seeds 10_000–10_009) | sealed 28 | secondary, needs explicit authorization (S3-19) |
| All Stage 3 selected checkpoints | Stage 2 held-out 25 | continuity, labelled already-seen traces (S3-20) |

A shield fallback in any episode makes that evaluation invalid (S03-5.4).

### 6.3 Primary analysis (S3-15)

Per primary seed s and baseline b ∈ {`sim_hpa`, `tuned_reactive_threshold`}:

$$S_s = \frac{1}{28}\sum_{w}\ln\frac{C_{s,w}}{C_{static,w}},\qquad d_{s,b} = S_s - S_b$$

with `C = −total_reward` from the manifests. The unit is the training seed; `n = N`, never
seeds × traces.

1. **Step 1, no worse.** For each b: `t_b = (mean d_b − 0.05) / (sd_b / √N)` with `N − 1`
   degrees of freedom, one-sided `p_b = P(T ≤ t_b)`. The step passes if `p_b ≤ 0.025` for
   **both** baselines (intersection-union test, so no multiplicity correction).
2. **Step 2, cheaper.** Tested only if step 1 passes. The same with margin 0.

Equivalently, step 1 passes when the upper limit of each two-sided 95% one-sample
t-interval of `d_b` is below +0.05, and step 2 when it is below 0 [derived, `AT3-ANA-1`].
The overall one-sided error rate is 0.025. The report gives `mean d_b`, its 95% interval,
`t_b`, `p_b` and every per-seed value.

### 6.4 Secondary results (intervals only, no significance language)

- The other model against both baselines: one-sample 95% t-intervals.
- M4 − M3-self-loop on their shared seeds 14_000–14_009: paired 95% t-interval.
- **Fix against no fix:** the primary pair against the same model's Stage 2 selected
  checkpoints on the sealed suite, as a Welch 95% interval (unpaired: training seeds and
  workload sequences differ).
- Percentile bootstrap intervals for each of the above: 10,000 resamples, seed 600_000_001.
- The S03-5.4 metrics per controller, seed and trace; the per-family log-ratio table;
  `CONST-QUOTA` matches.
- Continuity: S on the Stage 2 canonical and GEN suites, labelled already-seen traces.

### 6.5 Guards (S3-17)

Reported for the primary controller's selected checkpoints, and not tested:

| | Guard | Pass if |
|---|---|---|
| G1 | Service quality | the mean over seeds of the per-episode mean SLO + failure weighted cost on the sealed suite ≤ 1.02 × the lower of the two adaptive baselines' means |
| G2 | Shield reliance | the median of `shield_arbitration_override_count` over all N × 28 episodes ≤ 120 |
| G3 | Validity | every episode has `shield_fallback_count` 0 and is valid |
| G4 | No hidden failure | for each of the 7 families, the mean over seeds of the family's mean log ratio is at most 0.10 above the lower of the two baselines' values for that family |

**Stage 4 entry condition:** step 1 passes and G1–G4 all pass. Stage 4 needs its own spec
and authorization.

---

## 7. Gate 3A diagnostics

These run only on training-distribution traces from the test range (710_000_000+) or on the
validation suite, never on a sealed or Stage 2 held-out trace.

| ID | Diagnostic | Traces | Output |
|---|---|---|---|
| D1 | Drift: uniform random policies over 4 and over 3 choices, with action generators from test seeds 15_000–15_004 | 21 test-range traces, 3 per regime | per-step mean cluster occupancy, first step at the 28-pod quota, fraction of steps at the quota, overrides per episode |
| D2 | Reward scale: mean per-step reward of `static` and of a uniform policy, raw and F2-scaled | the same 21 | table per regime |
| D3 | Equivalence: `rl3` F0 under scheme `STAGE2` against `rl.train.train` | seed 12_000, 2 iterations, 2 envs | `AT3-EQ-1` result |
| D4 | Baseline validation scores: `S_val` of `sim_hpa`, `tuned_reactive_threshold` and the `CONST-QUOTA` reference | the 21 validation traces | the exit threshold of Section 5.4 |
| D5 | Static replay cost, cached and uncached | 100 test-range traces | seconds per replay |
| D6 | Throughput of each model × arm, with projections for Gates 3B and 3C at P = 4 | smoke settings | a benchmark report like `AT-E2E-5` |

**D4 checkpoint (S3-23).** Stage 2's selected M4 checkpoints scored `S_val` from −0.33 to
−0.27, and `CONST-QUOTA` scored −0.263 (RL-32) [measured]. The validation suite draws
constant rates from 50 to 400 req/s, while the canonical constant trace is 100 req/s, so the
validation and sealed suites may penalize over-provisioning less than the canonical suite
does. If D4 shows that Stage 2's M4 selections already meet the exit threshold, the Gate 3A
report must say so. You then decide, before Gate 3B, whether the sealed suite still answers
the question you care about.

---

## 8. Acceptance tests and mutation check

Every test runs in `rl3/tests/check_*.py`. None asserts that one model or arm beats another.

**Frozen boundary**

- `AT3-FRZ-1` The 14 Stage 1 files match `stage-1b-frozen`; the frozen suite passes in its
  own process with `torch` never imported.
- `AT3-FRZ-2` Every file under `rl/`, plus `docs/SPEC_03_RL_TRAINING.md` and
  `results/gate2c/`, matches `stage-2-frozen`; the Stage 2 suite passes in its own process.
- `AT3-FRZ-3` `rl3/` uses no private attribute of `sim` or `rl`; `sim/` and `rl/` never
  import `rl3`.
- `AT3-FRZ-4` Every Stage 3 entry point refuses a non-default config.

**Arms**

- `AT3-ARM-1` F1: index 3 is never sampled in 10,000 draws per model, even with the raw
  index-3 logit set above all others; `greedy` never returns 3; its probability is exactly 0;
  entropy is finite and at most `4 ln 3`; after one PPO update the index-3 output row is
  bit-identical to its initial value.
- `AT3-ARM-2` F0 and F2 agents produce logits bit-identical to an unwrapped Stage 2 agent.
- `AT3-ARM-3` F3: the hold bias equals `float32(ln(14/3))`, the other biases are 0, every
  other parameter equals the F1 initialization for the same seed, and the mean initial
  hold probability on 21 test-range traces is in [0.65, 0.75].
- `AT3-ARM-4` F2: `reward_scaled == reward_raw / (C_static/360)` exactly per environment
  column; `C_static` equals a fresh frozen `run_episode` of `StaticBaseline`; cache hits
  equal fresh replays; validation of an F2 checkpoint equals `rl.evaluate.validate` on the
  same weights.
- `AT3-ARM-5` The arm set is exactly {F0, F1, F2, F12, F123}; anything else raises.
- `AT3-ARM-6` An F1 checkpoint loads into `build_agent`, and the reloaded controller
  re-applies the mask.

**Equivalence**

- `AT3-EQ-1` F0 under scheme `STAGE2` reproduces `rl.train.train` for seed 12_000,
  2 iterations and 2 envs: the same parameter SHA-256 at every checkpoint and identical
  validation scores.
- `AT3-EQ-2` A Stage 3 controller's manifests equal frozen `run_episode` output on the same
  weights, apart from the adapter params.

**Seeds and workloads**

- `AT3-SEED-1` The Section 4.1 ranges are disjoint from each other and from S03-4.4;
  training and validation paths refuse sealed seeds.
- `AT3-SEED-2` The same training seed gives the same trace SHA-256 sequence for every model
  and arm.
- `AT3-WRK-1` The sealed suite has 28 traces, regime `i mod 7`, a deterministic SHA-256
  list, and passes the Section 4.3 guard.
- `AT3-WRK-2` Stage 3 training draws are rejected on an exact match with a validation,
  Stage 2 held-out or sealed trace, and on a near-duplicate of a Stage 2 held-out or sealed
  trace of the same generator.

**Sealed access**

- `AT3-SEAL-1` The sealed evaluation refuses without a committed test-open manifest at
  `HEAD` and a clean tree, and on any checkpoint SHA-256 mismatch.
- `AT3-SEAL-2` A second sealed evaluation is refused without a rerun authorization; the
  ledger records every evaluation.
- `AT3-SEAL-3` No other code path runs any controller on a sealed trace; the static cache
  refuses sealed and Stage 2 held-out SHA-256 values.

**Selection and analysis**

- `AT3-SEL-1` Within-run selection: lowest `S_val`, ties earliest.
- `AT3-SEL-2` Arm and primary-pair selection with their tie rules.
- `AT3-SEL-3` The exit rule uses `min_b S_val(b) + 0.05`.
- `AT3-POW-1` The power calculator is deterministic, reproduces the Section 5.5 planning
  values within ±0.01, and applies the N rule.
- `AT3-ANA-1` On synthetic data: step 2 is skipped when step 1 fails; step 1 needs both
  baselines; the one-sided p matches `t_quantile`; the CI form agrees with the p-value form;
  n is the number of seeds.
- `AT3-ANA-2` G1–G4 computed on synthetic manifests match hand-computed values.

**Mutation check.** `rl3/mutation_check.py` must kill at least these mutants:

- the F1 mask is skipped in the PPO loss, or at evaluation;
- the F3 bias is on the wrong index;
- F2 scaling leaks into validation;
- F2 divides by `C_static` instead of `C_static/360`;
- the static cache is keyed by name instead of SHA-256;
- the sealed guard or the test-open check is skipped;
- step 1 accepts either baseline instead of both;
- step 2 runs when step 1 failed;
- the margin sign is flipped;
- n counts seeds × traces;
- selection takes the last checkpoint;
- the exit rule uses max instead of min;
- the power calculation uses a one-sided α of 0.05.

---

## 9. Decision register

| ID | Decision |
|---|---|
| S3-01 | Stage 3 carries only M4 and M3-self-loop, the two lowest Stage 2 canonical endpoints (+0.0883, +0.0898). `D_msg` and `D_rec` are not re-tested |
| S3-02 | Stage 3 code is in `rl3/`. Stage 2 is frozen as tag `stage-2-frozen` at `8404789`; the PR #6 merge, if any, does not move the tag |
| S3-03 | The five arms of Section 3 and no others |
| S3-04 | F1 is a fixed additive logit mask (0, 0, 0, −1e9), so Stage 2's 4-choice functions are reused unchanged |
| S3-05 | F3: `p_hold = 0.7`, bias `ln(14/3)` at `HOLD_INDEX`, set after initialization |
| S3-06 | F2 divides each step's training reward by `C_static,w / 360`; `value_scale` stays 100 |
| S3-07 | `C_static` cache by trace SHA-256, one file per campaign, refusing sealed and held-out traces |
| S3-08 | The Section 4.1 seed ranges and the `STAGE2`/`STAGE3` seed schemes |
| S3-09 | Sealed traces may be built for the leakage guard before test-open; nothing runs on them until after it. This refines the plan, which said the generator refuses to run |
| S3-10 | The Stage 3 training reference of Section 4.3 |
| S3-11 | Screening: full length, 3 seeds, RL-32 configurations, no new search |
| S3-12 | The selection rules of Section 5.3 |
| S3-13 | The exit rule of Section 5.4 |
| S3-14 | The power procedure and N rule of Section 5.5 |
| S3-15 | The fixed-sequence intersection-union test of Section 6.3: margin 0.05, one-sided α 0.025 |
| S3-16 | The secondary results of Section 6.4 |
| S3-17 | Guards G1–G4 and the Stage 4 entry condition |
| S3-18 | Stage 3 adapter: the S03-5.1 keys plus `arm` and `reward_scaling`, `adapter_schema` "3.0.0", `spec_version` "SPEC_04 " followed by this document's version, names `rl3_<model id>_<arm>_s<seed>` with a role suffix for held-out use |
| S3-19 | The 20 Stage 2 checkpoints run on the sealed suite only with explicit authorization, because Stage 2 tuning is closed |
| S3-20 | Continuity runs on the Stage 2 held-out suite happen only inside the sealed evaluation, after the test-open commit |
| S3-21 | Run statuses and the collapse rule are S03-5.5's |
| S3-22 | Results are copied to `results/stage3/` as in Gate 2C; large outputs stay outside the repository |
| S3-23 | The D4 checkpoint of Section 7 |
| S3-24 | Power: each N candidate of Section 5.5, and the step-2 power, uses its own generator seeded 610_000_000, so the power at one N does not depend on which other N were tried |
| S3-25 | The F2 cache of S3-07 is filled by the launcher before any run starts, in one process: for every training seed that has an F2, F12 or F123 run, `iterations × 8` episodes. Runs only read it. An episode it lacks is replayed in memory and never written back |
| S3-26 | Run directories are `rl3_<model id>_<arm>_s<seed>` and checkpoint stems `<model id>_<arm>_s<seed>_itNNNN` |
| S3-27 | The D1 and D2 random policies hold at step 0 (S03-2.6). Each action seed gets one NumPy generator seeded from `training_streams(seed)[1]`, used across the 21 traces in order. Reset seeds are `710_500_000 + e`. D2 uses the 4-choice policy with action seed 15_000 |
| S3-28 | D3 validates on all 21 validation traces; `AT3-EQ-1` in the test suite uses the first 2 |
| S3-29 | G1's "SLO + failure weighted cost" is `weighted_cost_sums["slo_violation"] + weighted_cost_sums["failure_cost"]` per episode, averaged per seed and then over seeds, against 1.02 × the lower of the two baselines' means |
| S3-30 | The continuity groups CANON and GEN of the Stage 2 held-out suite are read from the trace-id prefix |
| S3-31 | The fix-versus-no-fix interval uses the Stage 2 primary-variant selected checkpoints of the primary model only. Its Welch bootstrap resamples each sample on its own |
| S3-32 | The test-open manifest pins the SHA-256 of `rl3/settings.py` and of every `rl3` module that `sealed.py`, `analysis.py` and `final.py` import, directly or indirectly: 14 modules at Gate 3A |
| S3-33 | The F1 mask is applied twice, idempotently: by the checkpoint loader and by `RL3Controller`, which also checks that the agent is masked exactly when the arm is symmetric |
| S3-34 | Screening and final selection recompute each run's selected checkpoint from its validation history and refuse on any mismatch with its summary |
| S3-35 | D6 runs each model and arm in its own process at 2 iterations with the 8 production environments. Its Gate 3C range covers every (primary model, primary arm, other arm), adds the serial F2 precompute and uses the Gate 2C overrun of 1.29 |
| S3-36 | Gate 3A copies its report, the D1–D6 JSON files, the mutation log and the smoke log to `results/stage3/gate3a/`, applying S3-22 |
| S3-37 | Ruling on Gate 3A report item 5.1, 2026-12-04. Before test-open, besides the leakage guard (S3-09) and `AT3-WRK-1`, sealed traces may be generated and hashed, never run, in four places: building the test-open manifest, `AT3-SEAL-1`'s suite check, the `AT3-SEAL-3` refusal tests and the diagnostics refusal test. In the refusal tests a sentinel replaces the runner or the environment. Nothing runs on a sealed trace before test-open |
| S3-38 | Gate 3A results, at commit `c4ea160`. Tests: 1,070 frozen, 110 Stage 2 and 108 Stage 3 passed, with 0 skipped and 0 warnings; the mutation check killed 23 of 23. D3 passed for both models. D4 on the 21 validation traces: `sim_hpa` −0.4275427372720152, `tuned_reactive_threshold` −0.39800591889836406, `CONST-QUOTA` −0.2631164871082077, so the exit threshold of Section 5.4 is −0.3775427372720152. No Stage 2 selected checkpoint is below it (M4 mean −0.2935, best seed −0.3288), so S3-23 is not triggered. D5: 0.2137 s per `static` replay. D6 at P = 4 with the 1.29 overrun: Gate 3B 3.50 h, including 0.66 h of F2 precompute; Gate 3C at N = 15, 2.41–5.90 h |
| S3-39 | **Torch-runtime check before selection.** A read-only script opens each run's `summary.json` and requires `torch_runtime_start == torch_runtime_end == rl.settings.EXPECTED_TORCH_RUNTIME`. It prints one line per run and exits non-zero on any mismatch or if there are not exactly 30 runs. Its log is `torch_runtime_check.log`. |
| S3-40 | **Baseline check against S3-38.** `select-screening` recomputes the baselines and writes `gate3b_selection.json` in the same call. Right after it, `exit_rule.baseline_scores` is compared with S3-38 by exact float equality; the `repr` strings are compared too. Nothing in the file is used before that comparison passes. Its log is `baseline_check.log`. |
| S3-41 | **Report statistics.** The SD of a model and arm is the sample SD (n − 1) of its three selected-checkpoint scores, as for σ_plan. The explained variance of a run is the mean of its logged values over iterations 341–360; models and arms report the mean and sample SD of those over seeds. |
| S3-42 | **Campaign wall time.** The makespan is the launcher command's own wall time, from `time`. A wait for mains power before the command starts is not part of it. A run's wall time is the launcher's `seconds` for its worker process. |
| S3-43 | **Results in the repository.** Applying S3-22, Gate 3B copies `gate3b_selection.json`, `campaign_log.jsonl` and the Gate 3B report to `results/stage3/gate3b/`, byte-identical. Run directories, the F2 cache and the logs stay outside, with their SHA-256 in that report's Section 1. |
| S3-44 | **Descriptive pod-seconds replay after the close of Stage 3.** Authorized 2026-12-05 to fill an evidence gap: Gate 3B recorded only S_val. A script outside `rl3/` replayed the 30 selected checkpoints on the 21 validation traces at commit `8dbba42` through the frozen `run_episode`. It also ran `static`, `sim_hpa`, `tuned_reactive_threshold` and the CONST-QUOTA reference on the same traces. The authorization did not name these four, but they had already run on these traces in D4 and the selection. It reproduced every S_val, per-trace cost and baseline score exactly before reporting pod-seconds and the cost terms. The script, its summary and its note are copied byte-identical to `results/stage3/podseconds/`; the episode rows stay outside the repository. Descriptive only: it changes no Gate 3B decision, uses no sealed trace, runs no test and does not modify `rl3/`. |
| S3-45 | Gate 3B results, at commit `870be2c`; report accepted 2026-12-09. Tests: 1,070 frozen, 110 Stage 2 and 108 Stage 3 passed, with 0 skipped and 0 warnings; the mutation check killed 23 of 23. All 30 screening runs completed 360 iterations with status `completed`, with no incident, restart or resume, and each recorded the expected torch runtime at its start and end. For each seed the 10 runs saw identical trace sequences. Makespan 3.159 h, 0.90 of the approved 3.50 h. Arms (Section 5.3): M4 F0, mean −0.299788882267205; M3-self-loop F123, mean −0.32525680545543745, the primary pair. Exit rule (Section 5.4): the primary mean is not below −0.3775427372720152, so Stage 3 stopped after Gate 3B, the sealed suite was never evaluated and the Gate 3B findings are exploratory. σ_plan 0.06 (the floor) and N = 15 (power 0.85146) were computed and not used. The checkpoints and summaries record "SPEC_04 1.0.1", so from version 1.0.2 on `RL3Controller` refuses them and the launcher treats the runs as incomplete: replaying them or rerunning the selection needs a checkout of `8dbba42`, and the screening launcher must not be run on the Gate 3B campaign directory |
| S3-46 | Step-2 power (Section 5.5) equals step-1 power at every N by construction. With true difference −0.05 and margin 0, the step-2 statistic has the same distribution as the step-1 statistic with true difference 0 and margin 0.05, and S3-24 gives both the same generator. So it adds no information. Section 5.5 is left unchanged because Gate 3C will not run; a later stage that reuses it needs a different step-2 quantity, such as the probability of passing both steps |

S3-24 to S3-38 were added in version 1.0.1, after the Gate 3A audit and before any screening
run. S3-24 to S3-36 record choices the Gate 3A code makes where this document was silent,
S3-37 records the ruling on Gate 3A report item 5.1, and S3-38 records the Gate 3A results.
S3-18 was amended in the same version so that `spec_version` follows this document's
version. None changes a formula, budget, arm, selection rule, exit rule, power rule, guard or
acceptance test.

S3-39 to S3-46 were added in version 1.0.2, after the Gate 3B audit. S3-39 to S3-43 record
choices the Gate 3B work made where this document was silent, S3-44 records a descriptive
replay authorized after Gate 3B, S3-45 records the Gate 3B results, and S3-46 records a
finding about the step-2 power of Section 5.5. None changes a formula, budget, arm,
selection rule, exit rule, power rule, guard or acceptance test. Stage 3 stopped after
Gate 3B: Gate 3C did not run, and the sealed suite was never evaluated.

### 9.1 Open trade-offs for audit

1. **F2 and the critic.** The critic must learn trace-dependent return scales from observed
   load. If its explained variance falls far below the F0 runs', Gate 3B reports it.
2. **F1 and fast spikes.** Scale-up is at most +1 per decision. Flash crowd and step jump are
   where this could cost; G4 watches them.
3. **Validation reused.** Stage 2 already selected on the same 21 traces. Selecting arms on
   them too makes validation scores optimistic, but it cannot touch the sealed test.
4. **In-distribution sealed suite.** See the known limit in Section 4.3 and the D4 checkpoint.
5. **Stage 2 training traces are not guarded against the sealed suite.** This affects only
   the fix-versus-no-fix secondary interval.
6. **Untuned baselines.** As in Stage 2, the baselines were not tuned on the training
   distribution.

---

## 10. Gates and budget

| Gate | Content | Requires |
|---|---|---|
| 3A | `rl3/`, tests, mutation check, diagnostics D1–D6, smoke runs, Stage 2 tag | sign-off of this spec and a Gate 3A authorization |
| 3B | 30 screening runs, selection, exit rule, N | authorization after the 3A audit, including approval of the D6 projection |
| 3C | final runs, test-open commit, one sealed evaluation, analysis, report | authorization after the 3B audit; a separate go-ahead for the test-open commit and the sealed evaluation |

Passing a gate's tests does not authorize the next gate.

Stage 3 stopped after Gate 3B under Section 5.4 (S3-45). Gate 3C did not run.

**Planning estimate, before D6** [measured in Gate 2C]: a 360-iteration run took 18–25
minutes on the M2 at one thread. At P = 4, with the 1.29 overrun factor used for Gate 2C,
Gate 3B takes about 3.5–4.5 h of wall time and Gate 3C about 3 h (N = 15) to 4.5 h
(N = 25), plus F2's static replays, which D5 measures. The sealed and continuity evaluation is about 2,500 episodes,
under 1 h.
