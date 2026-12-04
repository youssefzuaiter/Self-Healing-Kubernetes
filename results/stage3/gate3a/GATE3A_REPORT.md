# Gate 3A report

SPEC_04 `1.0.0`, branch `stage-3`, code commit `c4ea160`, written 2026-12-04.
Gate 3A covers code, tests and diagnostics only. No screening run, final run or sealed
evaluation took place. This report is for audit. It does not authorize Gate 3B.

## Summary

- The frozen suite (1,070 tests), the Stage 2 suite (110) and the Stage 3 suite (108)
  passed in separate processes, with 0 failed, 0 skipped, 0 xfailed and 0 warnings.
  `torch` was never imported by the frozen suite.
- The Stage 3 mutation check caught all 23 required mutants.
- D3: with no fix and scheme `STAGE2`, `rl3` reproduces Stage 2 training exactly for both
  models: the same parameters and the same validation scores at every checkpoint.
- D4: the exit threshold is **−0.3775**. **No** Stage 2 selected checkpoint is below it.
  The M4 mean is −0.2935, so the S3-23 condition is not triggered.
- D6: at P = 4 with the 1.29 overrun, Gate 3B projects to **3.5 h** and Gate 3C at N = 15 to
  **2.4–5.9 h**. The upper end of the 3C range comes mostly from the serial F2 precompute.
- **One deviation to rule on:** sealed-suite traces were generated, never run, in four
  test sites beyond the leakage guard and AT3-WRK-1. Item 5.1 has the details.

## 1. Files and SHA-256

### Commit `c4ea160`: code and specification (28 files, 4,514 lines)

| SHA-256 | File |
|---|---|
| `a0728f0b41aa414619f5c3a3b7cebb5b442c0c377861c1f59813e389ecf8ba53` | `docs/SPEC_04_STAGE3.md` |
| `465863e155d467783e5b5ba2ebb756e5ef751ae68775e297d047e99d31029381` | `rl3/__init__.py` |
| `d1f672dcbce8814bcbe87d24ae894fa48c6b33e84b70109104a3e7431794f1dc` | `rl3/analysis.py` |
| `d6a6ac7c3413e8bb54588109362ff22fa470994de8b7c5a7303f1ec8ae76ce1b` | `rl3/arms.py` |
| `13a19aebd716de26c348521ff33331a8873de4cfc114f21706b6646948e52065` | `rl3/checkpoint.py` |
| `90b23af5df4e3f81929f19a1df16e392b048b2d1041c06e21fd384512a613212` | `rl3/controllers.py` |
| `2878d413f8bdf4552c27acbdf7485b0905175ac416de4444be3bf779e618f970` | `rl3/diagnostics.py` |
| `a05d43dfe0bc0a22a92b6df815193e269b81366bd1d639452911a92e0eda68bb` | `rl3/final.py` |
| `aa9f0095c6e0a93ffaa6e02fc078f8369f3f5e4d1aeb39d38e437a74ede7ffdf` | `rl3/launcher.py` |
| `558c198b7dd211eecfd7b80de2f1976ee2616e8d00de002d57bfddea626677e0` | `rl3/mutation_check.py` |
| `57bb6ad7ae74aaf98d3fbee73033b2d91d285e4b1bf8a9f518c4293e8a201a2c` | `rl3/power.py` |
| `800569ab24bfb1451d4385712d09e70870a784984df45eae728439890c6cfc2d` | `rl3/reward.py` |
| `31600a88654ecae5722c3e522381a9db584f2ca2288fc1fe2f4ec484b7fee93e` | `rl3/sealed.py` |
| `ce0e9eb3ad80f5357ee9c7fb59f7411c4582f30603a9311ab54b0575c5803e2a` | `rl3/seeds.py` |
| `4b2fa084aa9ba12149a36c209e8bf64a751586f6cd0f4a51e4e2eccb13671688` | `rl3/selection.py` |
| `90bb8f030cc6baffe5ece86c810e17987ff3e2c91ef8dc9438d048d97bef797e` | `rl3/settings.py` |
| `9b87bf1678f58e43d527146036ef70ec17bb0f49379d69268175ec6e256d072c` | `rl3/train.py` |
| `c95efc4d8ae6510c3cc940908db36437032722294cc04e917aecb1d7939b1adf` | `rl3/workloads.py` |
| `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | `rl3/tests/__init__.py` (empty) |
| `b7afa1b8730a17cfb89210e77429aacb56bbc9a5dd294a1dc3bb835c912049f0` | `rl3/tests/check_arms.py` |
| `4f5144add3e74c3a2b1183b3ac6e22a41bc8fc0e7fd48407a73d13c476dff04c` | `rl3/tests/check_diagnostics.py` |
| `2866ce32e5c50f2260f329802bb510e494fca3f7fe0610fffcfcd13ebb06abf6` | `rl3/tests/check_frozen3.py` |
| `8a56bc4ab08acb02d0c97ca85e90220b49ff7c657a16316083c0f22ba4835064` | `rl3/tests/check_launcher.py` |
| `c66f2e7571b7a058324ecdd63ef3973a5e85d4aefaafeee84760bef2a8428025` | `rl3/tests/check_sealed.py` |
| `5e37aa1b5b774a05f36c1cae5e4afb7ef73b74a9dfb2ab59d1bcae78f14999a5` | `rl3/tests/check_seeds_workloads.py` |
| `07f44cc95d2100f75329076fdf12c36fd99b888b72838e91f49839d3447192d0` | `rl3/tests/check_selection_analysis.py` |
| `69d40031181c3a7c6b215c7f634bcd6d58fa1f8a7822e88582a6e9bf54dd85f3` | `rl3/tests/check_train.py` |
| `9875ede79a0073840137a0e8e817d2060ce0dfc428e84ac77e6f84b78bad6030` | `rl3/tests/helpers.py` |

### The docs-and-results commit (this report's commit)

| SHA-256 | File |
|---|---|
| `3c9e987ef99da094e3e38b19963cd531a29993bd4e3766f07c2882dc0544fe4b` | `README.md` |
| `7b9fadfb28c0c4e99ad2199b9de9f8ef78fb4ce20e48fc1c6d52bf673bdce27f` | `CHANGELOG.md` |
| `f1888e94494f5e09d7a82ebf520f2a245f711ec6f3821fe29a6d5cd9357e1242` | `CONTRIBUTING.md` |
| `a2f78462d8f4a1bc2682acc1572fa1430841144782865433934b1c668e2938dc` | `results/stage3/gate3a/d1.json` |
| `4b75e4d0c684ab465827ee4f2d2d4a99e13e4fcdede006518dbf100cd6686a2d` | `results/stage3/gate3a/d2.json` |
| `f27f4c9c7fbc4e422f4e16a55477af3d4be3ded70788600be29e8c83b89d9b9f` | `results/stage3/gate3a/d3.json` |
| `f763228d46776ca7b2c8068c02e28ed0ba96445ed0309c0a3539fc6ac392d892` | `results/stage3/gate3a/d4.json` |
| `c5c1b5f261b1feb030c2337228e309ea4ec90c93156b639589d551ff9b0883fa` | `results/stage3/gate3a/d5.json` |
| `77d5e9b844bae8579d2001c1727de56977907bd99988eac1ea2e5830b08a229f` | `results/stage3/gate3a/d6_report.json` |
| `f27c62062a8fbcb2dcd11f39fe34c4eb4670a9b2c2752483e81dec0567dcaad5` | `results/stage3/gate3a/mutation_check.log` |
| `9557f6e62fa967d52b17f849e63f3790e2e8c07f850d585f0bfec9adf19cbe7e` | `results/stage3/gate3a/smoke.log` |

`results/stage3/gate3a/` follows S3-22. The suite logs, the D3 checkpoints, the D5 cache
file and the D6 and smoke run directories stay in
`~/rl_autoscaler_artifacts/stage3/gate3a/`.

**Frozen boundary.** `git diff --name-only stage-2-frozen c4ea160` lists only
`docs/SPEC_04_STAGE3.md` and `rl3/`. No file changed under `CLAUDE.md`,
`docs/DECISIONS.md`, `docs/SPEC_01*`, `docs/SPEC_02*`, `docs/SPEC_03*`, `sim/`, `tests/`,
`tools/`, `rl/`, `results/gate2c/` or `.github/`. AT3-FRZ-1 and AT3-FRZ-2 also compare those
bytes against the tag.

**Tag.** `stage-2-frozen` is an annotated tag at `8404789d0d5414af9adbd8efe251013800f358e0`.
It exists only locally: `git ls-remote origin` shows neither the tag nor `stage-3`.

## 2. Test suites and mutation check

All three suites ran on the final code, each in its own process, with the venv Python
(torch 2.15.0, Python 3.13.0). The logs are in `~/rl_autoscaler_artifacts/stage3/gate3a/`.

| Suite | Command | Exit | Result | Skipped / xfail / warnings |
|---|---|---|---|---|
| Frozen | `python -B -m pytest -v -p no:cacheprovider`, wrapped to report `TORCH_IMPORTED` | 0 | 1070 passed in 18.7 s; `TORCH_IMPORTED False` | 0 / 0 / 0 |
| Stage 2 | `python -B -m pytest -v -p no:cacheprovider -o python_files='check_*.py' rl/tests` | 0 | 110 passed in 300.1 s | 0 / 0 / 0 |
| Stage 3 | `python -B -m pytest -v -p no:cacheprovider -o python_files='check_*.py' rl3/tests` | 0 | 108 passed in 455.5 s | 0 / 0 / 0 |

The three ran at the same time, so their times are longer than they would be alone. The
Stage 3 tests by file: `check_arms` 18, `check_train` 20, `check_launcher` 22,
`check_selection_analysis` 18, `check_sealed` 12, `check_seeds_workloads` 7,
`check_diagnostics` 7, `check_frozen3` 4.

**Mutation check.** `python -B rl3/mutation_check.py` exited 0 in 12 min 50 s. The
baseline suite passed in 151 s, then every mutant was killed:

| Area | Mutant | Killed by |
|---|---|---|
| arms | F1 mask skipped in the PPO loss | `test_at3_arm_1_f1_ppo_update_leaves_the_plus_two_output_row_bit_identical` |
| arms | F1 mask not applied by the evaluation controller | `test_at3_arm_6_f1_checkpoint_loads_in_stage2_and_the_stage3_controller_reapplies_the_mask` |
| arms | F3 bias on the wrong index | `test_at3_arm_3_f3_sets_only_the_hold_bias_and_starts_near_seventy_percent_hold` |
| arms | F3 bias re-applied when a checkpoint loads | `test_loading_a_trained_f123_checkpoint_keeps_its_trained_hold_bias` |
| reward | F2 scaling leaks into validation | `test_f2_validation_scores_equal_stage2_validation_of_the_same_weights` |
| reward | F2 divides by C_static, not C_static/360 | `test_at3_arm_4_f2_divides_each_column_by_its_static_cost_per_step` |
| reward | static cache keyed by trace name | `test_at3_arm_4_static_cache_never_trusts_an_entry_under_another_sha` |
| sealed | sealed guard skipped | `test_at3_eq_2_evaluation_manifests_equal_frozen_run_episode_output` |
| sealed | test-open commit check skipped | `test_at3_seal_1_the_test_open_checks_refuse_every_unsafe_state` |
| sealed | checkpoint SHA-256 not verified | `test_at3_seal_1_checkpoints_load_only_when_their_sha256_matches` |
| sealed | rerun allowed without authorization | `test_at3_seal_2_a_second_evaluation_needs_a_rerun_authorization_and_the_ledger_records_each` |
| analysis | step 1 accepts either baseline | `test_at3_ana_1_step_one_is_no_worse_by_0_05_and_needs_both_baselines` |
| analysis | step 2 runs when step 1 failed | `test_at3_ana_1_step_two_runs_only_after_step_one_passes` |
| analysis | margin sign flipped | `test_at3_ana_1_step_one_is_no_worse_by_0_05_and_needs_both_baselines` |
| analysis | n counts seeds × traces | `test_at3_ana_1_step_one_is_no_worse_by_0_05_and_needs_both_baselines` |
| analysis | G4 against the worse baseline | `test_at3_ana_2_guards_match_hand_computed_values` |
| selection | selection takes the last checkpoint | `test_final_selection_records_roles_once_and_refuses_an_incomplete_campaign` |
| selection | exit rule uses max instead of min | `test_screening_selection_records_pair_exit_rule_and_power` |
| selection | arm ties go to the later arm | `test_at3_sel_2_arm_ties_go_to_the_earlier_arm_and_pair_ties_go_to_m4` |
| selection | pair ties go to M3-self-loop | `test_at3_sel_2_arm_ties_go_to_the_earlier_arm_and_pair_ties_go_to_m4` |
| power | one-sided α 0.05 | `test_screening_selection_records_pair_exit_rule_and_power` |
| launcher | run checkpoints not verified | `test_resume_skips_complete_runs_and_moves_incomplete_ones_aside` |
| launcher | a summary from another arm accepted | `test_a_summary_from_another_arm_scheme_or_spec_is_incomplete` |

Required: 23/23 killed. Two edits are documented as equivalent and are not required:

- Removing `prepare_agent` from `rl3/checkpoint.py`. `RL3Controller` re-applies the mask
  itself, so removing either layer alone leaves every controller masked.
- Removing `require_open_trace` from `StaticCostCache.cost`. `static_cost` checks the same
  guard before every replay.

As authorized, the Stage 1 and Stage 2 mutation checks were not rerun.

## 3. Diagnostics D1–D6

Everything ran from the clean commit `c4ea160`; every JSON records it as `git_commit`. The
machine was an Apple M2 (8 GB) on CPU only, with 1 thread, 1 interop thread, deterministic
algorithms, no MPS and no `torch.compile`. D6 recorded the runtime of every run at its start
and end, and both matched the expected one. Traces used: test-range training traces
(STAGE3, seed 15_000, workload seeds 710_000_000+) and the 21 validation traces. No sealed
or Stage 2 held-out trace was run. D1–D5 took 2 min 53 s, D6 3 min 26 s and the smoke runs
23 s.

### D1: drift of uniform random policies

There were 21 test-range traces, 3 per regime, and action generators from seeds
15_000–15_004, giving 105 episodes per policy. Step 0 holds (S03-2.6). The quota is 28 pods.

| Policy | Episodes reaching the quota | First step at the quota (median / mean) | Fraction of steps at the quota | Overrides per episode (mean / median) |
|---|---|---|---|---|
| Uniform over 4 choices (−1, 0, +1, +2) | 105 / 105 | 7 / 7.4 | 0.606 | 341.8 / 341 |
| Uniform over 3 choices (−1, 0, +1), F1's set | 105 / 105 | 16 / 17.2 | 0.429 | 304.6 / 307 |

Mean cluster occupancy is 9.0 at step 0. By step 30 it is 27.5 with 4 choices and 27.1
with 3, and it stays there to step 359. The per-regime values are close together:
fraction at the quota 0.594–0.613 with 4 choices and 0.417–0.439 with 3.

**Reading.** Removing +2 slows the drift and cuts the time at the quota by 29%, but a
symmetric random walk still reaches the quota in every episode. Replicas cannot fall below
their floor, which pushes the walk upward. F1 removes the +2 bias, not the floor. Whether
learned policies drift is what Gate 3B measures.

### D2: reward scale, raw and F2-scaled

These are mean per-step rewards on the same 21 traces. The uniform policy is the 4-choice
one with action seed 15_000. Scaled means each step's reward divided by `static`'s mean cost
per step on that trace, so `static`'s scaled reward is exactly −1.

| Regime | `static` raw | uniform raw | uniform scaled |
|---|---|---|---|
| burst_and_drop | −2.818 | −3.413 | −1.214 |
| constant | −3.426 | −1.410 | −4.415 |
| db_bottleneck | −4.370 | −4.613 | −1.057 |
| flash_crowd | −1.842 | −2.310 | −1.278 |
| gradual_ramp | −11.163 | −8.577 | −0.760 |
| seeded_bursty_poisson | −10.158 | −8.422 | −0.854 |
| step_jump | −7.639 | −5.567 | −0.618 |

**Reading.** `static`'s episode cost ranges from 57.9 to 4,527.6 across the 21 traces, a
78-fold spread. In the constant regime, two low-rate traces cost `static` 57.9, and there
the uniform policy's scaled reward per step is −8.2 and −4.8. On the high-rate constant
trace (3,584.3) it is −0.21. This is what F2 is designed to do: over-provisioning on cheap
traces now dominates the training signal. It also means F2's returns are spread across
traces by more than an order of magnitude, which is open trade-off 9.1-1 (the critic).

### D3: AT3-EQ-1 on the full validation suite

`rl3` F0 under scheme `STAGE2` was compared with `rl.train.train`, both at seed 12_000, 2
iterations, 2 environments and evaluation every iteration, on all 21 validation traces.

| Model | Checkpoints | Parameters identical | Validation scores identical | `S_val` at iterations 0, 1, 2 |
|---|---|---|---|---|
| M3-self-loop | 3 | yes | yes | 0.6118, 0.6544, 0.4119 |
| M4 | 3 | yes | yes | 0.5989, −0.2635, −0.2556 |

**D3 passes.**

### D4: baseline validation scores and the exit threshold

All scores are `S_val` on the 21 validation traces, where lower is better.

| Controller | `S_val` |
|---|---|
| `sim_hpa` | **−0.4275** |
| `tuned_reactive_threshold` | −0.3980 |
| `CONST-QUOTA` reference | −0.2631 |
| **Exit threshold** (the better baseline + 0.05, Section 5.4) | **−0.3775** |

The S3-23 checkpoint uses the Stage 2 selected checkpoints. Their recorded scores come
from `results/gate2c/gate2c_selection.json`, the primary variant, 10 seeds per model. They
were read only: no Stage 2 checkpoint was loaded or re-evaluated.

| Model | Min | Mean | Max | Seeds below the threshold |
|---|---|---|---|---|
| M4 | −0.3288 | −0.2935 | −0.2663 | 0 / 10 |
| M3-self-loop | −0.3454 | −0.3038 | −0.2641 | 0 / 10 |

**Finding: Stage 2's M4 selections do not already meet the exit threshold.** Their best seed
is 0.049 above it and their mean 0.084 above it. The condition in Section 7 is not
triggered, and no decision about the sealed suite is needed before Gate 3B on this ground.
To pass the exit rule, a Stage 3 arm must improve M4's validation score by about 0.08 on
average over the 3 screening seeds.

### D5: static replay cost

On 100 test-range traces, uncached replays took 21.37 s, or **0.2137 s per replay**.
Reading them back from the cache file took 0.26 ms in all (2.6 µs per lookup). The cached
and fresh costs were identical, and the cache computed 100 and then 0.

### D6: throughput and projections

Each model and arm ran in its own process, one after another, at 2 iterations with the
production 8 environments and seed 15_000. All runs completed with finite losses and an
unchanged torch runtime. D6 passes.

| Run | Process s | Training s | Of which F2 replays s | Validation s | Peak RSS MiB | `S_val` at iteration 0 | Projected min per 360-iteration run (×1.29) |
|---|---|---|---|---|---|---|---|
| M4 F0 | 18.4 | 4.91 | – | 6.94 | 300 | +0.0243 | 22.0 |
| M4 F1 | 18.1 | 4.72 | – | 6.74 | 284 | +0.0195 | 21.2 |
| M4 F2 | 22.0 | 8.69 | 3.58 | 6.81 | 274 | +0.0243 | 22.7 |
| M4 F12 | 23.8 | 9.12 | 3.75 | 7.17 | 239 | +0.0195 | 23.9 |
| M4 F123 | 22.8 | 8.70 | 3.59 | 7.31 | 272 | 0.0000 | 22.9 |
| M3-self-loop F0 | 17.7 | 4.54 | – | 6.69 | 322 | −0.2562 | 20.4 |
| M3-self-loop F1 | 17.9 | 4.69 | – | 6.61 | 277 | +0.6937 | 21.0 |
| M3-self-loop F2 | 20.7 | 7.89 | 3.50 | 6.47 | 359 | −0.2562 | 19.7 |
| M3-self-loop F12 | 21.2 | 8.08 | 3.54 | 6.73 | 311 | +0.6937 | 20.5 |
| M3-self-loop F123 | 20.9 | 7.97 | 3.52 | 6.63 | 346 | 0.0000 | 20.1 |

The highest peak RSS was 359 MiB. The projections remove the F2 replays from each run,
because the campaign cache supplies them, and add the precompute separately. The projected
19.7–23.9 min per run matches the 18–25 min measured in Gate 2C.

The pairs check out. F0 and F2 score the same at iteration 0, as do F1 and F12, because F2
never touches validation. Both F123 runs score exactly 0.0000. Under argmax evaluation the
hold bias, 1.54, outweighs the untrained logits, so every F123 run's iteration-0 checkpoint
behaves exactly like `static`.

**Projections at P = 4, longest runs first:**

| Gate | Runs | Overrun 1.0 | Overrun 1.29 |
|---|---|---|---|
| 3B (2 models × 5 arms × 3 seeds) | 30 | 2.72 h, including 0.51 h precompute; serial 8.3 h | **3.50 h**, including 0.66 h precompute; serial 10.7 h |
| 3C, N = 10 | 20 | 1.35–3.18 h | 1.74–4.10 h |
| 3C, N = 12 | 22 | 1.60–3.79 h | 2.07–4.89 h |
| 3C, N = 15 | 25 | 1.87–4.58 h | **2.41–5.90 h** |
| 3C, N = 20 | 30 | 2.13–5.78 h | 2.75–7.45 h |
| 3C, N = 25 | 35 | 2.41–6.94 h | 3.10–8.95 h |

Each 3C range covers every combination of primary model, primary arm and other arm. The
low end has no F2 arm. The high end includes the F2 precompute, which runs serially in one
process: 0.22 h per seed at ×1.29, so 3.31 h for 15 seeds. Section 10 of SPEC_04 estimated
3.5–4.5 h for 3B and about 3 h (N = 15) to 4.5 h (N = 25) for 3C, plus F2's replays. D6
puts 3B at the low end of that estimate. In 3C, F2's replays are the largest single cost.
The sealed and continuity evaluation, under 1 h, is not included.

### Smoke runs

`python -B -m rl3.train smoke` ran every model and arm for 2 iterations on 2 environments
at seed 15_000. All 10 runs completed with 40 Adam updates each, in 22.7 s in total.
`results/stage3/gate3a/smoke.log` lists each run's final parameter SHA-256.

## 4. D6 projections to approve for Gate 3B

At P = 4 with the 1.29 overrun:

- **Gate 3B:** 3.50 h makespan for 30 runs, including the 0.66 h F2 precompute.
- **Gate 3C:** 2.41–5.90 h at N = 15 and 3.10–8.95 h at N = 25. Add up to 1 h for the
  sealed and continuity evaluation.

## 5. Choices SPEC_04 did not make, proposed for the decision register

These are proposed as S3-24 to S3-36. Each was implemented as described and is covered by
the tests named in Section 8 of SPEC_04 or by the extra tests listed.

| Proposed ID | Choice |
|---|---|
| S3-24 | **Power generator.** Each N candidate, and step 2, uses a fresh generator seeded 610_000_000. The power for one N does not depend on which other N values were tried. |
| S3-25 | **F2 cache.** Before any run starts, the launcher fills one campaign cache for every seed that has an F2-family run: `iterations × 8` episodes per seed, keyed by trace SHA-256. Runs only read it, and a missing entry is replayed in memory and never written back. |
| S3-26 | **Names.** Run directories are `rl3_<model>_<arm>_s<seed>`; checkpoint stems are `<model>_<arm>_s<seed>_itNNNN`. |
| S3-27 | **D1/D2 random policies.** Step 0 holds (S03-2.6). There is one numpy generator per action seed, seeded from `training_streams(seed)[1]` and used across the 21 traces in order. Reset seeds are `710_500_000 + e`. D2 uses the 4-choice policy with action seed 15_000. |
| S3-28 | **D3 scope.** D3 validates on all 21 validation traces. AT3-EQ-1 in the suite uses 2, for speed. |
| S3-29 | **G1.** "SLO + failure weighted cost" is `weighted_cost_sums["slo_violation"] + weighted_cost_sums["failure_cost"]`, averaged per seed, then over seeds. It is compared with 1.02 × the lower of the two baselines' means. |
| S3-30 | **Continuity groups.** The Stage 2 held-out traces split into CANON and GEN by trace-id prefix. |
| S3-31 | **Fix versus no fix.** The Stage 2 sample is the primary variant's selected checkpoints of the primary model only. The Welch bootstrap resamples each sample on its own. |
| S3-32 | **Analysis-code pin.** The test-open manifest pins the SHA-256 of the transitive `rl3` imports of `sealed.py`, `analysis.py` and `final.py`, plus `settings.py`: 14 modules. |
| S3-33 | **Mask in two layers.** The checkpoint loader and `RL3Controller` both apply the F1 mask, and the apply is idempotent. The controller also checks `is_masked == symmetric`. |
| S3-34 | **Selection recomputed.** At screening and final selection, each run's selected checkpoint is recomputed from its validation history and compared with its summary. A mismatch refuses. |
| S3-35 | **D6 method.** D6 runs each model and arm in its own process at 2 iterations with the production 8 environments, so the projections reflect real runs; the smoke run uses 2. The 3C range covers every combination of primary model, primary arm and other arm, as a min–max range, adds the serial F2 precompute and uses the Gate 2C overrun of 1.29. |
| S3-36 | **Results in the repository.** Gate 3A copies the D1–D6 JSON files, the mutation log, the smoke log and this report to `results/stage3/gate3a/`, applying S3-22. Large outputs stay outside the repository. |

### 5.1 Deviation to rule on: sealed traces generated outside the two named uses

The authorization says sealed traces "may be built only as the leakage-guard reference and
in AT3-WRK-1". The code also generates the 28 sealed traces, without running anything on
them, in these places:

1. **Building the test-open manifest** (`final.test_open_manifest`) and its test. The
   manifest records each sealed trace's id, SHA-256 and regime, as Section 6 requires.
2. **AT3-SEAL-1's check** (`sealed.require_test_open`). It regenerates the suite to compare
   it with the manifest. In the tests this runs on temporary git repositories.
3. **AT3-SEAL-3 refusal tests** (`check_sealed.py`). Sealed and held-out entries are handed
   to every runner to show that each one refuses. The runners are replaced by sentinels
   that raise if reached.
4. **The diagnostics refusal test** (`check_diagnostics.py`). `diagnostics.episode` gets the
   first sealed trace and must refuse. `MicroserviceMeshEnv` is replaced by a sentinel, so
   a broken guard still runs nothing.

In every case the traces are generated from their seeds in memory and hashed. No
environment step, controller, baseline, CONST-QUOTA reference or static replay ran on any
sealed or Stage 2 held-out trace. The guards refuse before any environment is created, and the
sentinels prove it. Uses 1 and 2 are needed by Section 6 and AT3-SEAL-1. Uses 3 and 4 are
how the refusals are tested. If you want the literal wording kept, uses 3 and 4 can be
rewritten to use synthetic traces that carry a sealed SHA-256, but use 1 cannot work
without the real suite.

## 6. Known limitations

1. **Projections extrapolate from 2 iterations.** The 1.29 overrun from Gate 2C is the only
   correction. The 3C range also depends on which arms 3B selects.
2. **The F2 precompute is serial.** It is 0.66 h of Gate 3B and up to 3.31 h of Gate 3C at
   N = 15. Splitting it over 4 processes would save about three quarters of that, but it
   would need a code change and a new audit. I have not made one.
3. **Memory.** Free RAM was 1.84 GB during D6. Four runs of up to 359 MiB each fit, but
   with little to spare: close other apps during Gate 3B.
4. **F2's spread of scales (D2).** The 78-fold range of `static` costs makes F2's returns
   very uneven across traces. Gate 3B reports the critic's explained variance (open
   trade-off 9.1-1).
5. **F1 does not stop drift on its own (D1).** It removes the +2 bias. The replica floor
   still pushes a random walk to the quota.
6. **F123 starts as `static`.** Its iteration-0 checkpoint scores exactly 0.0. If training
   never beats `static`, selection keeps a checkpoint that behaves like `static`. Its score
   is far above the exit threshold, so it cannot pass the exit rule by accident.
7. **Validation reuse** (open trade-off 9.1-3) and the **in-distribution sealed suite**
   (9.1-4, D4) stand as the spec describes them.
8. **The mutation check is targeted.** It has 23 mutants plus 2 documented equivalent edits.
   It is not a coverage measure.
9. **Smoke runs show the pipeline works, not that it learns.** They run 2 iterations on 2
   environments.
10. **The Stage 3 suite is slow** (about 7.5 min) because AT3-FRZ-1 and AT3-FRZ-2 rerun the
    frozen and Stage 2 suites in their own processes.

## 7. Scope confirmation

- No screening or final run took place. No training seed in 13_000–14_999 was used. Every
  run had at most 2 iterations; the seeds were 15_000 for smoke, D1, D2, D5 and D6, and
  12_000 for D3 (scheme `STAGE2`, as Section 7 specifies).
- No controller, baseline, CONST-QUOTA reference or static replay ran on a sealed or Stage 2
  held-out trace. Generation of sealed traces is disclosed in 5.1.
- No Stage 2 checkpoint was loaded. D4 read the recorded Stage 2 scores only.
- No change was made to the 14 frozen files, `rl/`, SPEC_03, `results/gate2c/`, CLAUDE.md or
  the CI workflow.
- Commits are local on `stage-3`. Nothing was pushed: not the branch, not the tag. There is
  no PR and nothing was merged.

Gate 3A stops here. Gate 3B needs your authorization after this audit, including approval
of the D6 projection.
