# Gate 3B report

SPEC_04 `1.0.1`, branch `stage-3`, campaign and selection at commit `870be2c`, written
2026-12-05. Gate 3B covers the SPEC_04 1.0.1 commit, the 30 screening runs and the
screening selection. No final run, test-open commit or sealed evaluation took place. This
report is for audit.

## Summary

- **Phase 1.** SPEC_04 1.0.1 was applied exactly as drafted and committed as `870be2c`. The
  frozen suite (1,070), the Stage 2 suite (110) and the Stage 3 suite (108) passed with 0
  skipped and 0 warnings, and the frozen suite never imported `torch`. The mutation check
  killed 23 of 23.
- **Campaign.** All 30 runs completed 360 of 360 iterations with status `completed`. There
  were no incidents, restarts or resumes. Every run recorded the expected torch runtime at
  its start and end. The makespan was 3 h 09 min 32 s, which is **0.90** of the approved
  3.50 h. For each seed, all 10 runs saw the same 2,880 training traces.
- **Selection.** The recomputed baseline scores equal S3-38 exactly. M3-self-loop chose
  F123, with a mean of −0.3253, and M4 chose F0, with −0.2998. The primary pair is
  **M3-self-loop with F123**.
- **Exit rule: not met.** −0.3253 is not below the threshold of −0.3775; it misses by 0.0523.
  Under Section 5.4, **Stage 3 stops after Gate 3B.** The sealed suite stays unspent, and
  everything in this report is exploratory. N and the power were still computed: σ_plan is
  0.06 (the floor) and N is 15, with power 0.851. They are recorded but not used.
- **Open trade-off 9.1-1.** In every arm with F2, the critic's explained variance over the
  last 20 iterations was lower than F0's. The gap was 0.18–0.20 for M4 and 0.28–0.30 for
  M3-self-loop. F1 alone left it unchanged.

## 1. Phase 1: files, gate checks and mutation check

### Commit `870be2c`: SPEC_04 1.0.1 (8 files, 39 insertions, 10 deletions)

| SHA-256 | File |
|---|---|
| `7d6a66562b27dfd7278ba634c0426f546e12ce13c5f6bbc17c910ae634980bb7` | `docs/SPEC_04_STAGE3.md` |
| `105a0c98fb85ff2b637b6375de11649fbf52fe3e4592401767ab6f787a8ea2dd` | `rl3/settings.py` |
| `f26c552f84d79c572154ebae3f84cbcb5198dc9b28f3205debb6f66fee33fb30` | `rl3/tests/check_frozen3.py` |
| `33485402593be0d619118e6a31344bf9a8f6f31f6754760aef5d3fd2bf8b7977` | `rl3/tests/check_train.py` |
| `fb18a93c2259d0f5b2a9b7a3e7ac2d41fa6123e2cec2ebb49e926230c5f9837d` | `rl3/tests/helpers.py` |
| `78d6d675f84f1b190dd380ce9f7b4c69ec785ad5e07adb46a95f6cf01878cc2c` | `rl3/controllers.py` |
| `3899617c45480f6afb7e50ae2f6a179b67fa52af1e00f3512582aede44780e43` | `CHANGELOG.md` |
| `cc167581c3ae6a15f4cd6f8c9b3954f96150595ee9a5f1f348a520c4d4943261` | `README.md` |

The SHA-256 of the spec equals the value in the signed draft. `rl3/settings.py` pins it.
The code changes are the version label in the five places the draft lists and nothing
else.

### This report's commit

| SHA-256 | File |
|---|---|
| `70bdb060c3956b8d96604ada29cf9ff2f4314a96d513b4e0d821a79d0628a8a7` | `README.md` |
| `ba045693a928180aef4639751b343993115ea7bda189e0b71ab6754a0d86ca6b` | `CHANGELOG.md` |
| `a00943e9dd89c57a550e40afd021ccbf8df1f3855f088343380bf10298265b89` | `results/stage3/gate3b/gate3b_selection.json` |
| `7fe64573088e6a439fe8cfb9445d5bfb681fc2a404af8d8a8802f578c46a1d82` | `results/stage3/gate3b/campaign_log.jsonl` |

The two result files are byte-identical copies of the campaign's own files. As in Gate 2C,
they contain absolute local paths. The rest stays in `~/rl_autoscaler_artifacts/stage3/gate3b/`:
the run directories (478 MB), the F2 cache and the logs below.

| SHA-256 | Outside the repository |
|---|---|
| `38fc9d7f80a8bf0d715d99707aae3df136b9bc54d513f16802cf8e3c7c4d9ebf` | `campaign/static_costs.json` (the F2 cache) |
| `3a574429714104429ab4b4daef103ad5e8f4151793587a53c9d75b8ce44b248a` | `screening.log` |
| `4a95a191f9145fb55d0a81c8d4af9b6b3c24a42e1a59a772f6ffa092b29c65f4` | `selection.log` |
| `b958fd31370ed5886739854305c2ecd8cddaab90783601881836381f1ffa4ca4` | `launch.log` |
| `aee6beaf62b5af79f46402fcd5c4ce98137698b600a69eed5bc0b5472d17237d` | `torch_runtime_check.log` |
| `8505ecd4233d3beb14b511f6ad7f7b0cce0395fee71462816940ae7e364aad80` | `baseline_check.log` |
| `ca53f7094a292ba620c29fbabe12c5e2003bd02d0938a5d22af8f30854fc6c4d` | `report_data.json` (the numbers in Sections 3, 4 and 6) |
| `5c86576746944ed334c1c7016e90c1c13791e001e2c84f123ad96f4cf9566166` | `phase1/frozen_suite.log` |
| `7f41b1b361509a45e912789173dc583b8a38c3c1d81289f751d4fe5dd024ce11` | `phase1/stage2_suite.log` |
| `b96b5e988511958d43b7100dac67a7dff19a5861547a6c3f7012ba016edddadd` | `phase1/stage3_suite.log` |
| `e04dd40c0cfec100b133eccd015aab53adf716f892f1f4f87023e91f3045fadf` | `phase1/mutation_check.log` |

### Gate checks on `870be2c`

Each suite ran in its own process with the venv Python (torch 2.15.0, Python 3.13.0).

| Suite | Command | Exit | Result | Skipped / xfail / warnings |
|---|---|---|---|---|
| Frozen | `python -B -m pytest -v -p no:cacheprovider`, wrapped to report `TORCH_IMPORTED` | 0 | 1070 passed in 19.29 s; `TORCH_IMPORTED False` | 0 / 0 / 0 |
| Stage 2 | `python -B -m pytest -v -p no:cacheprovider -o python_files='check_*.py' rl/tests` | 0 | 110 passed in 434.97 s | 0 / 0 / 0 |
| Stage 3 | `python -B -m pytest -v -p no:cacheprovider -o python_files='check_*.py' rl3/tests` | 0 | 108 passed in 707.39 s | 0 / 0 / 0 |

**Mutation check.** `python -B rl3/mutation_check.py` exited 0 in 15 min 45 s. The
baseline suite passed in 147 s, and all 23 required mutants were killed by the same tests
as in Gate 3A. The two documented equivalent edits are unchanged.

## 2. The campaign

```
python -B -m rl3.launcher screening --output-dir ~/rl_autoscaler_artifacts/stage3/gate3b/campaign --processes 4
```

**Start.** The launch waited until the Mac was on mains power, because it was on battery
at first.
- **11:31:** a small wrapper started checking `pmset` every 30 s.
- **12:47:45:** mains power was detected and the command started, at `870be2c` with a clean
  tree.

That wait is not part of the campaign time. The launcher logged `start` at 12:47:48 with
30 runs planned, P = 4 and spec version `SPEC_04 1.0.1`. At the start, 1.48 GB of RAM was
free. At 13:01 the system had 3.0 GB of swap in use.

| Phase | From – to | Actual | Approved projection (×1.29) | Ratio |
|---|---|---|---|---|
| F2 precompute, serial | 12:47:48 – 13:19:14 | 0.524 h (8,640 replays) | 0.662 h | 0.79 |
| 30 runs at P = 4 | 13:19:14 – 15:57:17 | 2.634 h | 2.843 h | 0.93 |
| **Makespan** (`time`) | | **3.159 h** (3:09:32.49) | **3.504 h** | **0.90** |
| Serial sum of run times | | 10.02 h | 10.72 h | 0.93 |

Against the projection without overrun (2.716 h), the actual overrun factor was 1.16.

**Outcome.**
- The launcher exited 0, with 30 finished, 0 failed, 0 not started and 0 skipped as
  complete.
- Every worker exited 0 with no recorded problem.
- The campaign log has no incident event. No run was moved aside, restarted or resumed.

**Torch runtime.** Before the selection, a read-only check opened each run's
`summary.json`. It compared `torch_runtime_start` and `torch_runtime_end` with
`rl.settings.EXPECTED_TORCH_RUNTIME`, which is 1 thread, 1 interop thread, deterministic
algorithms and default device `cpu`. All 30 matched at both points, so there were 0
mismatches. Every summary also records `spec_version` "SPEC_04 1.0.1" and
`train_git_commit` `870be2c3ed71d8ed1a4cec41869071ab3299f604`. No run is marked "-dirty".

**F2 cache.** The 18 F2-family runs each read all 2,880 episodes from the campaign cache
and computed 0 themselves.

**Trace sequences.** For each seed, all 10 runs (2 models × 5 arms) logged identical
trace sequences. The comparison covered all 2,880 episodes and checked each episode's
index, draw attempt, trace SHA-256, workload seed and reset seed.
`gate3b_selection.json` reports `trace_sequences_identical` as true for 13_000, 13_001 and
13_002. The leakage guard (S3-09) redrew 124, 136 and 132 of the 2,880 episodes per seed:
158, 180 and 157 rejected draws, all by distance from a held-out trace.

### Per run

Wall time is the worker process's time from the launcher. Iterations are 360 of 360 for
every run. `S_val` is on the 21 validation traces, where lower is better and `static`
scores 0.

| Run | Status | Iterations | Wall min | Peak RSS MiB | Selected it | Selected `S_val` | Last finite it | Last finite `S_val` |
|---|---|---|---|---|---|---|---|---|
| M4 F0 13000 | completed | 360 | 22.6 | 283 | 360 | −0.3174 | 360 | −0.3174 |
| M4 F0 13001 | completed | 360 | 22.3 | 291 | 320 | −0.2819 | 360 | −0.2317 |
| M4 F0 13002 | completed | 360 | 22.3 | 281 | 360 | −0.3001 | 360 | −0.3001 |
| M4 F1 13000 | completed | 360 | 22.4 | 291 | 280 | −0.3137 | 360 | −0.3066 |
| M4 F1 13001 | completed | 360 | 21.8 | 285 | 160 | −0.2647 | 360 | −0.2614 |
| M4 F1 13002 | completed | 360 | 21.8 | 305 | 20 | −0.2874 | 360 | +0.0182 |
| M4 F2 13000 | completed | 360 | 21.7 | 290 | 80 | −0.3063 | 360 | −0.2735 |
| M4 F2 13001 | completed | 360 | 21.7 | 294 | 100 | −0.2631 | 360 | +0.1314 |
| M4 F2 13002 | completed | 360 | 20.8 | 325 | 120 | −0.2668 | 360 | +0.0733 |
| M4 F12 13000 | completed | 360 | 21.1 | 323 | 40 | −0.2796 | 360 | −0.1731 |
| M4 F12 13001 | completed | 360 | 21.0 | 322 | 360 | −0.4029 | 360 | −0.4029 |
| M4 F12 13002 | completed | 360 | 20.9 | 330 | 100 | −0.1172 | 360 | 0.0000 |
| M4 F123 13000 | completed | 360 | 21.1 | 290 | 360 | −0.2916 | 360 | −0.2916 |
| M4 F123 13001 | completed | 360 | 21.1 | 298 | 160 | −0.3266 | 360 | 0.0000 |
| M4 F123 13002 | completed | 360 | 21.1 | 288 | 340 | −0.0101 | 360 | −0.0015 |
| M3-self-loop F0 13000 | completed | 360 | 19.5 | 334 | 80 | −0.3052 | 360 | −0.2604 |
| M3-self-loop F0 13001 | completed | 360 | 20.0 | 361 | 160 | −0.3070 | 360 | −0.2734 |
| M3-self-loop F0 13002 | completed | 360 | 19.7 | 309 | 120 | −0.2801 | 360 | −0.2693 |
| M3-self-loop F1 13000 | completed | 360 | 19.9 | 304 | 80 | −0.3061 | 360 | −0.2704 |
| M3-self-loop F1 13001 | completed | 360 | 19.8 | 312 | 120 | −0.3466 | 360 | −0.2823 |
| M3-self-loop F1 13002 | completed | 360 | 19.3 | 385 | 60 | −0.2938 | 360 | −0.1626 |
| M3-self-loop F2 13000 | completed | 360 | 19.2 | 320 | 80 | −0.3109 | 360 | −0.2654 |
| M3-self-loop F2 13001 | completed | 360 | 19.1 | 314 | 240 | −0.2711 | 360 | −0.2034 |
| M3-self-loop F2 13002 | completed | 360 | 19.3 | 326 | 180 | −0.3135 | 360 | −0.1956 |
| M3-self-loop F12 13000 | completed | 360 | 17.7 | 380 | 80 | −0.2673 | 360 | −0.2614 |
| M3-self-loop F12 13001 | completed | 360 | 17.7 | 354 | 80 | −0.3358 | 360 | −0.2817 |
| M3-self-loop F12 13002 | completed | 360 | 17.7 | 373 | 320 | −0.3184 | 360 | −0.3032 |
| M3-self-loop F123 13000 | completed | 360 | 17.8 | 356 | 340 | −0.3168 | 360 | −0.3105 |
| M3-self-loop F123 13001 | completed | 360 | 15.5 | 372 | 120 | −0.3420 | 360 | −0.2524 |
| M3-self-loop F123 13002 | completed | 360 | 15.4 | 389 | 120 | −0.3170 | 360 | +0.1260 |

**Observations on the runs:**
- **Selected checkpoints, recomputed.** The selection recomputed every run's selected
  checkpoint from its validation history (S3-34) and found no mismatch.
- **Selected at the last checkpoint.** 4 runs, all M4, kept their final checkpoint
  (iteration 360).
- **Worse at the end.** In the other 26 runs the last finite checkpoint scores worse than
  the selected one. In 4 of these it scores worse than `static`, from +0.0182 to +0.1314.
- **Exactly 0.0 at the end.** Two M4 runs, F12 13002 and F123 13001, end at exactly 0.0000,
  `static`'s score. Their last 3 and last 9 checkpoints, respectively, are all exactly
  0.0000.
- **M4 F123 13002.** Its best checkpoint, at −0.0101, is barely below `static`.
- **Below the threshold.** One run is below the exit threshold: M4 F12 13001, at −0.4029,
  which is also below `tuned_reactive_threshold` (−0.3980) but not `sim_hpa` (−0.4275).
- **Status labels.** All runs are labelled `completed` under S03-5.5: none has a final score
  above ln 1.5, and none has 20 iterations with entropy below 0.05. As S03-5.5 says, labels
  never exclude a run.
- **Memory.** Peak RSS ranged from 281 to 389 MiB. The maximum is above D6's 359 MiB, but
  no run failed.

## 3. Per model and arm

These are the selected-checkpoint `S_val` values for the three seeds, with their mean and
sample SD (n − 1).

| Model | Arm | Seed 13_000 | Seed 13_001 | Seed 13_002 | Mean | SD |
|---|---|---|---|---|---|---|
| M4 | F0 | −0.3174 | −0.2819 | −0.3001 | **−0.2998** | 0.0178 |
| M4 | F1 | −0.3137 | −0.2647 | −0.2874 | −0.2886 | 0.0245 |
| M4 | F2 | −0.3063 | −0.2631 | −0.2668 | −0.2787 | 0.0239 |
| M4 | F12 | −0.2796 | −0.4029 | −0.1172 | −0.2666 | 0.1433 |
| M4 | F123 | −0.2916 | −0.3266 | −0.0101 | −0.2095 | 0.1735 |
| M3-self-loop | F0 | −0.3052 | −0.3070 | −0.2801 | −0.2974 | 0.0150 |
| M3-self-loop | F1 | −0.3061 | −0.3466 | −0.2938 | −0.3155 | 0.0276 |
| M3-self-loop | F2 | −0.3109 | −0.2711 | −0.3135 | −0.2985 | 0.0238 |
| M3-self-loop | F12 | −0.2673 | −0.3358 | −0.3184 | −0.3072 | 0.0356 |
| M3-self-loop | F123 | −0.3168 | −0.3420 | −0.3170 | **−0.3253** | 0.0145 |

**Reading, descriptive only:**
- **M3-self-loop.** The three arms with F1 average below F0, by 0.010 to 0.028. F2 alone is
  level with F0.
- **M4.** No arm averages below F0. F12 and F123 vary widely between seeds: in each, one
  seed scores far worse than the other two (−0.1172 and −0.0101).
- **Against the baselines.** Every arm of both models averages above both baselines'
  scores (−0.4275 and −0.3980).
- **Against Stage 2.** F0 is at Stage 2's level: Gate 3A's D4 gave Stage 2 selected means
  of −0.2935 for M4 and −0.3038 for M3-self-loop. Those come from 10 seeds under scheme
  `STAGE2`, so the comparison is only for orientation.

## 4. The selection

```
python -B -m rl3.launcher select-screening --output-dir ~/rl_autoscaler_artifacts/stage3/gate3b/campaign
```

The selection ran once, at 15:57:52, at `870be2c` with a clean tree, and took 16 s. It wrote
`gate3b_selection.json` once. Its `spec_version` is "SPEC_04 1.0.1" and its `git_commit` is
`870be2c3ed71d8ed1a4cec41869071ab3299f604`. The spec version did not change between the
first screening run and the selection.

**Baseline check.** The baseline scores the selection recomputed on the 21 validation
traces were compared with S3-38 by exact float equality. They match:

| Baseline | Recomputed | S3-38 | Equal |
|---|---|---|---|
| `sim_hpa` | −0.4275427372720152 | −0.4275427372720152 | yes |
| `tuned_reactive_threshold` | −0.39800591889836406 | −0.39800591889836406 | yes |

**Arms (Section 5.3).** For each model, the arm with the lowest mean over the three seeds
was chosen; ties would go to the earlier arm, but there were none.

| Model | Arm | Mean |
|---|---|---|
| M4 | F0 | −0.299788882267205 |
| M3-self-loop | F123 | −0.32525680545543745 |

**Primary pair.** The pair with the lower mean is **M3-self-loop with F123**. Its seed scores
are −0.3167581279410254, −0.34198061485318826 and −0.3170316735720986. The other model, M4,
keeps F0.

**Exit rule (Section 5.4).**

| | Value |
|---|---|
| Threshold, `min_b S_val(b) + 0.05` | −0.3775427372720152 |
| Primary pair mean | −0.32525680545543745 |
| Primary mean < threshold | **false**, short by 0.05228593181657775 |
| `proceed_to_gate_3c` | **false** |

**Power (Section 5.5).** The SD of the primary pair's three scores is 0.0145, so σ_plan
takes the floor of 0.06. The power used 200,000 replicates, a generator seeded 610_000_000
for each N (S3-24), one-sided α = 0.025 and a margin of 0.05.

| N | Step-1 power | Step-2 power |
|---|---|---|
| 10 | 0.654865 | 0.654865 |
| 12 | 0.74975 | 0.74975 |
| **15** | **0.85146** | 0.85146 |
| 20 | 0.94239 | 0.94239 |
| 25 | 0.97904 | 0.97904 |

**N = 15**, which matches Section 5.5's planning value for σ = 0.06. Because the exit rule
failed, N and the primary pair are recorded and not used.

**Step-2 power equals step-1 power at every N.** This is by construction:

1. Under S3-24, step 2 draws from a generator with the same seed.
2. `Normal(−0.05, σ)` is the step-1 draw `Normal(0, σ)` shifted by −0.05, so the step-2
   statistic `(mean − 0)/se` equals the step-1 statistic `(mean − 0.05)/se`.

So the reported step-2 power carries no information beyond step 1's. Known limitation 6
has more.

**Outcome.** Under Section 5.4, Stage 3 stops after Gate 3B. The sealed suite stays unspent,
and the findings are exploratory. No condition for Gate 3C is met, so item 7 of the
authorization, a Gate 3C projection, does not apply and none is given.

## 5. Open trade-off 9.1-1: the critic's explained variance (descriptive)

Each run logs `explained_variance` every iteration: `1 − Var(G − V) / Var(G)` over the
rollout's training steps, where V is the critic's value before the update. Each run's value
here is the mean over iterations 341–360. The table gives the three seed values, their mean
and SD, and the difference from the same model's F0.

| Model | Arm | Seed values | Mean | SD | Mean minus F0 |
|---|---|---|---|---|---|
| M4 | F0 | 0.772, 0.759, 0.753 | 0.762 | 0.010 | – |
| M4 | F1 | 0.775, 0.748, 0.758 | 0.761 | 0.014 | −0.001 |
| M4 | F2 | 0.575, 0.533, 0.650 | 0.586 | 0.059 | −0.176 |
| M4 | F12 | 0.369, 0.735, 0.575 | 0.560 | 0.184 | −0.202 |
| M4 | F123 | 0.430, 0.644, 0.682 | 0.585 | 0.136 | −0.176 |
| M3-self-loop | F0 | 0.720, 0.722, 0.717 | 0.720 | 0.003 | – |
| M3-self-loop | F1 | 0.720, 0.721, 0.710 | 0.717 | 0.006 | −0.003 |
| M3-self-loop | F2 | 0.369, 0.471, 0.424 | 0.421 | 0.051 | −0.298 |
| M3-self-loop | F12 | 0.360, 0.485, 0.456 | 0.434 | 0.066 | −0.286 |
| M3-self-loop | F123 | 0.402, 0.489, 0.442 | 0.445 | 0.044 | −0.275 |

**Reading.**
- **Relative to F0.** Every F2-family arm (F2, F12, F123) has a lower explained variance
  than F0, for both models. M4 keeps about 73–77% of F0's value and M3-self-loop about
  58–62%. F1 alone leaves it unchanged.
- **Within runs.** The F2-family runs also swing more within the last 20 iterations. Each
  run's lowest single value is 0.015–0.59 in the F2-family runs, against 0.49–0.73 in F0's.
- **Two caveats.** In the F2-family arms the critic fits the F2-scaled returns, so the two
  explained variances measure fit to different targets. These figures also do not show
  whether the lower fit changed any score. For example, M3-self-loop's F123 has one of the
  lowest critic fits of any arm (0.445) and the best mean score.

## 6. Decisions where SPEC_04 was silent, proposed for the register

| Proposed ID | Choice |
|---|---|
| S3-39 | **Torch-runtime check before selection.** A read-only script opens each run's `summary.json` and requires `torch_runtime_start == torch_runtime_end == rl.settings.EXPECTED_TORCH_RUNTIME`. It prints one line per run and exits non-zero on any mismatch or if there are not exactly 30 runs. Its log is `torch_runtime_check.log`. |
| S3-40 | **Baseline check against S3-38.** `select-screening` recomputes the baselines and writes `gate3b_selection.json` in the same call. Right after it, `exit_rule.baseline_scores` is compared with S3-38 by exact float equality; the `repr` strings are compared too. Nothing in the file is used before that comparison passes. Its log is `baseline_check.log`. |
| S3-41 | **Report statistics.** The SD of a model and arm is the sample SD (n − 1) of its three selected-checkpoint scores, as for σ_plan. The explained variance of a run is the mean of its logged values over iterations 341–360; models and arms report the mean and sample SD of those over seeds. |
| S3-42 | **Campaign wall time.** The makespan is the launcher command's own wall time, from `time`. A wait for mains power before the command starts is not part of it. A run's wall time is the launcher's `seconds` for its worker process. |
| S3-43 | **Results in the repository.** Applying S3-22, Gate 3B copies `gate3b_selection.json`, `campaign_log.jsonl` and this report to `results/stage3/gate3b/`, byte-identical. Run directories, the F2 cache and the logs stay outside, with their SHA-256 in Section 1. |

The checks in S3-39 and S3-40, and the extraction of the numbers in Sections 2, 3 and 5,
are short scripts outside the repository. They only read the campaign files. Their core
is:

```python
# S3-39
s = json.loads((run_dir / "summary.json").read_text())
ok = s["torch_runtime_start"] == s["torch_runtime_end"] == EXPECTED_TORCH_RUNTIME
# S3-40
s338 = {"sim_hpa": -0.4275427372720152, "tuned_reactive_threshold": -0.39800591889836406}
b = selection["exit_rule"]["baseline_scores"]
ok = b == s338 and all(repr(b[k]) == repr(s338[k]) for k in s338)
```

## 7. Known limitations

1. **Exploratory only.** The exit rule failed. Nothing here is a test, and no claim about
   the sealed suite, the Stage 2 held-out suite or a real cluster follows from it.
2. **Three seeds.** Arm means rest on three seeds with SDs of 0.015 to 0.17. Most
   differences between arms within a model are smaller than the seed SD; for example,
   M3-self-loop's F123 and F1 differ by 0.010. The selection is a rule, not evidence that
   one arm is better.
3. **Optimistic scores (open trade-off 9.1-3).** Each layer of selection lowers the score:
   - each run's score is the best of 19 checkpoints on the same 21 traces;
   - each model's arm is the lowest of five means;
   - the primary pair is the lower of two.

   Even with this optimism, the primary pair misses the threshold by 0.052.
4. **Late-training degradation.** In 26 runs the last finite checkpoint is worse than the
   selected one. In 4 it is worse than `static`, and 2 M4 runs end at exactly `static`'s
   score. The 360-iteration budget is fixed by Section 5.1. 4 runs were still at their best
   at iteration 360, so more iterations might change individual runs.
5. **Different return scales in 9.1-1.** The F2-family explained variance is measured on
   scaled returns, so it is not directly comparable with F0's.
6. **Step-2 power duplicates step 1.** It equals step 1's power by construction (Section 4).
   This matters only if a future Stage 3C uses it. Because the exit rule failed, it is not
   used now.
7. **Memory.** The campaign ran with 1.48 GB free and swap in use. That affects timing only,
   since training is deterministic and every runtime check passed.
8. **No rerun.** No Gate 3B run was repeated, because reruns were not authorized.
   Determinism rests on D3 and Gate 2C's rerun check.
9. **Untuned baselines (9.1-6).** As in Stage 2, the baselines were not tuned on the
   training distribution. They are compared on the 21 validation traces only.

## 8. Scope confirmation

- **Runs.** Exactly the 30 authorized screening runs were trained, at seeds 13_000–13_002.
  No seed in 14_000–14_999 was used, and there was no final run, no rerun, no restart and
  no tuning.
- **The selection** ran once and wrote `gate3b_selection.json` once.
- **Gate 3C.** There is no test-open manifest, no test-open commit and no sealed
  evaluation.
- **Traces.** Training used STAGE3 training traces. The leakage guard generated reference
  traces only to compare distances (S3-09, S3-37). The selection ran `sim_hpa` and
  `tuned_reactive_threshold` on the 21 validation traces only. No controller, baseline,
  `CONST-QUOTA` reference or `static` replay ran on a sealed or Stage 2 held-out trace.
- **Stage 2 checkpoints.** None was loaded. The Stage 2 means in Section 3 are Gate 3A's
  recorded D4 values.
- **Code and protected files.**
  - No `rl3/` code changed after the Phase 1 commit. The campaign and the selection ran at
    `870be2c` with a clean tree.
  - The 14 frozen files, `rl/`, SPEC_03, `results/gate2c/`, `results/stage3/gate3a/`,
    `CLAUDE.md` and the CI workflow are unchanged.
  - This commit adds only `results/stage3/gate3b/` and edits `README.md` and
    `CHANGELOG.md`.
- **Git.** Commits are local on `stage-3`. Nothing was pushed: not the branch, not the
  tag. There is no PR and nothing was merged.

Gate 3B stops here. Under SPEC_04 Section 5.4, Stage 3 stops after Gate 3B, and the sealed
suite stays unspent unless you decide otherwise in writing.
