# Changelog

Notable changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project has no numbered
releases; milestones are git tags.

## [Unreleased]

### Added

- Stage 2 specification `docs/SPEC_03_RL_TRAINING.md`, added as version `1.0.0-rc4`. It
  defines the RL ablation ladder; no Stage 2 code exists yet (`2b1b937`, pull request #1).
- `README.md` explaining the project, results and how to run it (`d9bbec0`).
- MIT `LICENSE` and `.gitignore` (`e8555c0`).
- `requirements.txt` pinning NumPy, Gymnasium and pytest (`33a4afc`).
- GitHub Actions workflow running the test suite on Python 3.11, 3.12 and 3.13 (`7237b2b`).
- `CONTRIBUTING.md` with the project's rules and checks (`1217888`).
- Pull request template (`6507ed1`).
- Issue forms for bugs, spec problems and Stage 2 tasks (`4b09d42`).
- `CODE_OF_CONDUCT.md`, Contributor Covenant 2.0 (`a4cf19e`).
- `SECURITY.md` for private vulnerability reports (`696392c`).
- This changelog, and a step in `CONTRIBUTING.md` to keep it updated.
- `CITATION.cff` with citation metadata.
- Dependabot configuration for weekly updates of `requirements.txt` and GitHub Actions.
- Gate 2A of Stage 2 in `rl/`: the five primary models and Model 3-complete, the
  shield-in-the-loop collector, PPO with NaN-safe masking and recurrent chunking,
  workloads with the leakage guard, seed ranges, checkpoints, the `sim/runner.py`
  adapter, and the training, evaluation and statistics entry points (`d7ef155`).
- 55 Stage 2 acceptance tests in `rl/tests/check_*.py`, run in their own pytest process,
  and the Stage 2A mutation check `rl/mutation_check.py`, whose 44 mutants are all caught
  (`d7ef155`).
- The AT-E2E-5 throughput benchmark, `python -m rl.train benchmark`, with projections for
  Gates 2B and 2C (`d7ef155`).
- `requirements-rl.txt` adding `torch==2.15.0`, used on CPU only, to the frozen pins
  (`d7ef155`).
- Gate 2B tuning launcher and RL-31 configuration selection, `python -m rl.tune`, with 23
  tests and 5 more mutants (`bbf1289`). The 80 tuning runs selected M1 H7, M2 H6, M3 H8,
  M3-self-loop H4 and M4 H1; Model 3-complete inherits H8.
- Gate 2C code, before any final run: the final-run launcher and final checkpoint selection
  `python -m rl.final`, run variants for `TRUNC-BOOT` and `GAMMA-1` in `rl/train.py`, the
  `CONST-QUOTA` check `rl/const_quota.py` (RL-33), the guarded held-out evaluation
  `rl/heldout.py`, which refuses to run without a committed test-open manifest, and the
  held-out analysis `rl/analysis.py`. 32 more tests, among them `AT-CQ-1` to `AT-CQ-3`, and
  5 more mutants.
- The 105 Gate 2C final runs, trained at `f648251` and audited. Their outputs stay outside
  the repository; the held-out evaluation has not run.
- The Gate 2C test-open manifest `rl/test_open_manifest.json`, which closes tuning
  (`4f9aa4f`).
- The Gate 2C findings in `results/gate2c/`: the Phase 3 report on the final runs, the
  results report on the held-out evaluation, and the result files both cite, with their
  SHA-256. The held-out suite ran once at `4f9aa4f`: 5,350 episodes, none invalid, no rerun.
  The exploratory primary family rejects a zero mean for both `D_msg` and `D_rec` under Holm.
  On the canonical suite every learned model's cost relative to `static` was higher than
  each frozen baseline's.
- Local tag `stage-2-frozen` at `8404789`, freezing Stage 2 for Stage 3.
- Stage 3 specification `docs/SPEC_04_STAGE3.md`, version `1.0.0`, signed off together with
  the Stage 3 plan. It tests three training fixes for over-provisioning (F1 symmetric
  choices, F2 endpoint-aligned reward, F3 hold-biased start) in screening, then one
  confirmatory test on a new sealed suite.
- Gate 3A of Stage 3 in `rl3/`: the training loop with the `STAGE2` and `STAGE3` seed
  schemes, the five arms, the static-cost cache, the sealed-suite builder, the Stage 3
  adapter, the screening and final-run launchers, the selection and exit rules, the power
  calculation, the test-open manifest, the guarded sealed evaluation, the analysis and the
  diagnostics D1 to D6. 108 tests in `rl3/tests/check_*.py`, run in their own process, and
  the mutation check `rl3/mutation_check.py` with 23 mutants. No screening or final run,
  and nothing run on a sealed trace.
- The Gate 3A report and diagnostics D1 to D6 in `results/stage3/gate3a/`.
- The Gate 3B screening results in `results/stage3/gate3b/`: the report, the selection
  `gate3b_selection.json` and the campaign log. The 30 screening runs trained at `870be2c`
  and all completed. The primary pair, M3-self-loop with F123, has a mean `S_val` of −0.3253.
  That is not below the exit threshold of −0.3775, so Stage 3 stops after Gate 3B, the sealed
  suite stays unspent and the findings are exploratory.
- The Stage 3 pod-seconds replay in `results/stage3/podseconds/` (S3-44): the script, its
  summary and its note, copied byte-identical. It replayed the 30 selected Gate 3B
  checkpoints and four reference controllers on the 21 validation traces at `8dbba42`. 28
  of the 30 runs use more pod-seconds than `tuned_reactive_threshold`, and 29 more than
  `sim_hpa`. Descriptive only.
- The paper draft in `paper/`, with its figures and the script that checks its numbers against
  the result files (pull request #8).
- The imitation follow-up in `headroom/`: a planner, networks trained to copy it, 72 tests and
  the results. On 420 new traces the second-round networks beat a tuned HPA rule by 0.0167
  (standard error 0.0028). Exploratory, not a stage, and the sealed suite stays unspent
  (pull request #9).
- A short version of the paper for a workshop in `paper/euromlsys2027/` (pull request #10).
- `headroom/PLAN_UNFAMILIAR.md`: the approved plan, with its pass rule, for testing the imitation
  networks on real traffic and in a changed simulator. Published before any of it runs.
- `headroom/recordings.py` and `headroom/unfamiliar.py`: the code for that test, its window list and
  its lock (pull request #13).
- The result of that test, scored once on 2026-12-17. On 255 windows of real traffic the imitation
  networks lose to the tuned rule: +0.0370, 95% interval [+0.0148, +0.0591]. They stay ahead on new
  generated traffic and with slower pods. Reported in `headroom/README.md`, `README.md` and both
  versions of the paper, with the costs per window in `paper/analysis/real_traffic.json`.
- `headroom/PLAN_REAL_TRAFFIC.md`: the approved plan, with its pass rule and two stopping points, for
  training the imitation networks on recorded traffic and testing them on recordings from Huawei
  Cloud. Published before any of it runs (pull request #15).
- The first check of that plan, on 2026-12-18: `headroom/real_traffic.py`, `headroom/moves.c` and 32 tests.
  A teacher that expects traffic to move leads the best simple rule by 0.0129 on 400 development
  windows, and the plan required 0.03. The work stopped there: no network was trained, and the Huawei
  recordings were not downloaded. Reported in `headroom/README.md`.
- A note on that result in both versions of the paper, at the end of the section on real traffic. The
  discussion, conclusion, AI-use statement and number checks changed to match.
- `headroom/PLAN_FORESIGHT.md`: the approved plan for a second attempt, with a teacher that knows the next
  two minutes of traffic, a new training goal and a stricter stopping point. Published before any of it
  runs (pull request #16).
- The trials of that plan, on 2026-12-19: `headroom/foresight.py` and 22 tests. Nine networks were trained in
  three settings, and the tuned rule beats all three. The best is 0.0772 behind, and the plan required a lead
  of 0.02, so the work stopped. Recorded training traffic (with the old teacher) and the new training goal both made
  the networks worse. Reported in `headroom/README.md` (pull request #17).
- That result in both versions of the paper, with a new Table 6 in the full one. The discussion, conclusion,
  AI-use statement and number checks changed to match.
- `paper/archive/`: the script that builds the public archive of trained networks and run records, its README,
  a checker for downloads, and the upload steps. The archive itself is not published yet, so the paper still
  has no DOI for it.
- `cluster/PLAN_CLUSTER.md`: the approved plan, with its pass rules and four checks that can stop the work, for
  comparing the simulator's predictions with a small real Kubernetes cluster. Published before any of it runs.
- The cluster test's code in `cluster/`: five stand-in services in Go, the bridge from their counters to the
  controllers, the runner, the analysis and 65 tests. Checks 1 to 3 ran on 2026-12-29. Check 1 failed at first (97.5%
  of the requests on time, 99% needed) and passed on the one repeat that the author allowed (99.9%). Checks 2 and 3
  passed. Both attempts are in `cluster/results/`.
- `cluster/cluster_lock.json`: the 18 traces, every predicted cost, and the hashes of the code and networks, fixed
  before any controllers are compared on the cluster.

### Changed

- `requirements.txt` pins NumPy 2.4.6 on Python 3.11, because NumPy 2.5.5 needs Python
  3.12 or later. CI now installs from it on every Python version (`50b4153`).
- `docs/SPEC_03_RL_TRAINING.md` is signed off by both audits and bumped from `1.0.0-rc4`
  to `1.0.0`. Only the version line changes.
- `CONTRIBUTING.md` notes that `main` is protected (pull request #2).
- `README.md`, `CITATION.cff` and `SECURITY.md` describe Gate 2A, and `CONTRIBUTING.md`
  lists the Stage 2 setup and mutation check.
- `docs/SPEC_03_RL_TRAINING.md` is bumped to `1.0.1`. It records 15 choices Gate 2A made
  where the spec was silent, RL-16 to RL-30, including which checkpoints a run keeps
  after a numerical failure (RL-26). No formula, budget or test changes. `rl/settings.py`
  reports spec version `1.0.1`, and `rl/tests/check_frozen.py` pins the new file hash.
- `docs/SPEC_03_RL_TRAINING.md` is bumped to `1.0.2` with the Gate 2B authorization. RL-31
  defines a run's tuning score and the configuration selection (`bbf1289`).
- `docs/SPEC_03_RL_TRAINING.md` is bumped to `1.0.3` after the Gate 2B audit. RL-32
  records that the selections stand, with their findings. RL-33 adds the descriptive
  `CONST-QUOTA` check and its acceptance tests `AT-CQ-1` to `AT-CQ-3`. RL-34 fixes the
  Gate 2C scope, and Section 7.2 gains item 15. No formula, budget, selection or existing
  test changes.
- `docs/SPEC_03_RL_TRAINING.md` is bumped to `1.0.4` before any final run. RL-35 to RL-43
  record the choices the Gate 2C code makes where the spec is silent: variant names, γ for
  `GAMMA-1`, which checkpoints the held-out evaluation covers, the secondary-analysis
  tables, the test-open manifest and the run order. No formula, budget, selection or test
  changes.
- `docs/SPEC_03_RL_TRAINING.md` is bumped to `1.0.5` after the Gate 2C final runs and before
  the test-open commit. RL-44 records the runs, including two machine shutdowns and the 8
  runs restarted after them. RL-45 records that no final checkpoint matches `CONST-QUOTA` on
  every validation episode. No formula, budget, selection, check or test changes.
  `rl/settings.py` reports `1.0.5`, and `rl/tests/check_frozen.py` pins the new file hash.
- `README.md` reports the Gate 2C held-out results, separately from the Stage 1B baseline
  results, and its limitations now cover them.
- `RLController` accepts an optional name, so every held-out checkpoint has a unique
  manifest name. The Gate 2B launcher's run spec carries a variant. Gate 2B behaviour is
  unchanged.
- `docs/SPEC_04_STAGE3.md` is bumped to `1.0.1` after the Gate 3A audit and before any
  screening run. S3-24 to S3-36 record the choices the Gate 3A code makes where the spec is
  silent, S3-37 records the ruling on generating sealed traces in four tests and the
  test-open manifest, and S3-38 records the Gate 3A results, including the exit threshold
  −0.3775427372720152. S3-18 now ties `spec_version` to the document's version. No formula,
  budget, rule or acceptance test changes. `rl3/settings.py` reports `1.0.1`, and
  `rl3/tests/check_frozen3.py` pins the new file hash.
- `docs/SPEC_04_STAGE3.md` is bumped to `1.0.2` after the Gate 3B audit. S3-39 to S3-43
  record the choices the Gate 3B work made where the spec is silent, S3-44 records the
  pod-seconds replay, S3-45 records the Gate 3B results and that Stage 3 stopped after
  Gate 3B, and S3-46 records that the step-2 power repeats step 1. No formula, budget,
  rule or acceptance test changes. `rl3/settings.py` reports `1.0.2`, and
  `rl3/tests/check_frozen3.py` pins the new file hash. Gate 3B checkpoints record `1.0.1`
  and load only at `870be2c` to `8dbba42`.
- `README.md` describes Gate 3B: its runs, the selection, the exit rule, the screening scores
  and how to run the campaign.
- `README.md` reports the imitation follow-up and links the paper, and its limitations now
  cover the follow-up.
- Two corrections to the imitation follow-up of 2026-12-16. Its 1.7% gain is an average, not the
  gain "on a typical trace" (the median is 0.6%). The networks cost less than the tuned rule on 277
  of the 420 traces, not 287: ten traces are exact ties. Scores and intervals do not change.
- The paper's contribution list is confirmed by the author and no longer marked "(proposed)".
- The short version of the paper names its author.
- Figure 1 of the paper is redrawn, because labels ran into boxes and lines. It shows the same facts.
- `requirements-rl.txt` pins `torch==2.15.0` again, the version behind every recorded result. An
  automatic update to 2.16.0 (pull request #21) had broken a Stage 2 check. Dependabot now skips torch.

## [stage-1b-frozen] - 2026-11-25

The audited Stage 1A and Stage 1B baseline, committed as `be74326`. These 14 files never
change afterwards. Their development history predates the git repository; the choices made
along the way are recorded in `docs/DECISIONS.md` as IMPL-01 to IMPL-48.

### Added

- Stage 1A: deterministic five-service simulator, safety shield and `ApprovedAction`
  tokens (`sim/config.py`, `sim/env.py`, `sim/shield.py`), specified in
  `docs/SPEC_01_SIMULATOR.md`, with 500 tests and the mutation check
  `tools/mutation_check.py`.
- Stage 1B: seven workloads, three non-RL baselines and a runner that writes JSON
  manifests (`sim/workloads.py`, `sim/baselines.py`, `sim/runner.py`), specified in
  `docs/SPEC_02_BASELINES.md`, with 570 tests.

[Unreleased]: https://github.com/youssefzuaiter/Self-Healing-Kubernetes/compare/stage-1b-frozen...main
[stage-1b-frozen]: https://github.com/youssefzuaiter/Self-Healing-Kubernetes/tree/stage-1b-frozen
