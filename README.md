# Topology-Aware Spatio-Temporal Graph RL Autoscaler for Kubernetes Microservices

[![Tests](https://github.com/youssefzuaiter/Self-Healing-Kubernetes/actions/workflows/tests.yml/badge.svg)](https://github.com/youssefzuaiter/Self-Healing-Kubernetes/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/youssefzuaiter/Self-Healing-Kubernetes?display_name=tag&sort=date)](https://github.com/youssefzuaiter/Self-Healing-Kubernetes/releases/latest)

A deterministic simulator of a five-service microservice application, a safety shield,
three non-RL autoscaling baselines, and a PPO training pipeline for comparing graph-based
and non-graph reinforcement learning autoscalers on it. Every PPO model scored worse than
the three baselines. In an exploratory follow-up, one of those networks (M4), trained to copy
a planner instead, beat a tuned scaling rule by about 1.7% on average, on traffic from the
training generator. On recorded real traffic, in a test fixed in advance, it lost to the same
rule by about 3.8%. **All models are trained and evaluated in simulation only.** A
[test on a small real Kubernetes cluster](cluster/PLAN_CLUSTER.md) is prepared, but no controllers
have been compared on it yet.

## Status

| Stage | Content | State |
|---|---|---|
| 1A | Simulator physics, safety shield, 500 tests | Done, audited, frozen |
| 1B | Workloads, baselines, reproducible runner, 570 tests | Done, audited, frozen |
| 2 | RL ablation ladder: [specification](docs/SPEC_03_RL_TRAINING.md) | Spec `1.0.5`, signed off |
| 2A | RL pipeline, 55 tests, mutation check, throughput benchmark | Done, audited |
| 2B | Tuning: 80 runs, one configuration per model | Done, audited |
| 2C | Final runs and held-out evaluation | 105 final runs done and audited; held-out evaluation run once: [results](results/gate2c/GATE2C_RESULTS_REPORT.md) |
| 3 | Training fixes for over-provisioning: [specification](docs/SPEC_04_STAGE3.md) | Spec `1.0.2`, signed off. Closed after Gate 3B |
| 3A | `rl3/` code, 108 tests, mutation check, diagnostics D1 to D6 | Done, audited |
| 3B | Screening: 30 runs, arm selection, exit rule | Done, audited. Exit rule not met, so Stage 3 stopped after 3B: [report](results/stage3/gate3b/GATE3B_REPORT.md) |
| Follow-up | `headroom/`: a planner, and networks trained to copy it | Exploratory, done. Not a stage, no signed-off specification: [report](headroom/README.md) |
| Follow-up test | The same networks on recorded real traffic and in a changed simulator, 102 tests in `headroom/` | Scored once. The win does not hold on real traffic: [plan](headroom/PLAN_UNFAMILIAR.md), [result](headroom/README.md#test-on-unfamiliar-conditions) |
| Follow-up training | A teacher that expects traffic to move, then training on recorded traffic, 32 more tests | Stopped at its first check. The new teacher did not beat the best simple rule by the required margin, so no network was trained: [plan](headroom/PLAN_REAL_TRAFFIC.md), [result](headroom/README.md#training-on-real-traffic-stopped-at-the-first-check) |
| Second attempt | Networks that learn from a planner that knows the next two minutes of traffic | Nine trial networks trained, 22 more tests. Stopped: the tuned rule beats every setting, so nothing was tested on new recordings: [plan](headroom/PLAN_FORESIGHT.md), [result](headroom/README.md#second-attempt-with-a-teacher-that-knows-the-future-stopped-after-the-trials) |
| Cluster test | Three existing controllers on a small real Kubernetes cluster, against the simulator's predictions, 65 tests in `cluster/` | Checks 1 to 3 passed, check 1 on its one allowed repeat. Traces and predictions locked. No controllers compared yet: [plan](cluster/PLAN_CLUSTER.md), [lock](cluster/cluster_lock.json) |
| Paper | [Full draft](paper/DRAFT.md) and a [short version](paper/euromlsys2027/main.pdf) | Draft, not submitted |

The frozen Stage 1A/1B code is tagged `stage-1b-frozen`. Stage 2 work happened on the
`stage-2-rl` branch and is frozen as the tag `stage-2-frozen` (`8404789`). Stage 3 work
happens on the `stage-3` branch.

## Problem

Scaling one microservice changes the load on the services it calls. Here a Gateway calls
Auth, Catalog and Order, and all three call a Database that cannot scale. New pods take
20 s to boot, scale-downs are blocked for 30 s after a scale-up, and the whole
application shares a 28-pod quota.

The research question: can a policy that sees the call graph and the recent past scale
upstream services while accounting for the downstream bottleneck, the boot delay and the
cost of capacity left over after a burst?

## Approach

### Stage 1A: simulator and safety shield

- **Time:** 1-second substeps, 5 per control step. An episode is 360 control steps
  (30 simulated minutes).
- **Traffic flow:** each completed request calls downstream services with fixed
  multiplicities (Gateway → Auth 1.0, Catalog 0.8, Order 0.2; each → Database). Calls
  arrive one substep later.
- **Queues:** FIFO with 5 age buckets. Work older than 5 s times out, and half of it
  retries. Arrivals beyond queue capacity overflow.
- **Database contention:** Auth, Catalog and Order slow down once the database queue is
  more than 50% full.
- **Replicas:** separate ready, pending and terminating pods. Boot takes 20 s,
  termination 5 s. The quota of 28 pods includes the database pod.
- **Observation:** 9 features per node, a `(5, 9)` array clipped to `[0, 1]`.
- **Action:** a replica change of −1, 0, +1 or +2 for each of the four scalable services.
- **Reward:** the negative of a weighted cost (SLO violation 2.0, failure 5.0,
  resources 0.5, scaling 0.2).
- **Safety shield:** every proposal goes through `env.shield.approve(raw)`. It enforces
  replica bounds, cooldown and the quota, then issues a one-use token bound to that step.
  `env.step()` accepts only that token and re-checks the action itself.

Full formulas: [docs/SPEC_01_SIMULATOR.md](docs/SPEC_01_SIMULATOR.md).

### Stage 1B: workloads, baselines and runner

- **7 workloads:** `constant`, `step_jump`, `gradual_ramp`, `flash_crowd`,
  `burst_and_drop`, `db_bottleneck`, `seeded_bursty_poisson`. Traces are immutable and
  identified by SHA-256.
- **3 baselines:** `static` (never scales), `sim_hpa` (a proportional utilization rule
  inspired by the Kubernetes HPA, not the real HPA) and `tuned_reactive_threshold`.
- **Runner:** runs every controller on every workload and writes one strictly
  JSON-native manifest per run. Each manifest records the config, seed, git commit,
  workload hash and metrics. All inputs are checked before anything runs or is written.

Details: [docs/SPEC_02_BASELINES.md](docs/SPEC_02_BASELINES.md).

### Stage 2A: RL pipeline

Gate 2A implements the pipeline of [SPEC_03](docs/SPEC_03_RL_TRAINING.md) in `rl/`,
without changing any frozen file. It trains nothing beyond smoke runs: tuning (Gate 2B) and
the final runs (Gate 2C) each need separate approval.

- **Models:** M1, M2, M3, M3-self-loop and M4, plus the secondary M3-complete. Each has a
  separate actor and critic, with 52,933 to 54,197 parameters in total, exactly as SPEC_03
  Section 1.8 lists. The GATv2 layer is plain PyTorch over a dense 5 × 5 mask.
- **Shield in the loop:** the policy samples a raw action, the collector calls
  `env.shield.approve` once per step, and the PPO loss scores only the sampled action,
  never the approved one. Step 0 is a forced hold and is excluded from every loss.
- **PPO:** GAE in float64, advantages normalized once per rollout, 5 epochs × 4
  minibatches, and separate gradient clipping for actor and critic. Masked and padded slots
  are removed by indexing, so a NaN stored there cannot reach a loss. M4 trains on 36-step
  chunks that never cross an episode.
- **Data and evaluation:** seeded training, validation and held-out traces with a leakage
  guard, checkpoints with SHA-256 checks, and an adapter that runs a trained policy through
  the frozen `sim/runner.py`.
- **Checks:** 55 acceptance tests in `rl/tests/check_*.py`, run in their own pytest
  process so the frozen suite never imports PyTorch, and a mutation check of the PPO,
  shield, masking, GAE and recurrent code (44 mutants, all caught).
- **Throughput:** the AT-E2E-5 benchmark times the full pipeline for each model on one CPU
  thread: 1,264 to 2,135 environment steps per second on an Apple M2.

### Stage 2B: tuning

Gate 2B trained each primary model with each of the 8 configurations on 2 tuning seeds: 80
runs of 120 iterations, scored on validation traces only.

- **Selected configurations (RL-31):** M1 H7, M2 H6, M3 H8, M3-self-loop H4 and M4 H1.
  M3-complete inherits H8 from M3.
- **Every selection is a near tie:** for each model, the margin to the runner-up is smaller
  than the winner's own difference between the two seeds. Two seeds cannot estimate
  variance, and the selections stand as the rule requires (RL-32).
- **One trivial behaviour scores well:** 33 checkpoints, 9 of them selected, behave alike on
  the validation suite. Each adds a replica to every service until the 28-pod quota binds,
  then holds, and scores −0.263. Gate 2C checks every final checkpoint for this trajectory
  (`CONST-QUOTA`, RL-33).
- **Wall time:** the campaign took 1.92 h with 4 processes, 1.29 times the projection.

### Stage 2C: final runs

The 105 final runs are done and audited. The held-out suite ran once, after the test-open
commit. The findings are in [`results/gate2c/`](results/gate2c/), and the results are
summarized under [Results](#stage-2-held-out-results-exploratory).

- **Scope (RL-34):** 10 seeds for the five primary models and M3-complete (60 runs). On top
  of those come two secondary analyses, kept out of every primary table: `TRUNC-BOOT` for
  M3 and M4 (20 runs) and `GAMMA-1` for the five primary models on 5 seeds (25 runs).
- **Code:** `rl/final.py` runs and verifies the campaign with the Gate 2B launcher and
  records each run's selected and last checkpoint. `rl/const_quota.py` is the RL-33 check.
  `rl/heldout.py` runs the held-out suite, but refuses to start without a committed
  test-open manifest. `rl/analysis.py` computes the Section 5.3 statistics.
- **Runs (RL-44):** all 105 trained at one commit for 360 iterations. 104 ended `completed`
  and 1 `collapsed`; none failed numerically. Two machine shutdowns interrupted 8 runs, which
  restarted from scratch; every checkpoint the interrupted attempts saved matches the rerun's
  byte for byte. Run time was 1.02 times the projection.
- **`CONST-QUOTA` on validation (RL-45):** none of the 203 final checkpoints follows the
  constant scale-to-quota trajectory on every validation episode, unlike the 33 tuning
  checkpoints.
- **Test-open commit (`4f9aa4f`):** `rl/test_open_manifest.json` lists every final
  checkpoint's SHA-256, the selected configurations, the analysis code's SHA-256 and the 25
  held-out traces. No held-out trace was run before it, and tuning closed with it.
- **Held-out evaluation (RL-37):** the selected and last finite checkpoint of all 105 runs,
  the three frozen baselines and the `CONST-QUOTA` reference, on 25 traces: 5,350 episodes in
  one 46-minute run, none invalid, no rerun.

### Stage 3A: training fixes, code only

Stage 2 found that every learned model over-provisions: it costs more than the simple
baselines, mostly in pods. [SPEC_04](docs/SPEC_04_STAGE3.md) tests three training fixes in
simulation, in a new package `rl3/` that reuses Stage 2's functions and leaves `sim/` and
`rl/` untouched:

- **F1, symmetric choices:** a fixed logit mask removes the +2 scale-up, so each service
  chooses among −1, 0 and +1.
- **F2, endpoint-aligned reward:** each training step's reward is divided by `static`'s
  mean cost per step on the same trace. Validation and every statistic keep the frozen
  reward.
- **F3, hold-biased start:** the hold action starts with probability about 0.7.

Gate 3A built the training loop, the five arms (`F0`, `F1`, `F2`, `F12`, `F123`), the seed
ranges, a new 28-trace sealed test suite, the screening and final-run launchers, the power
calculation, the guarded sealed evaluation and the pre-registered analysis. Gate 3A itself
ran no screening or final run, and nothing has run on a sealed trace.

The Gate 3A diagnostics ran on test-range training traces and the 21 validation traces
only. The full numbers are in the [Gate 3A report](results/stage3/gate3a/GATE3A_REPORT.md).

- **D3:** with no fix and the Stage 2 seed scheme, `rl3` reproduces Stage 2 training
  exactly for both models: the same weights and the same validation scores.
- **D4:** the exit threshold is −0.3775, which is `sim_hpa`'s validation score of −0.4275
  plus 0.05. None of the 20 Stage 2 selected checkpoints is below it, and M4's mean is
  −0.2935.
- **D1:** a uniform random policy reaches the 28-pod quota at step 7 (median) with 4
  choices and at step 16 with F1's 3 choices. F1 slows the drift but does not remove it.
- **D6:** at 4 processes, Gate 3B projects to 3.5 hours. Gate 3C projects to 2.4 to 5.9
  hours at N = 15, depending on which arms are selected.

### Stage 3B: screening

Gate 3B trained both Stage 3 models, M4 and M3-self-loop, with each of the five arms and
three training seeds, 360 iterations per run. Each run is scored by its best checkpoint's
`S_val` on the 21 validation traces. All 30 runs completed, none collapsed or failed
numerically, and nothing had to be restarted. The campaign took 3 h 10 min at 4 processes,
0.90 of the approved projection.

- **Selection:** M3-self-loop with F123 had the lowest mean score, −0.3253, and became the
  primary pair. M4's best arm was F0, with no fix, at −0.2998.
- **Exit rule:** Stage 3 continues only if the primary pair's mean is below −0.3775,
  `sim_hpa`'s validation score plus 0.05. At −0.3253 it is not, so **Stage 3 stops after
  Gate 3B**. The sealed suite stays unspent, and the screening findings are exploratory.
- **Critic:** in every arm with F2, the critic explained less of the return variance than
  in F0: 0.18 to 0.20 lower for M4 and 0.28 to 0.30 lower for M3-self-loop.
- **Pod-seconds:** a descriptive replay of the 30 selected checkpoints on the same 21
  traces (S3-44) shows the fixes did not remove over-provisioning. 28 of the 30 runs use
  more pod-seconds than `tuned_reactive_threshold`, and 29 more than `sim_hpa`. See the
  [note](results/stage3/podseconds/STAGE3_PODSECONDS.md).

The Gate 3B checkpoints record SPEC_04 `1.0.1`. From `1.0.2` on, `rl3` refuses to load
them, so replay them at `8dbba42`, and do not run the screening launcher on their
campaign directory.

The full numbers are in the [Gate 3B report](results/stage3/gate3b/GATE3B_REPORT.md).

### Follow-up: copying a planner

This work came after Stage 3 and asks whether the network or its PPO training was at fault.
It lives in `headroom/` and changes no frozen file.

- **Planner:** at each step it assumes that traffic stays at the last interval's mean, tries
  every joint action in an exact copy of the simulator, and lets an HPA rule finish the
  lookahead. It cannot see future traffic.
- **Imitation:** M4 keeps its Stage 2 architecture and observation. It drives the simulator on
  training traces, the planner prices the actions at each state it reaches, and the network
  learns to pick the cheap ones (DAgger). At run time it sees only its normal observation.
- **Second round:** the first three networks did worst when traffic settled just below the
  database's limit. Three new ones were trained with half of their episodes of that kind.
- **Opponent:** an HPA rule tuned on 210 other traces, the best of 1,388 settings.
- **Test on unfamiliar conditions:** ten networks of the second kind (three from before and seven
  new) met the same rule on 255 half-hour windows of recorded traffic, from the 1998 World Cup web
  site and from Azure Functions in 2019. The [plan](headroom/PLAN_UNFAMILIAR.md) and a lock on every
  file that can change a score were public before the one scoring run.

Details: [headroom/README.md](headroom/README.md).

## Results

### Stage 1B baselines

Total episode reward for each baseline on each workload. Higher is better; every value is
negative because it is a cost. Rewards come from `python -m sim.runner` at commit
`be74326` with default settings. The best value in each row is in bold.

| Workload | `static` | `sim_hpa` | `tuned_reactive_threshold` |
|---|---:|---:|---:|
| constant | −57.86 | **−52.52** | **−52.52** |
| step_jump | −4099.87 | −4069.89 | **−4007.37** |
| gradual_ramp | −3861.33 | **−2702.69** | −2720.83 |
| flash_crowd | **−415.10** | −433.86 | −431.70 |
| burst_and_drop | **−700.74** | −715.84 | −710.98 |
| db_bottleneck | −1653.44 | −1543.36 | **−1542.73** |
| seeded_bursty_poisson | −2407.53 | **−2275.33** | −2287.59 |

- On `flash_crowd` and `burst_and_drop` the scaling baselines cost more than never
  scaling. A phase analysis showed that both reach the 28-pod quota before the first
  extra pod they requested is ready.
- The database limits the whole application to about 333 requests/s when every call is
  made (0.9 database calls per request, 300 calls/s capacity). Extra upstream capacity
  beyond that changes where requests queue and fail, not how many are served.
- Latency and failure are modeled proxies from the simulator, not measurements from a
  real system.

### Stage 2 held-out results (exploratory)

From the [Gate 2C results report](results/gate2c/GATE2C_RESULTS_REPORT.md). The campaign is
exploratory: there is no power calculation, so nothing here is confirmatory, and no test
asserts that one model beats another. The unit is the training seed (n = 10). The endpoint
S is the mean over the 7 canonical traces of ln(cost / `static` cost), so **lower is
better** and `static` scores 0.

| Controller | Canonical S, mean over 10 seeds |
|---|---:|
| M1 flat MLP | +0.153 |
| M2 flat MLP, 8 steps | +0.164 |
| M3 GATv2 | +0.137 |
| M3-self-loop | +0.090 |
| M4 GATv2 + GRU | +0.088 |
| M3-complete (secondary) | +0.107 |
| `static` | 0 |
| `sim_hpa` | −0.074 |
| `tuned_reactive_threshold` | −0.077 |

- **Primary family (Holm over two tests, α = 0.05).** `D_msg` = S(M3) − S(M3-self-loop) =
  +0.047, 95% CI [+0.008, +0.086], Holm-adjusted p = 0.023. `D_rec` = S(M4) − S(M3) =
  −0.049, 95% CI [−0.083, −0.015], Holm-adjusted p = 0.019. Holm rejects a zero mean
  difference for both. M3, with message passing, had the higher S of the pair on 9 of 10
  seeds; M4 had a lower S than M3 on 9 of 10 seeds. `D_rec` is not a pure test of
  recurrence: fusion order and hidden width also differ.
- **Baselines (descriptive).** On the canonical suite every learned model's S was higher
  than every frozen baseline's: all 18 one-sample intervals lie above 0. The learned models
  kept far more pods running, about 41,000 to 50,000 pod-seconds per episode against about
  16,000 for `static` and 28,000 to 29,000 for the scaling baselines. The baselines were not
  tuned on the RL training distribution.
- **Generalization suite (18 traces, descriptive).** Learned means range from +0.005 to
  −0.021; `sim_hpa` scores −0.045 and `tuned_reactive_threshold` −0.049.
- **`CONST-QUOTA`.** No learned checkpoint follows the constant scale-to-quota trajectory on
  every held-out episode; 202 of 210 entries match it on none. The reference itself scores
  +0.154 on the canonical suite.

### Stage 3B screening (exploratory, validation traces)

From the [Gate 3B report](results/stage3/gate3b/GATE3B_REPORT.md). Each cell is the mean
`S_val` over training seeds 13_000 to 13_002, with the sample SD in brackets. A run's
`S_val` is its best of 19 checkpoints on the 21 validation traces. Those traces also chose
the arms, so the scores are optimistic. Lower is better, and `static` scores 0.

| Arm | M4 GATv2 + GRU | M3-self-loop |
|---|---:|---:|
| F0, no fix | **−0.2998** (0.0178) | −0.2974 (0.0150) |
| F1, symmetric choices | −0.2886 (0.0245) | −0.3155 (0.0276) |
| F2, endpoint-aligned reward | −0.2787 (0.0239) | −0.2985 (0.0238) |
| F12 | −0.2666 (0.1433) | −0.3072 (0.0356) |
| F123 | −0.2095 (0.1735) | **−0.3253** (0.0145) |
| `sim_hpa` | −0.4275 | −0.4275 |
| `tuned_reactive_threshold` | −0.3980 | −0.3980 |
| Exit threshold | −0.3775 | −0.3775 |

The best arm per model is in bold. Neither is below the exit threshold, and every arm
scored worse than both baselines on average.

### Imitation follow-up (exploratory, new traces)

From the [follow-up report](headroom/README.md). Every controller was scored on the same 420
new traces, 60 per traffic type. S is the mean over these traces of ln(cost / `static` cost),
so lower is better. The gap is S minus the tuned rule's S, with its standard error over traces
in brackets.

| Controller | S | Gap to the tuned rule | SLO + failure cost | Pod-seconds |
|---|---:|---:|---:|---:|
| Planner (the teacher) | −0.5378 | −0.0343 (0.0045) | 1,348.4 | 24,052 |
| **M4 copying the planner, second round (3 runs)** | **−0.5202** | **−0.0167** (0.0028) | 1,360.3 | 24,542 |
| M4 copying the planner, first round (3 runs) | −0.5179 | −0.0144 (0.0029) | 1,362.1 | 24,985 |
| Tuned HPA rule | −0.5035 | reference | 1,360.3 | 25,778 |
| `sim_hpa` | −0.5014 | +0.0021 (0.0036) | 1,356.2 | 27,877 |
| `tuned_reactive_threshold` | −0.4661 | +0.0374 (0.0063) | 1,354.7 | 32,039 |
| M4 trained with PPO (Stage 2, 10 runs) | −0.3694 | +0.1341 (0.0119) | 1,360.5 | 44,403 |

- **The same network wins or loses depending on how it is trained.** Copying the planner, it
  costs about 1.7% less than the tuned rule on average (median 0.6%), with the same SLO + failure
  cost and 4.8% fewer pod-seconds. Trained with PPO, it uses 72% more pod-seconds than the
  rule. The PPO row was added after the others were judged.
- **The gain is small and uneven.** Summed over all traces, cost falls by only 0.3%. The gap is
  largest at constant load (−0.0919), and on bursty Poisson traffic the networks lose to the
  rule (+0.0132).
- **What it does not show.** The traces come from the training generator, and the win does not
  carry over to real traffic (next section). The planner knows the simulator exactly, which a real
  cluster would not offer. The rule for calling a win was written before these traces were scored,
  but it reached this repository only with the results.

### The same networks on real traffic (plan fixed in advance)

Ten imitation networks and the same tuned rule on 255 windows of recorded traffic, replayed in the
simulator. D is the networks' S minus the tuned rule's, so above 0 means that the networks lose.

| Controller | S | SLO + failure cost | Pod-seconds |
|---|---:|---:|---:|
| `sim_hpa` | −0.6043 | 2,213.9 | 32,998 |
| **Tuned HPA rule** | **−0.5789** | 2,219.5 | 31,121 |
| `tuned_reactive_threshold` | −0.5776 | 2,226.5 | 36,016 |
| **M4 copying the planner (10 runs)** | **−0.5419** | 2,226.5 | 30,037 |
| Planner (the teacher) | −0.4212 | 2,245.6 | 30,393 |
| M4 trained with PPO (Stage 2, 10 runs) | −0.4098 | 2,221.0 | 44,173 |

| Comparison | D | Interval | Result |
|---|---:|---|---|
| **Real traffic, against the tuned rule** | **+0.0370** | [+0.0148, +0.0591] | **The win does not hold** |
| Real traffic, against a rule retuned on real traffic | +0.0647 | [+0.0341, +0.0954] | behind |
| New generated traffic, simulator unchanged | −0.0124 | [−0.0242, −0.0005] | ahead |
| Pods boot in 40 s instead of 20 s | +0.0093 | [−0.0117, +0.0304] | unclear |
| All services at 80% speed | −0.0168 | [−0.0244, −0.0093] | ahead |
| 25% more database calls | +0.0025 | [−0.0171, +0.0222] | unclear |
| 20% fewer database calls | −0.0164 | [−0.0414, +0.0086] | unclear |

- **On real traffic the simple rules win.** The networks cost about 3.8% more than the tuned rule on
  average. All ten lose, and the two other scaling rules also score better than they do.
- **A minority of windows causes the loss.** The networks are cheaper on 164 of the 255 windows, but
  on 36 they cost over 10% more. There they run too few pods. Their teacher is weak on the same
  windows.
- **The earlier win repeats on generated traffic**, and it survives slower pods.
- The intervals cover days or function owners, and the networks. They are 95% intervals, and 98.75%
  for the four changed settings.

## How to run

### Stage 1A and 1B

The tests pass on Python 3.11, 3.12 and 3.13. `requirements.txt` pins Gymnasium 1.4.0,
pytest 9.2.0 and NumPy 2.5.5, or NumPy 2.4.6 on Python 3.11, because 2.5.5 needs 3.12 or
later. Create the environment outside the repository or in `.venv/`, which `.gitignore`
excludes. Any other untracked file makes the runner record the working tree as `dirty`.

```bash
python3 -m venv ~/.venvs/autoscaler
source ~/.venvs/autoscaler/bin/activate
pip install -r requirements.txt
```

Run the test suite. Expected: `1070 passed`.

```bash
python -B -m pytest -p no:cacheprovider
```

GitHub Actions runs the same command on Ubuntu with Python 3.11, 3.12 and 3.13 for every
push to `main` or `stage-2-rl` and for every pull request
([`.github/workflows/tests.yml`](.github/workflows/tests.yml)). It installs only
`requirements.txt` and runs only this frozen suite; the Stage 2 tests and both mutation
checks run locally.

Print the benchmark table above:

```bash
python -B -m sim.runner
```

Write the 21 JSON manifests (3 controllers × 7 workloads) to a directory outside the
repository. Existing manifest files are never overwritten.

```bash
python -B -m sim.runner --output-dir ~/autoscaler-manifests
```

Run the mutation check, which edits a temporary copy of the code 156 ways and confirms
the tests catch every change. Exit code 0 means every mutant was caught. It takes about
9 minutes on an Apple M2.

```bash
python tools/mutation_check.py
```

### Stage 2

`requirements-rl.txt` repeats the frozen pins and adds `torch==2.15.0`, used on CPU only.
It needs Python 3.11 or later: Python 3.10 is unsupported by its pinned NumPy versions.
Stage 2 was verified only on macOS arm64 with Python 3.13.

```bash
pip install -r requirements-rl.txt
```

Run the 110 Stage 2 tests in their own process. Expected: `110 passed`, in about 4.5
minutes on an Apple M2.

```bash
python -B -m pytest -v -p no:cacheprovider -o python_files='check_*.py' rl/tests
```

Run the Stage 2 mutation check. It edits a temporary copy of `sim/` and `rl/` 54 ways and
takes about 40 minutes on an Apple M2 with 4 parallel jobs. Exit code 0 means every mutant
was caught.

```bash
python -B rl/mutation_check.py
```

Train every model for 2 iterations on 2 environments as a smoke test (about 10 seconds), or
run the AT-E2E-5 throughput benchmark: 10 iterations of each primary model, about 3
minutes. Both write checkpoints and logs only under the directory you give, which must be
outside the repository. Neither overwrites anything, so use a new directory each time.

```bash
python -B -m rl.train smoke --output-dir ~/autoscaler-rl-smoke
```

```bash
python -B -m rl.train benchmark --output-dir ~/autoscaler-at-e2e-5
```

### Stage 3

Stage 3 uses the same environment as Stage 2. Run the 108 Stage 3 tests in their own
process. Expected: `108 passed`, in about 7 minutes on an Apple M2, because they also run
the frozen and Stage 2 suites in their own processes.

```bash
python -B -m pytest -q -p no:cacheprovider -o python_files='check_*.py' rl3/tests
```

Run the Stage 3 mutation check. It edits a temporary copy of `sim/`, `rl/` and `rl3/` 23
ways and takes about 13 minutes on an Apple M2 with 4 parallel jobs. Exit code 0 means
every mutant was caught.

```bash
python -B rl3/mutation_check.py
```

Train every model and arm for 2 iterations on 2 environments as a smoke test, or run the
diagnostics of SPEC_04 Section 7. Both write only under the directory you give, which must
be outside the repository and new.

```bash
python -B -m rl3.train smoke --output-dir ~/autoscaler-stage3-smoke
```

```bash
python -B -m rl3.diagnostics all --output-dir ~/autoscaler-stage3-diagnostics
```

Run the Gate 3B screening campaign: 30 runs of 360 iterations. It needs a clean commit and
an output directory outside the repository. It took 3 h 10 min at 4 processes on an Apple
M2, including 31 minutes of `static` replays for F2 before the first run. If it is
interrupted, the same command resumes it.

```bash
python -B -m rl3.launcher screening --output-dir ~/autoscaler-stage3-screening --processes 4
```

Then select the arms and the primary pair, apply the exit rule and compute N. This writes
`gate3b_selection.json` in the campaign directory, once.

```bash
python -B -m rl3.launcher select-screening --output-dir ~/autoscaler-stage3-screening
```

### Follow-up

The follow-up uses the Stage 2 environment and a C compiler (`cc`). Run its 156 tests in their
own process. Expected: `156 passed`, in about 6 minutes on an Apple M2.

```bash
python -B -m pytest -q -p no:cacheprovider -o python_files='check_*.py' headroom
```

The training and scoring commands are in [headroom/README.md](headroom/README.md#running-it).

## Project structure

```
CLAUDE.md                         rules for the AI coding assistant
docs/SPEC_01_SIMULATOR.md         Stage 1A simulator specification
docs/SPEC_02_BASELINES.md         Stage 1B workloads, baselines and runner
docs/DECISIONS.md                 48 implementation decisions (IMPL-01 to IMPL-48)
docs/SPEC_03_RL_TRAINING.md       Stage 2 specification
docs/SPEC_04_STAGE3.md            Stage 3 specification
results/gate2c/                   Gate 2C reports, held-out results and analysis
results/stage3/gate3a/            Gate 3A report and diagnostics D1 to D6
results/stage3/gate3b/            Gate 3B report, screening selection and campaign log
results/stage3/podseconds/        Stage 3 pod-seconds replay: script, summary and note
sim/config.py                     frozen, validated SimulatorConfig
sim/env.py                        MicroserviceMeshEnv: physics, lifecycle, reward
sim/shield.py                     action conversion, arbitration, ApprovedAction tokens
sim/workloads.py                  the 7 workload generators
sim/baselines.py                  BaseController and the 3 baselines
sim/runner.py                     benchmark runner and JSON manifests
tests/test_stage1a_physics.py     Stage 1A tests
tests/test_stage1b_baselines.py   Stage 1B tests
tools/mutation_check.py           reproducible mutation check
rl/settings.py                    frozen Stage 2 settings, budgets and model specs
rl/graph.py                       call graph and edge masks
rl/models.py                      GATv2 layer, actors and critics
rl/policy.py                      factored categorical policy
rl/collector.py                   rollouts with the shield in the loop
rl/ppo.py                         GAE, PPO losses, recurrent minibatches
rl/workloads.py                   training, validation and held-out traces
rl/seeds.py                       disjoint seed ranges
rl/checkpoint.py                  checkpoints and their hashes
rl/controllers.py                 adapter that runs a policy in sim/runner.py
rl/train.py                       training, smoke run and AT-E2E-5 benchmark
rl/evaluate.py                    validation score
rl/stats.py                       statistical tests for the final comparison
rl/tune.py                        Gate 2B tuning launcher and configuration selection
rl/final.py                       Gate 2C final-run launcher and final checkpoint selection
rl/const_quota.py                 CONST-QUOTA check (RL-33)
rl/heldout.py                     held-out evaluation, after the test-open commit only
rl/analysis.py                    held-out statistics (Section 5.3)
rl/mutation_check.py              Stage 2 mutation check
rl/tests/check_*.py               the 110 Stage 2 tests
rl3/settings.py                   Stage 3 settings: models, arms, seeds, test constants
rl3/arms.py                       F1 mask and F3 hold bias on Stage 2 agents
rl3/reward.py                     F2 training reward and the static-cost cache
rl3/seeds.py, rl3/workloads.py    Stage 3 seed ranges, training draws and the sealed suite
rl3/controllers.py                Stage 3 adapter (schema 3.0.0)
rl3/checkpoint.py                 checkpoint loading with the arm re-applied
rl3/train.py                      Stage 3 training, smoke run and D6 benchmark
rl3/launcher.py                   Gate 3B launcher and screening selection
rl3/selection.py, rl3/power.py    selection rules, exit rule, power calculation and N
rl3/final.py                      Gate 3C final runs, selection and test-open manifest
rl3/sealed.py                     sealed evaluation, after the test-open commit only
rl3/analysis.py                   primary test, secondary intervals and guards
rl3/diagnostics.py                Gate 3A diagnostics D1 to D5
rl3/mutation_check.py             Stage 3 mutation check
rl3/tests/check_*.py              the 108 Stage 3 tests
headroom/                         follow-up: planner, imitation training, tests and results
cluster/                          cluster test: plan, code, tests, lock and the results of checks 1 to 3
paper/                            paper drafts, figures and the scripts that check their numbers
requirements.txt                  pinned direct dependencies
requirements-rl.txt               Stage 2 pins: the frozen three plus torch
.github/workflows/tests.yml       CI: the test suite on Python 3.11 to 3.13
.github/pull_request_template.md  checklist pre-filled into new pull requests
.github/ISSUE_TEMPLATE/           forms for bugs, spec problems and Stage 2 tasks
.github/dependabot.yml            weekly dependency update pull requests
LICENSE                           MIT licence
CONTRIBUTING.md                   rules and checks for contributors
CODE_OF_CONDUCT.md                Contributor Covenant 2.0
SECURITY.md                       how to report a vulnerability privately
CHANGELOG.md                      notable changes, by milestone
CITATION.cff                      how to cite this repository
```

## How the work was done

The project was built in stages. Each stage started from a written specification, and an
independent audit had to approve it before the next one began. Every choice the Stage 1
specifications left open is recorded in [docs/DECISIONS.md](docs/DECISIONS.md); Stage 2
choices belong in [SPEC_03 Section 7.1](docs/SPEC_03_RL_TRAINING.md).

1. **Stage 1A:** built the simulator, shield and tests from the specification
   (IMPL-01 to IMPL-29).
2. **Corrective audit:** floored failure ratios at a denominator of 1, added validation for
   every config field, and added the mutation check (IMPL-30 to IMPL-32).
3. **Stage 1B:** added workloads, baselines and the runner (IMPL-33 to IMPL-41).
4. **Stage 1B audits:** made workload traces truly immutable, made manifest writing safe
   against overwrites and partial output, read the git state once per run, rejected
   numbers too large for a float and anything that is not JSON-native, and checked every
   input before running (IMPL-42 to IMPL-48).
5. **Freeze:** committed the 14 audited files and tagged them `stage-1b-frozen`.
6. **Stage 2 specification:** drafted
   [SPEC_03](docs/SPEC_03_RL_TRAINING.md)
   and revised it through four release candidates after a dual audit, then signed it off
   as version 1.0.0.
7. **Gate 2A:** built the Stage 2 pipeline in `rl/` with 55 acceptance tests, a mutation
   check and the AT-E2E-5 throughput benchmark. The frozen suite passed before and after
   PyTorch was installed, and all Stage 2 checks were re-run on the final code. The
   choices Gate 2A made where SPEC_03 was silent were then recorded in SPEC_03 1.0.1
   (RL-16 to RL-30).
8. **Gate 2B:** recorded the tuning score and selection rule in SPEC_03 1.0.2 (RL-31), then
   ran the 80 tuning runs from a clean commit. One stop and restart is logged as 4
   infrastructure incidents.
9. **Gate 2B audit:** a read-only diagnostic of the repeated −0.263 score found one
   constant trajectory behind 33 checkpoints. SPEC_03 1.0.3 records the audit (RL-32), the
   `CONST-QUOTA` check (RL-33) and the Gate 2C scope (RL-34).
10. **Gate 2C code:** built the final-run, held-out and analysis code with its tests and
    mutants, before any final run. The choices it makes where SPEC_03 is silent were
    approved and recorded in SPEC_03 1.0.4 (RL-35 to RL-43) before the runs.
11. **Gate 2C final runs:** ran the 105 runs from a clean commit. Two machine shutdowns
    interrupted 8 runs, which restarted from scratch and reproduced their interrupted
    attempts exactly. SPEC_03 1.0.5 records the runs (RL-44) and the validation `CONST-QUOTA`
    check (RL-45) before the test-open commit.
12. **Gate 2C held-out evaluation:** committed the test-open manifest, then ran the held-out
    suite once from that clean commit and the Section 5.3 analysis on its results. The
    reports and result files are in `results/gate2c/`.

## Stage 2 plan

The specification defines five primary PPO models trained on the frozen simulator with
identical data, parameter budgets (about 53,000) and tuning effort:

| Model | Inputs | Purpose |
|---|---|---|
| M1 flat MLP | current observation | feedforward floor |
| M2 flat MLP | last 8 observations | history without a graph |
| M3 GATv2 | last 8 observations, call graph | graph message passing |
| M3-self-loop | same as M3, self-loops only | M3 without message passing |
| M4 GATv2 + GRU | current observation, recurrent state | recurrent memory |

The two primary questions are M3 against M3-self-loop (does message passing help?) and
M4 against M3 (does recurrence beat a fixed window?). The shield stays in the loop during
training. The campaign is labelled exploratory, because no power calculation exists.

Gate 2A's AT-E2E-5 benchmark projects how long the remaining gates would take on the Apple
M2 it ran on. These are estimates, not guarantees, and each gate needs approval first.

| Gate | Runs | Serial | 5 processes in parallel |
|---|---|---:|---:|
| 2B tuning | 80 × 120 iterations | 5.9 h | 1.2 h |
| 2C, 5 seeds per model | 30 × 360 iterations | 6.6 h | 1.3 h |
| 2C, 10 seeds per model | 60 × 360 iterations | 13.2 h | 2.6 h |

The parallel figures assume every process keeps its single-process speed, which is a best
case. Five processes is the limit set by the 2.2 GiB of memory free during the benchmark.
On the M2's four performance cores alone the figures become 1.5 h, 1.7 h and 3.3 h.

## Limitations

- **Simulation only:** there is no Kubernetes integration, and latency and failure are
  modeled proxies.
- **Exploratory, one evaluation:** the held-out results come from one run of 25 traces with
  10 training seeds per model and no power calculation. They describe this simulator and
  its default configuration only.
- **Learned models cost more than the baselines:** on the canonical suite every learned
  model had a higher S (cost relative to `static`) than all three frozen baselines, so
  nothing here shows a PPO-trained controller autoscaling better than the simple rules.
- **The follow-up's win is limited to generated traffic:** on recorded real traffic the same kind of
  network loses to the tuned rule. That test covers two recordings, scaled to fit this simulator.
  The follow-up had no signed-off specification, and the sealed suite was not used.
- **Stage 3 stopped at screening:** no training fix brought the primary pair below the
  Gate 3B exit threshold on the validation traces. The sealed suite was never used, and no
  Stage 3 result is confirmatory.
- **Large outputs kept outside:** checkpoints and per-episode manifests are not in the
  repository; `results/gate2c/README.md` lists what is.
- **Default config:** results and the Stage 2 analysis assume the default configuration.
- **Untested platforms:** only macOS was tested, and Stage 2 only on macOS arm64 with
  Python 3.13. Python 3.10 is not supported by the pinned NumPy versions.
- **Stage 2 not in CI:** GitHub Actions runs only the frozen suite, not the Stage 2 tests
  or either mutation check.
- **Partial pinning:** `requirements.txt` and `requirements-rl.txt` pin only the direct
  dependencies, not the packages they pull in.
- **Stale SPEC_03 header:** its opening lines still say no Stage 2 code exists. Versions
  1.0.1 to 1.0.5 left them unchanged.
- **Stale `CLAUDE.md`:** it still says the current stage is 1A and forbids PyTorch, but it
  is a frozen file. The Gate 2A authorization overrides it for `rl/` and
  `requirements-rl.txt`.
- **Diagnostics script:** the phase analysis behind the quota timing in Results came from
  a script that is not in the repository.

## License

MIT. See [LICENSE](LICENSE).

## Credits

Implementation written with Claude Code, an AI coding assistant, working from stage-gated
specifications and independent audits.
