# Headroom check and imitation pilot

Exploratory work after Stage 3. It is not a stage, changes no frozen file, and reads no
held-out or sealed trace except to check that training traces differ from them.

Scores are the validation score of SPEC_03 Section 4.2: the mean over traces of
ln(cost / cost of the static baseline). Lower is better.

## Headroom check

How much better than the simple rules could a controller be? `fast.c` is a fast copy of the
frozen simulator. `check_headroom.py` holds it to the original, and every searched result is
replayed through the original.

| Controller, 21 validation traces | Score |
|---|---|
| HPA rule, target 0.70 (the Stage 1B baseline) | -0.4275 |
| HPA rule, target 0.75 (tuned on these traces) | -0.4494 |
| Planner that cannot see the future, tuned on these traces | -0.4875 |
| The same planner, tuned on the other 20 traces each time | -0.4629 |
| Best schedule found with all future traffic known | -0.5734 |

- The planner assumes traffic stays at the last interval's mean, tries every action in the
  simulator, and lets the HPA rule finish each lookahead. It knows the simulator exactly.
- The last row is a search result, so the true optimum may be lower. No online controller can
  be expected to reach it, because it knows the traffic in advance.

## Imitation pilot

A Stage 2 network drives the simulator on training traces, the planner prices every action at
each state it reaches, and the network learns to pick the cheap ones (DAgger). When it runs,
the network sees only the normal observation.

Rules fixed on 2026-12-15, before any pilot network was scored on validation:

1. Settings are chosen on 70 development traces (seeds 910,000,000 onwards) only.
2. Three new runs (0, 1 and 2) are trained with those settings. The last network of each run is
   used; no checkpoint is picked.
3. Validation is scored once, after all three are trained.
4. The pilot passes if the mean validation score is below -0.4494, the tuned HPA rule's score.
   That rule was tuned on the validation traces and the networks were not, which favours the rule.

Passing would justify a new specification and one use of the sealed suite. It is not a
confirmed result: the validation traces have been used many times in this project.

Trials on the development traces (one run each, last network). The first trial, with expected
extra cost as its only loss, led to the tie-aware copying loss used in all the others.

| Controller, 70 development traces | Score |
|---|---|
| HPA rule, target 0.75 (the best of 0.60 to 0.90) | -0.4606 |
| Teacher: planner that cannot see the future, lookahead 24, base target 0.9 | -0.5152 |
| M2, expected extra cost only | -0.3782 |
| M2 | -0.4723 |
| **M4 (chosen)** | **-0.4935** |
| M4, teacher that knows the future, copying weight 0.2 | -0.4652 |

M2 with the future-knowing teacher was stopped after 9 of 12 rounds (-0.4259 at that point).
M3 was not tried.

### Result, 2026-12-16

The first attempt was cut off by a shutdown in round 7, before any network was saved or scored.
The restart used the same code and seeds and repeated the logged rounds exactly.

| Controller, 21 validation traces | Score |
|---|---|
| Run 0 / run 1 / run 2 | -0.4584 / -0.4622 / -0.4581 |
| **Mean of the three networks** | **-0.4595** |
| Pass mark: HPA rule, target 0.75 | -0.4494 |

**Passed under rule 4, by 0.0101 (about 1% lower cost).** The margin is too small to call a win:

- It is half the standard error over traces (0.0205).
- It comes from the three constant-traffic traces. On the other 18 the networks and the rule
  tie (difference +0.0006).
- The networks lose on two of the three burst-and-drop traces (+0.052 and +0.095), where the
  planner they learned from loses too.

## Fine-tuning with PPO

Each pilot network is trained further with Stage 2's PPO code (`finetune.py`) on new training
traces: 10 iterations for the critic alone, then 60 for both, 14 episodes each.

Six settings were tried, one run each, all starting from pilot run 0 (-0.4840 on these traces):

| Setting, 70 development traces | Score |
|---|---|
| Step size 1e-4 | -0.4838 |
| **Step size 3e-4 (chosen)** | **-0.4970** |
| 3e-4 with entropy bonus 0.001 | -0.4958 |
| 3e-4 with discount 0.95 | -0.4935 |
| 1e-3 | -0.4458 |
| 1e-3 with clip range 0.2 | -0.4466 |

One run per setting cannot separate the three 3e-4 variants.

Rules fixed on 2026-12-16, before any fine-tuned network was scored on validation:

1. All three pilot networks are fine-tuned with the chosen setting, each on its own new traces.
   The last network of each run is used.
2. Validation is scored once, after all three are done.
3. Fine-tuning **helped** if the mean validation score is below -0.4595, the pilot's score.
4. The networks **clearly beat** the tuned HPA rule only if their mean difference from it is at
   least two standard errors over traces below zero. Without that, the sealed suite stays closed.

### Result, 2026-12-16

| Controller | 21 validation traces | 70 development traces |
|---|---|---|
| Pilot networks, mean of three | -0.4595 | -0.4813 |
| **Fine-tuned networks, mean of three** | **-0.4600** (-0.4600, -0.4602, -0.4596) | **-0.4818** |
| HPA rule, target 0.75 | -0.4494 | -0.4606 |

- **Rule 3 is met only on paper.** The change is -0.0004 with a standard error of 0.0009: no
  measurable effect. The trial's gain on run 0 (-0.0130) did not repeat: the final run 0, on
  other training traces, gained 0.0023.
- **Rule 4 is not met.** The difference from the HPA rule is -0.0105 with a standard error of
  0.0204. The sealed suite stays closed.

Looking for the cause afterwards: five of the 70 development traces end with traffic at 300 to
345 req/s, next to the Database's limit of about 333. There the networks cost more than the rule
(mean +0.231); on the other 65 they cost less (mean -0.041, standard error 0.013). On the three
traces replayed in detail (validation 0, development 8 and 36), the networks let a Database
queue of 660 to 1,180 build up within 50 to 100 seconds of the load arriving. At the same
moments the planner they were trained on had a queue of about 300 or less. So this looks like a copying error in a rare situation. This split was chosen
after seeing the results, so it is an explanation to test, not a result.

## Retraining with more traffic near the Database limit

`retrain.py` repeats the pilot's method with a different training mix. "Near-limit" means the
highest one-minute mean is between 295 and 340 req/s. About 5% of the usual draws are like that.

Settings and the HPA rule were tuned on 210 new development traces (seeds 911,000,000 onwards).
The rule is the best of 1,388 settings there: targets 0.85 / 0.75 / 0.85 / 0.85 (Gateway, Auth,
Catalog, Order), tolerance 0.10.

| 210 new development traces | Score | Against the tuned rule | Near-limit traces (9) |
|---|---|---|---|
| Tuned HPA rule | -0.5617 | | |
| HPA rule, target 0.75 | -0.5486 | +0.0131 | -0.091 |
| Planner | -0.5997 | -0.0380 | -0.249 |
| Pilot networks, mean of three | -0.5780 | -0.0163 | -0.002 |
| 84 usual episodes per round, 0 near-limit | -0.5819 | -0.0202 | -0.029 |
| 56 usual, 28 near-limit | -0.5802 | -0.0185 | -0.049 |
| **42 usual, 42 near-limit (chosen)** | -0.5815 | -0.0198 | -0.074 |

The three mixes cannot be told apart overall (one run each). The chosen one did best near the
limit. There, the planner's advantage comes partly from one early decision: it holds back Auth
or Order so that less traffic reaches the Database. Which service to hold back flips within a few
req/s, and the networks copy that badly even with half of their training near the limit.

Rules fixed on 2026-12-16, before any controller was scored on the check traces:

1. Three new networks (runs 3, 4 and 5) are trained with the chosen mix. The last network of each
   run is used.
2. They are judged once, on 420 check traces (seeds 930,000,000 onwards, 60 of each traffic type)
   that nothing has used before.
3. The networks **beat the rule** if their mean score is below the tuned HPA rule's by at least
   two standard errors over traces.
4. Retraining **helped** if they are below the pilot networks by at least two standard errors.

The check traces come from the same generator as the training traces, so this says nothing about
other kinds of traffic. The sealed suite stays closed either way.

### Result, 2026-12-16

| 420 check traces | Score |
|---|---|
| Planner | -0.5378 |
| **New networks, mean of three** (-0.5175, -0.5203, -0.5230) | **-0.5202** |
| Pilot networks, mean of three (-0.5206, -0.5198, -0.5133) | -0.5179 |
| Tuned HPA rule | -0.5035 |
| HPA rule, target 0.70 | -0.5014 |
| HPA rule, target 0.75 | -0.4990 |
| Threshold rule | -0.4661 |

- **Rule 3 is met: the networks beat the tuned HPA rule.** The difference is -0.0167 with a
  standard error of 0.0028, about 1.7% lower cost on a typical trace. All three networks beat
  it, and so did all three pilot networks.
- **Rule 4 is met, barely: -0.0023 with a standard error of 0.0011.** That error covers the
  traces, not the luck of each training run, and the two groups' scores overlap.
- **All of that gain is near the Database limit**, where it was aimed. On the 29 near-limit
  traces the new networks beat the pilot's by 0.0445 (standard error 0.0092); on the other 391
  there is no difference (+0.0008, standard error 0.0008). Against the rule, the near-limit gap
  went from +0.008 to -0.037; the planner's is -0.193. The new networks also had 1.5 times as
  many training episodes, so the mix may not deserve all the credit.

| Traffic type (60 traces each) | Against the tuned rule | Standard error |
|---|---|---|
| Constant | -0.0919 | 0.0119 |
| Step jump | -0.0283 | 0.0061 |
| Flash crowd | -0.0115 | 0.0023 |
| Database bottleneck | -0.0091 | 0.0049 |
| Gradual ramp | +0.0025 | 0.0041 |
| Burst and drop | +0.0080 | 0.0049 |
| Random bursts | +0.0132 | 0.0036 |

Checks made afterwards:

- Re-scoring 41 of the traces through `rl.evaluate` gives the same numbers.
- A rule tuned on the check traces themselves (-0.5080) still loses, by 0.0122 (standard error
  0.0053).
- Without the constant traces the gap is -0.0042 (standard error 0.0020).
- Summed over all traces, plain cost is only 0.3% lower (1,450.6 against 1,455.2 per trace),
  because overloaded traces dominate the sum and no controller can do much there.

## Replay of the judged controllers

`replay.py` runs the judged controllers again on the same 420 traces to see how many pods they
use. It also scores the ten selected Stage 2 M4 networks (PPO, same architecture and same
observation). This was done after judging and decides nothing.

| 420 check traces | Score | Cost | SLO + failure | Pod-seconds |
|---|---|---|---|---|
| Tuned HPA rule | -0.5035 | 1,455.2 | 1,360.3 | 25,778 |
| Planner | -0.5378 | 1,437.0 | 1,348.4 | 24,052 |
| New networks, mean of three | -0.5202 | 1,450.7 | 1,360.3 | 24,542 |
| Pilot networks, mean of three | -0.5179 | 1,454.0 | 1,362.1 | 24,985 |
| Stage 2 M4 with PPO, mean of ten | -0.3694 | 1,520.3 | 1,360.5 | 44,403 |

At equal SLO and failure cost, the new networks use 4.8% fewer pod-seconds than the tuned rule
and PPO uses 72% more. All ten PPO networks score worse than every rule.

## Next: conditions the networks have not seen

[PLAN_UNFAMILIAR.md](PLAN_UNFAMILIAR.md) sets out a test on recorded traffic and in a changed
simulator, with its pass rule. It was approved on 2026-12-17, before any of it ran.

The ten networks are trained and the 255 windows are chosen: 90 from 33 World Cup days and 165
from 165 Azure owners (`unfamiliar_windows.json`). `unfamiliar_lock.json` holds the hash of every
file that can change a score. Nothing has been scored yet.

## Results in this folder

`results/` holds the outputs behind the tables above: `validation_*.json` (21 validation
traces), `tuned_rule.json`, `check.json` (the judging) and `check_replay.json`.
`validation_foresight.json` leaves out the 360-step schedules. The trained networks, logs and
development trials stay in `~/rl_autoscaler_artifacts/headroom`.

## Running it

```bash
P=~/rl_autoscaler_artifacts/venv-rl/bin/python
$P -B -m pytest -q -p no:cacheprovider -o python_files='check_*.py' headroom
$P -B -m headroom.run foresight --out DIR     # also: rules, planner
$P -B -m headroom.pilot train --run 0 --out DIR   # then 1 and 2
$P -B -m headroom.pilot validate --out DIR
$P -B -m headroom.finetune --run 0 --pilot DIR --out DIR2   # then 1 and 2; rerun to resume
$P -B -m headroom.pilot validate --out DIR2
$P -B -m headroom.retrain train --run 3 --out DIR3          # then 4 and 5; rerun to resume
$P -B -m headroom.retrain rule --out DIR3
$P -B -m headroom.retrain judge --out DIR3 --pilot DIR
$P -B -m headroom.replay --new DIR3 --pilot DIR
```

For the test on unfamiliar conditions. Downloads go to `~/rl_autoscaler_artifacts/recordings`:

```bash
$P -B -m headroom.retrain train --run 6 --out ~/rl_autoscaler_artifacts/headroom/unfamiliar  # also 7, 8, 9, 11, 13, 14
SSL_CERT_FILE=/etc/ssl/cert.pem $P -B -m headroom.recordings fetch    # about 1.4 GB; the variable is for macOS
$P -B -m headroom.recordings build
$P -B -m headroom.unfamiliar lock
$P -B -m headroom.unfamiliar score    # once, after the lock is on GitHub's main
```
