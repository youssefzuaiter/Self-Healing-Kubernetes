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
other kinds of traffic. The [test on unfamiliar conditions](#test-on-unfamiliar-conditions) does
that. The sealed suite stays closed either way.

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
  standard error of 0.0028, about 1.7% lower cost on average. All three networks beat it, and so
  did all three pilot networks.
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
- The median gap is -0.0058, or 0.6%. An earlier version of this page called the 1.7% the gain "on
  a typical trace". It is the average (the geometric mean over traces), which a minority of traces
  pulls up.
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

## Test on unfamiliar conditions

[PLAN_UNFAMILIAR.md](PLAN_UNFAMILIAR.md) fixed this test in advance: the opponent, the traffic, the
score and the pass rule. Both the plan and a lock with the hash of every file that can change a
score (`unfamiliar_lock.json`) were on GitHub's `main` before the single scoring run on 2026-12-17.
The plan changed once after approval, before any training: run 14 replaced run 10 (its Section 11).

D is the networks' mean score minus the tuned rule's, so **above 0 means that the networks lose**.

### Result, 2026-12-17

**The win does not hold: the tuned rule is better on these recordings.** D is +0.0370 with a 95%
interval of [+0.0148, +0.0591], about 3.8% higher cost on average. All ten networks lose to the
rule, by 0.0287 to 0.0439.

| 255 windows of real traffic | Both | Azure (165 owners) | World Cup (33 days) | SLO + failure | Pod-seconds |
|---|---|---|---|---|---|
| HPA rule, target 0.70 (`sim_hpa`) | -0.6043 | -0.6539 | -0.5548 | 2,213.9 | 32,998 |
| **Tuned HPA rule (the opponent)** | -0.5789 | -0.5827 | -0.5751 | 2,219.5 | 31,121 |
| Threshold rule | -0.5776 | -0.6484 | -0.5067 | 2,226.5 | 36,016 |
| **Networks that copied the planner, ten** | -0.5419 | -0.5444 | -0.5394 | 2,226.5 | 30,037 |
| Planner (the teacher) | -0.4212 | -0.4442 | -0.3982 | 2,245.6 | 30,393 |
| Stage 2 M4 with PPO, ten | -0.4098 | -0.4278 | -0.3918 | 2,221.0 | 44,173 |

The first three columns are scores, and the last two are means per window.

| Networks against the tuned rule | D | 95% interval |
|---|---|---|
| Azure alone | +0.0382 | [+0.0127, +0.0637] |
| World Cup alone | +0.0357 | [-0.0008, +0.0721] |
| Steady windows (48) | -0.0073 | [-0.0482, +0.0335] |
| Other windows (207) | +0.0493 | [+0.0242, +0.0745] |
| Against a rule retuned on the other half of these windows | +0.0647 | [+0.0341, +0.0954] |

- **The networks lose to all three scaling rules here**, and still beat the PPO networks.
- **Tuning did not transfer well for the rule either.** The default target of 0.70 scores better
  than the rule tuned on generated traffic. All of that comes from the Azure windows.
- **Summed cost is nearly equal:** 0.1% higher for the networks, with 3.5% fewer pod-seconds.
  Expensive windows dominate the sum, and no controller can do much there.

### Where the loss comes from

Looked at after scoring, so this describes the result and tests nothing. The numbers per window are
in [`paper/analysis/real_traffic.json`](../paper/analysis/real_traffic.json).

- **Most windows are close, and a few are bad.** The networks are cheaper on 164 of the 255 windows,
  and the median gap is -0.0038. On 36 windows they cost over 10% more (a gap above 0.1). On only
  16 is the gap below -0.1.
- **On those 36 they run too few pods:** 14% fewer pod-seconds than the rule, and 52% more SLO and
  failure cost. 35 of them peak below 450 requests/s.
- **The teacher has the same weakness.** The planner's gap is above 0.1 on 70 windows, among them
  35 of those 36.

A likely reason, not tested: the planner assumes that traffic stays at the last step's mean, so it keeps little
spare capacity. That is cheap on smooth traffic and expensive when traffic moves.

### Changed simulator

The same networks and rule on 140 new traces from the training generator. The four changed settings
have 98.75% intervals, and the control has a 95% interval.

| Setting | Networks | Tuned rule | D | Interval | Result |
|---|---|---|---|---|---|
| Unchanged (control) | -0.4781 | -0.4658 | -0.0124 | [-0.0242, -0.0005] | ahead |
| Pods boot in 40 s instead of 20 s | -0.4288 | -0.4381 | +0.0093 | [-0.0117, +0.0304] | unclear |
| All services at 80% speed | -0.5506 | -0.5338 | -0.0168 | [-0.0244, -0.0093] | ahead |
| 25% more database calls | -0.1807 | -0.1832 | +0.0025 | [-0.0171, +0.0222] | unclear |
| 20% fewer database calls | -0.8341 | -0.8177 | -0.0164 | [-0.0414, +0.0086] | unclear |

So the earlier win repeats on new generated traffic, and it survives slower pods.

### Against the predictions in the plan

| Prediction | Outcome |
|---|---|
| Real traffic: "not shown" more likely than a win | Worse than predicted: a clear loss |
| Slower pods: most likely behind | Wrong: ahead |
| More or fewer database calls: a smaller lead, possibly none | No clear lead in either |
| Slower start: both get worse, no view on the gap | Both got worse, and the gap is unclear |

### Checks

- A separate script, written before any score was seen, recomputed D, the standard errors and the
  intervals from the raw costs. They match.
- Drawing days, owners and networks again 20,000 times gives a 95% interval of [+0.0163, +0.0599].
- Twelve network episodes and every tuned-rule and `static` episode, rerun through other code, give
  the same costs.

These windows are now spent. Nothing should be tuned on them and then tested on them.

## Training on real traffic: stopped at the first check

[PLAN_REAL_TRAFFIC.md](PLAN_REAL_TRAFFIC.md) set out to train the networks on recorded traffic with a
teacher that expects traffic to move. It was public before anything ran. Its first check comes before
any training: the new teacher, run as a controller, must be at least 0.03 better than the best simple
rule on 400 development windows. Networks have kept about half of their teacher's lead, so a smaller
lead would leave them nothing that the final test could detect.

### Result, 2026-12-18

**The new teacher did not pass, so the work stopped. No network was trained, and the Huawei
recordings were not downloaded.** Its lead is 0.0129, and the 95% interval of the difference,
[-0.0339, +0.0080], includes 0.

| 400 development windows | Both | Azure (100 owners) | World Cup (10 days) | SLO + failure | Pod-seconds |
|---|---|---|---|---|---|
| **New teacher (best of five)** | -0.6557 | -0.6124 | -0.6990 | 1,813.3 | 34,801 |
| **Best simple rule (the opponent)** | -0.6428 | -0.6346 | -0.6510 | 1,874.0 | 31,868 |
| HPA rule, target 0.70 (`sim_hpa`) | -0.6406 | -0.6223 | -0.6590 | | |
| Old teacher | -0.4271 | -0.4007 | -0.4535 | | |
| Planner that knows the future | -0.7570 | -0.7869 | -0.7270 | 1,798.1 | 27,614 |

The first three columns are scores, lower is better, and the last two are means per window. The
opponent is an HPA rule with target 0.62 and tolerance 0.15, the best of 2,979 settings of two rules
on 974 training windows.

What the numbers say. Only the comparison with 0.03 was planned; the rest describes it.

- **Expecting movement fixed most of the teacher's problem.** It went from far behind the rule
  (+0.2157) to level with it or slightly ahead. This was measured on the teacher, not on networks.
- **The lead depends on the source.** The new teacher is ahead on the World Cup (-0.0480, interval
  [-0.0666, -0.0295]) and not on Azure (+0.0221, interval [-0.0154, +0.0597]).
- **It is cheaper on 299 of the 400 windows,** but on 53 it costs over 10% more. It runs 9% more pods
  than the rule and has 3% less SLO and failure cost.
- **The comparison flatters the new teacher.** Its finishing rule is the best of five on these same
  windows, and 46% of its stretches come from later in the window, which no controller in use could
  see.
- **There is room, but only for a controller that sees jumps coming.** A planner that knows the next
  two minutes costs about 11% less than the rule. No real controller has that information.
- **Not tested here:** whether recorded training traffic would help the networks. The second attempt
  below tested it.

For the three rows with every column filled in, all 400 windows were recomputed in the frozen
simulator, and the costs match the fast copy exactly. The code for the later steps is written and tested, but it has never been run on
real data. The Huawei recordings can still be used for a future test.

## Second attempt, with a teacher that knows the future: stopped after the trials

[PLAN_FORESIGHT.md](PLAN_FORESIGHT.md) set the first plan's stop aside for two of its settings and added
a third, F. It was public before anything ran. Nine networks were trained, three for each of B, C and F.
The best setting had to lead the rule by 0.02 on the 400 development windows, and also lead it on the
Azure windows alone. Only then would ten final networks be trained and tested on new recordings.

### Result, 2026-12-19

**No setting passed, so the work stopped. The rule beats all of them, and the Huawei recordings were not
downloaded.** The best setting, C, is 0.0772 behind the rule (95% interval 0.0329 to 0.1214), which is
about 8% more cost. It is also behind on Azure alone, by 0.0694.

| Setting | Teacher | Training goal | Training traffic | Both | Azure | World Cup | SLO + failure | Pod-seconds |
|---|---|---|---|---|---|---|---|---|
| **The rule** | | | | **-0.6428** | -0.6346 | -0.6510 | 1,874.0 | 31,868 |
| C | Knows the future | Current | Half recorded | -0.5656 | -0.5652 | -0.5660 | 1,828.9 | 35,505 |
| A (earlier networks) | Steady | Current | Generated | -0.5606 | -0.4973 | -0.6239 | 1,918.6 | 27,568 |
| F | Knows the future | New | Half recorded | -0.5014 | -0.4868 | -0.5159 | 1,826.5 | 42,542 |
| B | Steady | Current | Half recorded | -0.4946 | -0.4672 | -0.5219 | 1,930.9 | 27,543 |

Scores are means of three networks, lower is better, and the last two columns are means per window. The
rule is the opponent of the first attempt, on the same windows.

What the numbers say. Only the stopping point was planned as a test; the rest describes it. With three
networks per setting, the intervals are rough.

| Comparison | Difference | 95% interval |
|---|---|---|
| Recorded traffic, with the steady teacher (B against A) | +0.0660, worse | [+0.0448, +0.0873] |
| A teacher that knows the future (C against B) | -0.0710, better | [-0.1253, -0.0168] |
| The new training goal (F against C) | +0.0642, worse | [+0.0461, +0.0824] |

- **The two changes in C cancel out.** It ends only 0.005 ahead of the networks from before.
- **C loses on quiet traffic.** It is cheaper than the rule on 270 of the 400 windows, and the median gap
  is -0.0113. But on the quarter with the least traffic it runs 2.1 times as many pods as the rule, and
  the mean gap there is +0.326. On the other three quarters it lies between -0.021 and +0.002.
- **A and B make the opposite mistake.** On that quarter they run 17% to 18% fewer pods than the rule, and
  have 25% to 28% more SLO and failure cost.
- **F runs more pods for nothing.** It uses 20% more pod-seconds than C for the same SLO and failure cost.
  The made-up example in the plan, where the new goal was right, did not carry over.

Why C and F keep so many pods on quiet traffic was not tested.

### Against the predictions in the plan

| Prediction | Outcome |
|---|---|
| The work stops here: more likely than not | Right |
| Recorded traffic alone (B) does not help much | It made the networks worse |
| F is the best of the three | Wrong: C is, and F is well behind it |
| C keeps too few pods | Wrong: it keeps more than the rule |
| F learns to keep spare pods at the right level | Wrong: it keeps too many |

### Checks

- The scores come from the frozen simulator. A separate calculation from the raw costs gives the same
  means, and 45 network episodes replayed in the fast copy differ by less than one part in 10^14.
- Drawing owners, days and networks again 20,000 times gives [+0.0368, +0.1200] for C against the rule.
- Every network trained for all 12 rounds, and the code did not change during the training.

The 400 development windows are now used up. Every Azure owner that is busy enough has been used too, so
another attempt would need new recordings to choose its settings on. The Huawei recordings are still
unopened.

## Results in this folder

`results/` holds the outputs behind the tables above: `validation_*.json` (21 validation
traces), `tuned_rule.json`, `check.json` (the judging), `check_replay.json`, `unfamiliar.json` (the
test on unfamiliar conditions), `real_traffic_teacher.json` (the check of the new teacher) and
`foresight_trials.json` (the trials of the second attempt, with the networks' hashes).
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

For training on real traffic. It needs the downloads above and stopped after the third command:

```bash
$P -B -m headroom.real_traffic build
$P -B -m headroom.real_traffic rules
$P -B -m headroom.real_traffic teacher    # about 15 minutes
```

For the second attempt. It needs `build` and `rules` from above and stopped after the second command:

```bash
$P -B -m headroom.foresight trial --setting B --run 0    # B, C and F with runs 0, 1 and 2; rerun to resume
$P -B -m headroom.foresight choose    # about 8 minutes, once
```
