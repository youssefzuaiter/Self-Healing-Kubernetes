# Plan: can the networks learn to see jumps coming?

**Status: approved by the author on 2026-12-19 ("Approve and publish"), as drafted on 2026-12-18. Nothing
ran before the plan was on `main`.**

**Stopped on 2026-12-19 at the stopping point (Section 5).** The best setting, C, scored -0.5656 and
-0.6628 was needed. It was also behind the rule on Azure alone. The final networks were not trained, and
the Huawei recordings were not downloaded. The numbers are in
[README.md](README.md#second-attempt-with-a-teacher-that-knows-the-future-stopped-after-the-trials). The
text below is the plan as approved.

[PLAN_REAL_TRAFFIC.md](PLAN_REAL_TRAFFIC.md) stopped at its first check. Its new teacher led the best
simple rule by 0.0129, and 0.03 was needed. This is a second attempt with a different teacher. It is
exploratory work after Stage 3, like the rest of this folder: not a stage, no frozen file changes,
and the sealed suite stays closed.

## 1. Why try again, and what that costs

The stopped plan said that no network is trained if its first check fails. **This plan sets that aside
for two of its settings, and adds a third.** Two reasons:

- The first check tested one teacher, the one that guesses typical moves. The settings below do not
  use it.
- The same check showed where the room is. A planner that knows the next two minutes of traffic leads
  the rule by 0.1142 (95% interval 0.0823 to 0.1462), almost nine times the lead of the stopped teacher.

A second attempt has a price: the more often one tries, the easier it is to win by luck. So the bar
before the final test is higher than the old plan's (Section 5), the final test is unchanged and used
once, and every report will say that this was the second attempt.

## 2. Questions

1. **Primary, as before.** After training on recorded traffic, do the networks beat the best simple
   rule on recordings from systems they have never seen?
2. **From the trials, as description.** Does recorded training traffic help? Does a teacher that knows
   the future help? Does the training goal matter?

The network never sees the future, in training or in use. It sees its normal observation and its
memory of the last steps. It can only win if those show when a jump is likely.

## 3. The teacher, and a training goal that fits it

**The teacher** prices every action against the traffic that really came in the next 24 steps (two
minutes). An HPA rule with target 0.9 finishes each lookahead. The code exists, and it is the planner
in Section 1.

**The problem.** The current training goal has two parts: the expected extra cost of the network's
choices, and a copying part that rewards choosing the teacher's best action. With a teacher that knows
the future, the best action changes with luck. The copying part then teaches what is best *most often*,
not what is cheapest *on average*. If jumps are rare but expensive, what is best most often is to keep
few pods. That is the mistake the networks already make on real traffic.

**The new goal** keeps the first part and replaces the second with a term that only stops the network
from becoming too sure:

    360 x ( sum over actions of p x extra cost  -  t x sum over actions of ln p )

Here p is the network's probability for an action, t is 0.0002, and 360 is the number of steps in an
episode. The value of t is the one already used to call two costs equal, so nothing new is tuned. The
lowest point of this goal ranks the actions by their average extra cost.

**Checked on made-up numbers only.** Adding a pod costs 0.0005. Not adding one costs 0.02, but only in
one case out of ten, so it is over four times as expensive on average.

| Training goal | What the network learns |
|---|---|
| Current | Keep few pods: wrong |
| New | Add a pod: right, from all three starting points tried |

**A warning.** An earlier trial with this kind of teacher, on generated traffic and with the copying
part at a fifth of its weight, did worse than the old teacher (-0.4652 against -0.4935). In the made-up
example that weight also learns the right action. So the training goal may not explain that result.

## 4. Trials

Letters A to C mean the same as in the stopped plan. D and E used the stopped teacher and are dropped.

| Setting | Teacher | Training goal | Traffic per round |
|---|---|---|---|
| A | Steady | Current | 84 generated. Already trained (runs 3, 4 and 5) |
| B | Steady | Current | 42 recorded, 42 generated |
| C | Knows the future | Current | 42 recorded, 42 generated |
| **F** (new) | Knows the future | New | 42 recorded, 42 generated |

- **Three networks for each of B, C and F,** nine in total. Network 1 of B, C and F starts from the same
  weights and gets the same traffic, and so on, so they differ only in what the table shows.
- **Everything else stays as in the stopped plan:** the training windows (248 Azure owners and 23 World
  Cup days), 12 rounds of 84 episodes, the learning rate, and the last network of each run is used. The
  training seeds reserved there have only been used in code tests, so they are used here.
- B against A shows whether recorded traffic helps. C against B shows the teacher, and F against C the
  training goal.

## 5. The stopping point

The nine networks and A are scored on the same 400 development windows as before: 100 Azure owners and
10 World Cup days. The opponent is unchanged, an HPA rule with target 0.62 and tolerance 0.15, which
scores -0.6428 there. A cannot be chosen.

**The work goes on only if the best of B, C and F, by the mean of its three networks:**

1. leads the opponent by at least **0.02**, so it scores -0.6628 or lower, **and**
2. also leads it on the Azure windows alone.

- **Why 0.02.** The old plan asked for 0.01 at this point. The stopped teacher's lead on these windows
  had a standard error of about 0.011. With that error, a setting that is only as good as the rule would
  reach 0.01 by luck about 17 times in 100, and 0.02 about 3 times in 100, or at most 9 in 100 for the
  best of three. The error may be larger for networks: it was 0.016 in the last test. Luck would then
  pass more often, which is one more reason to keep the final test.
- **Why Azure alone.** The final test uses calls to cloud functions, which Azure also records. The
  stopped teacher led only on the World Cup.

**If the work stops,** the Huawei recordings are not downloaded, the result is reported in this folder,
and these development windows are used up. Every Azure owner that is busy enough is then used too, so
another attempt would need new recordings to choose its settings on.

## 6. If it goes on

Nothing changes from [the stopped plan](PLAN_REAL_TRAFFIC.md), Sections 3, 7 and 8:

1. Train ten new networks with the chosen setting. Publish their hashes on GitHub.
2. Only then download the two Huawei recordings (1.2 GB) and build the windows. Score nothing.
3. Publish the lock. Score once.
4. Report it, whichever way it goes.

D is the networks' mean score minus the opponent's, with its 95% interval:

| Interval for D | What the report will say |
|---|---|
| Entirely below 0 | The networks beat the tuned rule on these two recordings, at the second attempt |
| Includes 0 | Not shown. This is not evidence of a tie |
| Entirely above 0 | The tuned rule is better on these recordings |

**Computer time on this Mac.** Three networks side by side took 12 to 19 minutes in earlier runs.

| Part | Estimate |
|---|---|
| Nine trial networks | 35 to 60 minutes |
| Scoring them and A on the development windows | 5 to 10 minutes |
| Ten final networks, only if the work goes on | about 1 hour |
| The final test, only if the work goes on | 1 to 2 hours, plus the download |

## 7. Code and its tests

Two new files: `foresight.py` (the new goal, the trials, the stopping point and the later steps) and
`check_foresight.py`. They reuse `real_traffic.py`, which stays as it is, so that the published check
can still be repeated. Tests that must fail first and then pass:

1. On the made-up example of Section 3, the new goal learns the action that is cheapest on average,
   from each starting point. The current goal does not.
2. When all actions cost the same, the new goal prefers none of them.
3. B and C use the current goal unchanged. Runs with the same number get the same starting weights and
   the same traffic in B, C and F.
4. Changing traffic after a given moment never changes what a network did before it.
5. The stopping point stops the work when either condition is missed, and A can never be chosen.
6. Final training refuses to start before the stopping point is passed, and the download refuses to
   start before the final networks' hashes are published.
7. A run that is interrupted and resumed gives exactly the same network.

`sim/`, `rl/`, `rl3/` and every file in the published lock stay byte-identical, and the 1,070 project
tests and this folder's 134 must still pass.

## 8. What I expect

Written by Claude Code before any run, so that the result can be compared with it.

- **The work stops at Section 5: more likely than not.** My guess is a one in four chance of passing.
- **Recorded traffic alone (B) does not help much.** It teaches the network to copy a planner that does
  badly on such traffic.
- **F is the best of the three, and C keeps too few pods.**
- **The main risk is that jumps cannot be seen coming.** Then F learns to keep spare pods at the right
  level for the traffic it sees. That is roughly what a well-tuned rule already does.

## 9. Left out on purpose

- **A network that corrects the rule** instead of replacing it, and **a separate traffic forecaster.**
  Both may be better ideas, but each is a new design with its own settings to tune.
- **More trials or more settings,** because each one makes a lucky pass more likely.

The limits in Section 11 of the stopped plan still hold: a simulator, one application, and test
recordings from one company.

## 10. Decisions approved on 2026-12-19

- A second attempt, although the first plan stopped, with the stopping point in Section 5.
- The new training goal in Section 3 and the nine trial networks in Section 4.
- Using the 400 development windows once more, to choose between B, C and F.
- If the stopping point is passed: ten final networks, and downloading about 1.2 GB from Huawei's links
  on Google Drive after their hashes are public.

Changes after approval will be listed here with their date and reason.
