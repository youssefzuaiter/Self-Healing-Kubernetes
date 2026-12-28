# Plan: do the simulator's clear results hold on a real Kubernetes cluster?

**Status: approved by the author on 2026-12-28 ("Approve and publish"), as drafted the same day. Nothing here
has been downloaded, built or run, and nothing runs before this plan is on `main`.**

Everything in this repository so far ran in a simulator. This plan puts three existing controllers in
charge of a small Kubernetes cluster on one Mac, sends it real HTTP requests, and compares what happens
with what the simulator predicted. No network is trained and nothing is tuned. It is exploratory work
after Stage 3: not a stage, no frozen file changes, and the sealed suite stays closed.

## 1. Questions

1. **Primary: order.** Where the simulator predicts a clear cost difference between the PPO network and
   the tuned rule, does the cluster show the same winner?
2. **Secondary: level.** How far is the measured cost of a run from the predicted cost?
3. **Description only.** How does the network that copied the planner compare with the tuned rule?

Question 3 cannot be a test here. The simulator puts that gap at about 1.7%, and a test on one laptop
cannot see a gap that small.

## 2. Controllers

Three, all as they are.

| Controller | Which one | Why |
|---|---|---|
| **Tuned HPA rule** | Targets 0.85 / 0.75 / 0.85 / 0.85, tolerance 0.10 | The opponent in every earlier test |
| **M4 trained with PPO** | Stage 2 seed 10000 | Its score is the closest to the mean of the ten (−0.3648 against −0.3694) |
| **M4 copying the planner** | Run 4 | The middle score of runs 3 to 5 |

One network of each kind is a limit: the result is about these two networks. Ten of each would
take about 17 nights, because the cluster runs in real time.

The rule is this project's own, not the Kubernetes HPA. That one reads CPU use, and the stand-in
services below use almost none.

## 3. The cluster

### 3.1 What is real and what is set

The five services are small stand-in programs that follow the simulator's settings. So this tests the
simulator's picture of Kubernetes and of queues, not its picture of a particular application.

| Real | Set by us, as in the simulator |
|---|---|
| Whole requests that arrive at random moments | The call graph and how often each call is made |
| One queue per pod. The simulator has one per service | Work per request: 100, 120, 80, 50 and 300 requests/s per pod |
| Kubernetes spreading connections over pods at random | A request that waits over 5 s is dropped, and half of those are sent again |
| Pods being scheduled, started, marked ready and stopped | A start-up wait, so that a new pod is ready about 20 s after the decision |
| Measurements that arrive late, and decisions that take time | Slower services when the database queue is over half full |
| Latency and failures measured by the sender | The 28-pod quota, the cooldown and the cost weights |

The first two rows on the left matter most. The simulator treats traffic as a smooth flow, so below full
load nobody waits. With random arrivals and one queue per pod, the average wait at 85% load is about
28 ms at the Gateway and 57 ms at Order. The cost starts to rise at 250 ms from end to end.

### 3.2 Full speed or nothing

Traffic runs at the simulator's own rates, up to 1,000 requests/s, which is at most about 3,900 requests/s
over all five services. Slowing everything down would be easier on the Mac but would change the answer: at a
tenth of the speed the average wait at the Gateway grows from 28 ms to about 280 ms, past the 250 ms limit
in one service. If the Mac cannot keep up (check 1 in Section 6), the work stops.

### 3.3 Parts

| Part | Choice |
|---|---|
| Cluster | `kind` 0.33.0 with one node, Kubernetes 1.34, which matches the `kubectl` already on this Mac |
| Services and traffic sender | One Go program that plays every part, standard library only |
| Connections | Closed after one second, so that a new pod gets traffic soon after it is ready |
| Measurements | A collector in the cluster reads every pod's counters once a second |
| Controller | Runs on the Mac every 5 s in the existing Python environment. No new Python package, and no Kubernetes one |
| Safety | `convert_proposal` and `arbitrate` from `sim/shield.py`, imported unchanged, then `kubectl scale` |

The controllers get the same nine numbers per service as in the simulator, computed from the pods'
counters with the same formulas.

### 3.4 Keeping other work on this Mac safe

Docker and `kubectl` on this Mac are also used for other work.

- The test gets its own cluster, `autoscaler-test`, with its own settings file. Every command names that
  file, and a check refuses to run against any other cluster.
- No other container, image, volume or cluster is stopped, changed or deleted.
- Docker has 3.8 GiB of memory, and the other containers use about 0.5 GiB. The runner stops if less than
  0.4 GiB is free.
- The test cluster is removed at the end, after asking.

## 4. Traffic

- **Source:** the training generator with new seeds, 980,000,000 onwards. Nothing has used them.
- **From rate to requests:** each second's count is drawn once from a Poisson distribution, and the
  requests get random moments within that second. Every controller gets the same list of requests, and the
  simulator predicts from the same counts.
- **Main traces: 14, two of each of the seven traffic types.** Go through the seeds in order and take the
  first two of each type where the simulator puts the PPO network and the tuned rule at least 0.10 apart in
  ln(cost), whichever is ahead.
- **Noise traces: 4**, the next seeds of the types constant, flash crowd, database bottleneck and random
  bursts, with no condition on the gap.

On the 420 earlier traces, the ten PPO networks were on average at least 0.10 behind the rule on 31% and at
least 0.10 ahead on 2%. Choosing such traces means that the result covers only the simulator's clear
predictions. Close calls stay untested.

## 5. Scores, test and pass rule

**Measured cost.** The simulator's cost with measured inputs, averaged over each 5 s step: 2 × the average
latency above 250 ms, counted in units of 250 ms and capped at 5, + 5 × the share of failed requests + 0.5 ×
pods / 28 + 0.2 × replicas changed / 8. Latency and failures come from the sender, and pods from Kubernetes.
If no request succeeds in a second, the latency part is at its cap.

**Primary test.** For each of the 14 traces, does the measured cost have the same winner, PPO or the rule,
as the prediction?

| Traces that agree | What the report will say |
|---|---|
| 11 to 14 | The simulator's clear predictions hold on this cluster |
| 4 to 10 | Not shown |
| 0 to 3 | The predictions point the wrong way |

By coin flips, 11 or more would happen 2.9% of the time. If the simulator is right on 90% of such traces,
the test passes with a chance of 96%; at 80%, with 70%.

**An easy part, stated openly.** The PPO network keeps about 1.9 times as many pods as the rule, and pods
cost the same in both worlds. Part of the agreement is therefore almost certain. So the report gives the
same count twice more: for the pod part alone, and for latency and failures alone.

**Level.** The typical error is the median over the 42 runs of |ln(measured cost / predicted cost)|. Up to
0.10 is called "close", up to 0.25 "rough", and anything above that "poor".

**Always reported, whatever the outcome:** every run's predicted and measured cost in its four parts; pods
over time; the time from decision to ready pod; the copying network against the rule on each trace; and the
cost from the simulator's own latency and failure formulas, fed with measured numbers. That last row shows
whether an error comes from the formulas or from the queues.

## 6. Checks before the main runs

Each one can stop the work. No comparison between controllers is made before all three pass.

| Check | What is run | Continue only if |
|---|---|---|
| 1. The Mac keeps up | Fixed pods, 10 minutes at 1,000 requests/s | 99% of requests leave within 50 ms of their planned moment, and Docker uses less than 60% of the processor |
| 2. The stand-ins behave | One service at a time, no controller | Top speed within 5% of its setting, median time to a ready pod between 18 and 22 s, and a new pod gets traffic within 2 s |
| 3. Repeats agree | The tuned rule twice on each of the 4 noise traces | The typical difference in ln(cost) between repeats (root mean square) is at most 0.05 |

With a typical difference of 0.05, noise alone turns a gap of 0.10 around about once in 44 times. At 0.10
it would be about once in 6. Four pairs give only a rough estimate, and the report will say so.

Checks 1 and 2 may be repeated after fixing a bug in the new code. Check 3 runs once.

## 7. What I expect

Written by Claude Code before anything was built.

- **Primary: it most likely passes,** largely because of the pod part.
- **Level: "rough".** I expect the measured cost to be higher than predicted, because of the waiting in
  Section 3.1.
- **The tuned rule should lose the most against its prediction.** It aims at 85% load, where random waiting
  is already large. The gap to PPO should therefore shrink, and could turn on some constant traces.
- **Copying network against the rule:** no clear picture.

## 8. Order of work

Each step needs the one before it.

1. **Approve and publish this plan.** It is on GitHub's `main` before any download.
2. **Download three things**, about 430 MB: `kind` (10 MB, from kind.sigs.k8s.io), its Kubernetes 1.34 node
   image (346 MB, Docker Hub) and the official Go image (72 MB, Docker Hub). Versions and hashes are recorded.
3. **Write the code, tests first** (Section 9).
4. **Run checks 1 and 2.**
5. **Publish the lock:** the code, the hashes of the networks, the 18 traces and every predicted cost.
6. **Run check 3**, about 4.3 hours.
7. **Main runs:** 14 traces × 3 controllers, 30 minutes each plus about 2 minutes to reset, about 22.4 hours.
   The three controllers run one after another on each trace, in a random order that the lock fixes.
8. **Report** in this folder and the README, whichever way it goes. The paper changes only if the author asks.

Steps 6 and 7 fit in three nights of about 9 hours. The Mac must stay plugged in, awake and otherwise
unused, with Docker running. A stopped session continues at the next run.

**Invalid runs.** A run is repeated, at most twice, only if the Mac slept, the sender fell behind the limit
in check 1, a pod crashed, or the collector missed more than 1% of the seconds. The script decides this
without looking at the cost, and every repeat is listed. If a run fails three times, its trace counts as
not agreeing.

Any change to Sections 2 to 6 after step 1 is listed in Section 13 with its date and reason.

## 9. Code and its tests

| New file in `cluster/` | Job |
|---|---|
| `mesh/main.go`, `mesh/Dockerfile` | The stand-in services, the collector and the traffic sender |
| `mesh.yaml` | The five deployments and their services |
| `bridge.py` | From counters to the nine numbers, through the safety rules, to `kubectl scale` |
| `run.py` | Trace choice, lock, checks, runs, resuming |
| `analyse.py` | Costs, the test and the tables |
| `check_cluster.py` | The tests below |

Tests that must fail first and then pass:

1. Simulator counters sent through `bridge.py` give exactly the simulator's observation.
2. The bridge approves exactly what the simulator's shield approves, on recorded episodes.
3. No proposal, however wrong, breaks the replica limits, the quota or the cooldown.
4. The cost code gives the simulator's cost when fed the simulator's own numbers.
5. The list of requests is identical when rebuilt from its seed, and its counts match the trace.
6. Trace choice follows Section 4 and uses only new seeds.
7. Runs refuse to start without the lock, with one changed byte, or against another cluster.
8. The analysis returns the right verdict on made-up results at 3, 4, 10 and 11 agreements.
9. One stand-in pod keeps its set speed, drops work after 5 s and refuses work when its queue is full.

`sim/`, `rl/`, `rl3/` and the locked files in `headroom/` stay byte-identical, and the existing tests must
still pass.

## 10. Limits that will remain

- One laptop and one node, with everything on it: no real network between machines, and no noisy neighbours
  except the Mac itself.
- Stand-in services. A real application would use its processor, memory and database in its own way.
- Generated traffic, two networks and one rule. It does not test real traffic again.
- The cost weights are still ours.
- The same AI tool wrote the networks' code, this plan and the analysis.

## 11. Options considered

| Option | Why not |
|---|---|
| A demo application such as a sample web shop | Its call graph differs, and the networks accept only these five services. It would probably also need more memory than this Mac can spare |
| A rented cluster | Closer to practice, but it costs money and needs an account. It makes sense after this test |
| Training with varied simulator settings first | The earlier test did not show that changed settings are the weakness. Real traffic patterns were |
| Adding `static`, `sim_hpa` or the planner | About 7.5 more hours each, and none is needed for the primary question |

## 12. Decisions approved on 2026-12-28

- The plan, with the pass rule in Section 5 and the stopping points in Section 6.
- Stand-in services instead of a real application.
- Downloading about 430 MB from kind.sigs.k8s.io and Docker Hub at step 2.
- About 27 hours of running time over three nights, on power.

## 13. Changes after approval

None yet.

## Sources

- `kind`: quick start, <https://kind.sigs.k8s.io/docs/user/quick-start/>, and releases,
  <https://github.com/kubernetes-sigs/kind/releases>.
- How Kubernetes picks a pod for a connection: <https://kubernetes.io/docs/reference/networking/virtual-ips/>.
- Download sizes: read from the servers on 2026-12-28.
