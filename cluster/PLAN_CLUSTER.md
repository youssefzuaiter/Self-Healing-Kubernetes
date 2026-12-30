# Plan: do the simulator's clear results hold on a real Kubernetes cluster?

**Status: approved by the author on 2026-12-28 ("Approve and publish") and published before anything was
downloaded, built or run. Changed later the same day, before any download, and on 2026-12-29 while the code was
written, before any check ran. Check 1 failed the same day, the author allowed one repeat, and then checks 1 to 3
passed: Section 13.**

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

**No other rule is tested.** The tuned rule is this project's own: it runs every 5 s, like `sim_hpa`, with other
targets. `sim_hpa` itself is left out for time. The native Kubernetes HPA (`autoscaling/v2`) is left out because it
usually reads processor use, and the stand-in services below use almost none. So nothing here is a result about it.

## 3. The cluster

### 3.1 What is real and what is set

The five services are small stand-in programs that follow the simulator's settings. So this tests the
simulator's picture of Kubernetes and of queues, not its picture of a particular application.

| Real | Set by us, as in the simulator |
|---|---|
| Whole requests that arrive at random moments | The call graph and how often each call is made |
| One queue per pod. The simulator has one per service | Work per request: 100, 120, 80, 50 and 300 requests/s per pod |
| Kubernetes spreading connections over pods at random | A request still waiting at the end of its fifth clock second is dropped, and half of those are sent again |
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
| Work | A pod waits for its set time on a timer instead of computing, so the services need little processor time. Late timers are recorded |
| Processor | The sender and the collector get a reserved share. No pod has a processor limit, because Kubernetes enforces one by pausing the pod, which would look like queueing |
| Connections | Closed after one second, so that a new pod gets traffic soon after it is ready |
| Measurements | A collector in the cluster reads every pod's counters once a second |
| Controller | Runs on the Mac every 5 s in the existing Python environment. No new Python package, and no Kubernetes one |
| Safety | `convert_proposal` and `arbitrate` from `sim/shield.py`, imported unchanged, then `kubectl scale` |

The controllers get the same nine numbers per service as in the simulator, computed from the pods'
counters with the same formulas and scales: new arrivals, retries, queue, utilization, ready pods, pending
pods, latency, failures and cooldown. Check 3 in Section 6 compares them with the simulator's.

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

**An easy part, stated openly.** On earlier traces with a clear gap, the PPO networks kept about 2.3 times
as many pods as the rule, and pods cost the same in both worlds. Part of the agreement is therefore almost
certain. So the report gives the same count twice more: for the pod part alone, and for latency and failures
alone.

**Pods (secondary).** The ratio of pod-seconds, PPO over the rule, as a geometric mean over the 14 traces. The
pod gap "holds" if the measured ratio is between 0.80 and 1.25 times the predicted one.

**Level (secondary).** The typical error is the median over the 42 runs of |ln(measured cost / predicted
cost)|. Up to 0.10 is called "close", up to 0.25 "rough", and anything above that "poor".

**Three separate verdicts.** Order, pods and level are reported side by side, and none can rescue or fail another.
A cluster with higher costs everywhere can still pass on order. A full ranking of all controllers is not
tested: on the 420 earlier traces the simulator puts the tuned rule, `sim_hpa` and the copying networks within
0.02 of each other, so noise would decide.

**Always reported, whatever the outcome:** every run's predicted and measured cost in its four parts; pods
over time; the time from decision to ready pod; the results by position in the running order; the copying
network against the rule on each trace; and the cost from the simulator's own latency and failure formulas,
fed with measured numbers. That last row shows whether an error comes from the formulas or from the queues.

## 6. Checks before the main runs

Each one can stop the work. No comparison between controllers is made before all four pass.

| Check | What is run | Continue only if |
|---|---|---|
| 1. The Mac keeps up | Fixed pods, 10 minutes at 1,000 requests/s | 99% of requests leave within 50 ms of their planned moment, and Docker uses less than 60% of the processor |
| 2. The stand-ins behave | One service at a time, no controller | Top speed within 5% of its setting (2% for the database), median time to a ready pod between 18 and 22 s with 90% of pods between 16 and 24 s, and a new pod gets traffic within 2 s |
| 3. Fixed pods match the simulator | The whole application without a controller, on both sides with the same requests (below) | All the limits below are met |
| 4. Repeats agree | The tuned rule twice on each of the 4 noise traces | The typical difference in ln(cost) between repeats (root mean square) is at most 0.05 |

**Check 3 in detail.** Four runs of 10 minutes, about 40 minutes in total. The first three keep 5, 4, 5 and 2 pods
for Gateway, Auth, Catalog and Order. In the simulator, 150 and 300 requests/s are then served in full. At 400 the
database reaches its limit of 300 calls/s, and about 120 calls/s time out. The fourth run holds 150 requests/s and
plays a fixed list of 12 scaling steps.

| What is compared | Limit |
|---|---|
| Work completed per second, each service, at 150, 300 and 400 requests/s | Within 5% |
| Database timeouts per second at 400 requests/s | Within 15% |
| Share of timed-out calls that are sent again | 47% to 53% |
| Inputs 0, 1, 3 and 7 (new arrivals, retries, utilization, failures) | Average difference of at most 0.03 on their scale from 0 to 1 |
| Inputs 4 and 5 (ready and pending pods) | The same, allowing a change to show one step earlier or later |
| Input 8 (cooldown) | Identical |
| Age of the newest counter when a decision is made | At most 1.5 s |

Inputs 2 and 6, queue and latency, should differ, because the simulator has no waiting below full load. They
get no limit. They are recomputed from the raw counters to rule out a mistake in scale, and the difference
is reported. The report also counts how often each controller would decide differently if it saw the
simulator's numbers instead of the cluster's.

After a failed check only bugs are fixed. The stand-ins are never adjusted to bring latency closer to the
simulator, because that is part of what the main runs measure.

With a typical difference of 0.05, noise alone turns a gap of 0.10 around about once in 44 times. At 0.10
it would be about once in 6. Four pairs give only a rough estimate, and the report will say so.

Checks 1 to 3 may be repeated after fixing a bug in the new code. Check 4 runs once.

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
4. **Run checks 1 to 3**, about an hour.
5. **Publish the lock:** the code, the hashes of the networks, the 18 traces and every predicted cost.
6. **Run check 4**, about 4.3 hours.
7. **Main runs:** 14 traces × 3 controllers, 30 minutes each plus about 2 minutes to reset, about 22.4 hours.
   The three controllers run one after another on each trace. The lock fixes the order, drawn at random so that
   each controller runs first, second and third 4 or 5 times. A Mac that warms up then slows all three alike.
8. **Report** in this folder and the README, whichever way it goes. The paper changes only if the author asks.

Steps 6 and 7 fit in three nights of about 9 hours. The Mac must stay plugged in, awake and otherwise
unused, with Docker running. A stopped session continues at the next run.

**Invalid runs.** A run is repeated, at most twice, only if the Mac slept, the sender fell behind the limit
in check 1, a pod crashed, the collector missed more than 1% of the seconds, or more than 1% of a service's
timers were over 10 ms late (a sign that the processor was too busy). The script decides this
without looking at the cost, and every repeat is listed. If a run fails three times, its trace counts as
not agreeing.

Any change to Sections 2 to 6 after step 1 is listed in Section 13 with its date and reason.

## 9. Code and its tests

| New file in `cluster/` | Job |
|---|---|
| `mesh/main.go`, `mesh/Dockerfile` | The stand-in services, the collector and the traffic sender, with tests beside them |
| `mesh.yaml`, `kind.yaml` | The five deployments and their services, and the cluster itself |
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
9. One stand-in pod keeps its set speed, drops work after 5 s, refuses work when its queue is full, and records
   late timers.
10. The comparison in check 3 passes on two equal records, and fails when one input is rescaled or arrives late.
11. The running order gives every controller each position 4 or 5 times.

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
| Only gradual ramps and database bottlenecks | Few clear gaps: 11 and 13 of 60 earlier traces, against 47 for constant load and 48 for flash crowds |
| Recorded real traffic | About 1.6 more hours per window. It could follow if this test passes |
| Running faster or slower than real time | Changes the waiting times (Section 3.2) |

## 12. Decisions approved on 2026-12-28

- The plan, with the pass rule in Section 5 and the stopping points in Section 6.
- Stand-in services instead of a real application.
- Downloading about 430 MB from kind.sigs.k8s.io and Docker Hub at step 2.
- About 27 hours of running time over three nights, on power.

## 13. Changes after approval

All made on 2026-12-28, before any download, after a list of five checks that the author supplied. Approved by
the author the same day ("Approve and publish").

| Change | Reason |
|---|---|
| New check 3 with fixed pods, and tighter limits in check 2 | A wrong set-up must not be mistaken for an error of the simulator |
| The nine inputs are compared with the simulator's in check 3 | A network could lose only because its inputs are late or on another scale |
| Timers instead of computing, reserved processor shares, late timers as a reason to repeat a run, balanced running order | Everything shares one laptop |
| The pod ratio has its own verdict, and the three verdicts are independent | Higher latency everywhere must not hide a correct order |
| Section 2 says which rules are not tested, and Section 11 has three more options | To be clear about what the result covers |
| "1.9 times as many pods" is now 2.3 | 1.9 is the median over all earlier traces. The test uses traces with a clear gap |

### Details settled on 2026-12-29, while the code was written and before any check ran

| Detail | Reason |
|---|---|
| A request is dropped at the end of its fifth clock second, so after 4 to 5 s. Before: "over 5 s" | This is the simulator's rule. With exactly 5 s, the database queue at 400 requests/s would be about 2,000 instead of 1,680, and Order would be 12% slower. Check 3 would then fail because of a different rule |
| After Auth, a request goes to Catalog (80%) or Order (20%), one call after another. A failed call does not stop the next one | The simulator's latency and failure formulas say the same, and it makes every call for each completed request |
| A pod starts one request every 1/speed seconds, and each then takes the service's base latency | In the simulator, a request that does not wait takes the base latency |
| The queue limit of a service is shared equally by its ready pods | The simulator has one limit per service |
| The start-up wait is 17.3 s | Kubernetes takes the rest of the 20 s. Measured in short trials |
| The requests between services use a few lines of our own HTTP/1.1 code | In a trial at 1,000 requests/s, Go's own code filled the memory of the test cluster |
| The test cluster forgets a closed connection after 3 s, not 120 s, and may use at most 2.6 GB of memory | The same trial filled the kernel's connection table. The memory limit protects the other containers |
| A run starts only when macOS reports no critical memory pressure and other programs use less than 1.5 of the 8 processor cores. The script waits for this, half an hour at most | In a trial at 300 requests/s, other programs on the Mac stalled the cluster for seconds. Such runs are invalid, and three of them would lose a trace |
| Check 1 uses 10, 9, 6, 2 and 1 pods | 28 is the most the quota allows |
| Check 2 sends one pod 1.4 times its top speed, then times 24 new pods, three at a time | The plan gave the limits but not the method |
| Check 3 applies the limit of 0.03 twice: to the average size of the difference, and to the average shift of the worst service | An error in one service must not hide in the average of five |

### Change on 2026-12-29, after check 1 had failed once

**Check 1 may be repeated once, although no bug was fixed.** Section 6 allows a repeat only after a bug fix, so this
changes the rule after a result was seen. The author decided it ("Repeat it once") before the repeat started.

- **First attempt, 14:45 to 14:55: failed.** 97.5% of the requests left within 50 ms, and 99% was needed. Docker used
  18% of the processor. Of the late requests, 94% fall into two of the ten minutes. In the other eight, 99.8% left on
  time.
- **Likely cause, not proven:** a test suite of another project started on the same Mac at 14:49 and was still
  running at the end.
- **The first attempt stays in the results** (`results/check1_attempt1.json`) and is reported.
- **From now on the script records during every run what other programs use.** This is only for the report and never
  decides whether a run counts.
- **If the repeat fails too, the cluster test ends there.**

**Outcome, added after the repeat:** it passed, with 99.9% of the requests on time and 10% of the processor used.
Checks 2 and 3 followed at once and passed too (`results/check1.json` to `check3.json`). Python programs of other
projects used about one processor core during much of check 3, so a single busy core does not by itself explain the
first failure.

### Last corrections on 2026-12-29, after check 3 and before the lock

None of them changes a rule of Sections 2 to 6. The stand-in services are the ones that passed the checks.

- **Check 4 and the main runs first bring the cluster to its settings.** A restart of Docker would otherwise have
  brought back the long memory for closed connections without anyone noticing.
- **The runs refuse other versions of Python, NumPy or PyTorch than the locked ones.** The lock refuses checks that
  ran with other stand-ins.
- **A repeat does not start when it would end after the time given for the night.**
- **The report now holds the pods over time and the time from a decision to a ready pod,** as Section 5 promises.
- **Rehearsal:** each of the three controllers ran the cluster for 90 seconds on check traffic. This tested the code
  only. No cost was looked at, and nothing was kept.

## Sources

- `kind`: quick start, <https://kind.sigs.k8s.io/docs/user/quick-start/>, and releases,
  <https://github.com/kubernetes-sigs/kind/releases>.
- How Kubernetes picks a pod for a connection: <https://kubernetes.io/docs/reference/networking/virtual-ips/>.
- Download sizes: read from the servers on 2026-12-28.
