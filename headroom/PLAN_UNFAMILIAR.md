# Plan: does the win hold on conditions the network has not seen?

**Status: approved by the author on 2026-12-17 ("Approve and publish"), as drafted on 2026-12-16. No
network has been scored on any condition below. Nothing here runs before this plan is on `main`.**

On 420 new traces, M4 networks that copied a planner beat a tuned HPA rule by 0.0167 in S, about
1.7% on a typical trace ([README.md](README.md)). Those traces came from the same generator as
the training traces, in the same simulator. This plan tests the result outside both. It is
exploratory work after Stage 3, like the rest of this folder: not a stage, no frozen file
changes, and the sealed suite stays closed.

## 1. Questions

1. **Primary.** On traffic recorded from real systems, do the networks still beat the tuned rule?
2. **Secondary.** If the simulator stops matching the one they were trained in, do they stay ahead?

Real traffic still drives a simulator here. This plan says nothing about a real cluster.

## 2. Controllers

Nothing is tuned or trained on the new conditions, except where Section 5 says so.

| Controller | Where it comes from |
|---|---|
| **M4 copying the planner, 10 networks** | Runs 3 to 5 exist. Runs 6 to 9, 11, 13 and 14 are trained first, with the same code and settings and their own seeds. Runs 10 and 12 are left out because tuning trials used their seeds |
| **Tuned HPA rule (the opponent)** | Targets 0.85 / 0.75 / 0.85 / 0.85, tolerance 0.10, as tuned for the last test |
| `sim_hpa`, `tuned_reactive_threshold`, `static` | Frozen Stage 1B baselines |
| M4 trained with PPO, 10 networks | The selected Stage 2 checkpoints. Primary test only, for description |
| Planner | Primary test only, for description. Its C code has the default simulator built in |

Seven more networks barely change the power (Section 4). They are there because three training
runs are too few to show that the result does not depend on luck in training. No network is left
out, whatever it scores on the development traces.

## 3. Conditions

### 3.1 Real traffic (primary)

Two sources with equal weight. Each window is 30 minutes, one episode.

| | World Cup 1998 web site | Azure Functions 2019 |
|---|---|---|
| What it records | Every request, 1-second timestamps | Calls per function, per minute, 14 days |
| Used here | The 33 tournament days, 10 June to 12 July (files `wc_day46` to `wc_day78`) | HTTP-triggered functions |
| Windows | Up to 3 per day, about 99 | 1 per owner, 165 owners |
| Independent unit | Day | Owner |
| Download | 1 of the day's files, about 1.3 GB in total | 136 MB |
| Terms | Free for non-commercial use, notice kept | CC BY 4.0 |

**Choosing windows.** All random choices use seed 950,000,000.

- **World Cup:** draw one file per day, then up to three 30-minute windows in it that do not
  overlap. If the file covers less than 30 minutes, draw another one from that day.
- **Azure:** shuffle the owners. For each, take its HTTP function with the most calls, then draw a
  window within one day among those averaging at least 100 calls a minute. Owners without such a
  window are skipped. Stop at 165.
- **Redraw** a window only if the recording has a gap: a minute with no requests (World Cup) or a
  missing value (Azure). Controller scores play no part in any choice.
- **Stop and report before scoring** if fewer than 100 owners or fewer than 25 days qualify.

**From recording to trace.** The same recipe for both sources:

1. Take the request rate in 10-second bins (World Cup) or 1-minute bins (Azure) and join the bin
   centres with straight lines.
2. Multiply the whole window by one factor, so that its highest one-minute mean is P. P is drawn
   evenly between 100 and 800 requests/s, inside the range of the training traces.
3. Draw each second's count from a Poisson distribution with that rate.

So the shape is real, and the level is ours. Scaling the counts directly would also scale up
their noise. Azure's behaviour within a minute is not recorded, so there it is smooth plus
Poisson noise, which is calmer than reality.

### 3.2 Changed simulator (secondary)

140 new traces from the training generator (seeds 951,000,000 onwards, 20 of each type), run under
five settings. Each changes one thing, through the frozen simulator's own configuration.

| Setting | Change | Database limit, requests/s |
|---|---|---:|
| Unchanged (control) | None. Repeats the last test on new traces | 333 |
| Slower start | Pods boot in 40 s instead of 20 s | 333 |
| Slower pods | Every service, the database included, works at 80% speed | 267 |
| Heavier database use | Each request makes 25% more database calls | 267 |
| Lighter database use | Each request makes 20% fewer database calls | 417 |

**The networks are not told about any change.** They keep the call graph they were trained with and
see only what a monitoring system would measure. For this reason the plan does not change the
database's configured speed: the simulator divides arrivals by that number, so the networks would
see the new limit in their inputs. Changing the number of calls moves the limit without that.

## 4. Scores, tests and the pass rule

**Score.** S is ln(cost / `static` cost), with `static` run on the same trace and setting. Lower is
better. D is the networks' mean S minus the tuned rule's S, so **D below 0 means that the
networks win**.

**Primary test: one number.** Average D within each day or owner, then within each source, then
over the two sources. Its variance is a quarter of the sum of the two sources' squared standard
errors, plus the variance between networks divided by 10. The 95% interval uses ±1.96 standard
errors.

| 95% interval for D | What the report will say |
|---|---|
| Entirely below 0 | The win holds on these two recordings |
| Includes 0 | Not shown. This is not evidence of a tie |
| Entirely above 0 | The win does not hold: the tuned rule is better on these recordings |

**How sure the test can be.** The last test's spread over traces was 0.0576. The ranges run from
"windows of one World Cup day are identical" to "they are independent".

| True D | Chance that the interval is entirely below 0 |
|---|---|
| −0.0167, as in the last test | 85% to 99% |
| −0.0100 | 44% to 76% |
| −0.0042, the last test without its constant traces | 11% to 20% |

So a small win will probably be missed. Real traffic may also spread more than the old traces,
which would lower these chances.

**Secondary tests.** For each of the four changed settings: the same D with a 98.75% interval, which
allows for testing four at once. Standard errors combine traces and networks as above. The control
gets a 95% interval. These are reported as "ahead", "behind" or "unclear" and cannot rescue a
failed primary test.

**Always reported, whatever the outcome:** each source alone; each network alone; total cost, SLO +
failure cost and pod-seconds; and the windows split by how steady they are (highest one-minute mean
below 1.1 times the window's mean, or not), because the last win came mostly from steady traffic.

## 5. A harder opponent

Retuning a rule is simpler than retraining a network, so a fair reader will ask about a rule tuned
on the new conditions. It is scored next to the primary test but does not decide it:

- **Real traffic:** split the days and owners into two random halves. Tune on one half, score on
  the other, then swap. Same 1,388 settings as before.
- **Changed simulator:** the same with the 140 traces, with one target for all services (46
  settings, tolerance 0.10), because only the slower frozen simulator can run these settings.

If the networks beat the old rule but not this one, the report says so in the same sentence.

## 6. What I expect

Written by Claude Code before any run, so that the result can be compared with it.

- **Real traffic: "not shown" is more likely than a win.** The last win was largest at constant load
  (−0.0919) and reversed on bursty Poisson traffic (+0.0132). Six of the seven training families
  have no random noise at all, while every window here does.
- **Slower pods: most likely behind.** The networks' inputs then disagree with each other: arrivals
  look normal while utilization is high. The HPA rule reads only utilization.
- **Heavier and lighter database use:** the networks learned to react near one limit. I expect a
  smaller lead in both, and possibly none.
- **Slower start:** both should get worse. I have no strong expectation about the gap.

## 7. Order of work

Each step needs the one before it.

1. **Approve and publish this plan.** It goes to GitHub before any download, training or scoring.
2. **Write the code, tests first** (Section 8), in new files in this folder.
3. **Train runs 6 to 9, 11, 13 and 14.**
4. **Download the recordings and build the windows.** Plot them and check them for gaps. Score
   nothing.
5. **Publish the lock:** the code, the hash of every network and downloaded file, and the list of
   windows with their hashes. Pushed to GitHub before scoring.
6. **Score once.** The script refuses to start without the lock or if anything differs from it,
   and refuses to run a second time.
7. **Report** in this folder, the README and the paper, whichever way it goes.

A bug found after step 6 is fixed and reported as such, with both sets of numbers. Any change to
Sections 2 to 5 after step 1 is listed in Section 11 with its date and reason.

**Computer time on this Mac:** training about 45 minutes (the last three networks took 14 minutes,
side by side) and scoring about an hour at 4 processes. The download depends on the connection.

## 8. Code and its tests

| New file | Job |
|---|---|
| `recordings.py` | Read both recordings, choose windows, build traces, write the window list |
| `unfamiliar.py` | Run any controller under a changed setting; lock, score once, analyse |
| `check_unfamiliar.py` | The tests below |

`rl/` accepts only the default simulator settings. The networks never read those settings while
they run, so a small adapter in `unfamiliar.py` passes them the default and leaves `rl/` unchanged.

Tests that must fail first and then pass:

1. Under the default setting, the adapter gives exactly the costs of the existing one.
2. Each changed setting alters only its own field, and the database limit matches Section 3.2.
3. No changed setting alters how the networks' inputs are scaled.
4. The window list is identical when rebuilt from the same files and seed.
5. A made-up recording with a known shape gives the expected rate, peak and Poisson mean.
6. No window overlaps another from its file, and none crosses a gap.
7. The analysis returns a known D and standard error on made-up scores with days and owners.
8. Scoring refuses to start without the lock, with one changed byte, or a second time.
9. New seeds lie outside every range used before, and the leakage guard still passes.

`sim/`, `rl/` and `rl3/` stay byte-identical, and the 1,070 project tests and this folder's 72 must
still pass.

## 9. Limits that will remain

- Still a simulator, one application of five services, and one cost function.
- The World Cup logs are from 1998 and the Azure counts from 2019. Two recordings are not "real
  traffic in general".
- The level of each window is set by us, and Azure's behaviour within a minute is assumed.
- The same AI tool wrote the networks' code, this plan and the analysis.

## 10. Decisions approved on 2026-12-17

- The plan, with the pass rule in Section 4.
- Train 7 more networks instead of using only the 3 that exist.
- Download about 1.4 GB from `ita.ee.lbl.gov` and GitHub at step 4.

## 11. Changes after approval

| Date | Change | Reason |
|---|---|---|
| 2026-12-17 | Run 14 replaces run 10 in Section 2. Made before any training | Half of run 10's training traces were used in a pilot trial, which the plan had missed. It had left out run 12 for the same reason |

## Sources

- World Cup 1998: M. Arlitt and T. Jin, *1998 World Cup Web Site Access Logs*, August 1998,
  <https://ita.ee.lbl.gov/html/contrib/WorldCup.html>. The page asks for a copy of any
  publication that uses the logs.
- Azure Functions 2019: M. Shahrad et al., *Serverless in the Wild: Characterizing and Optimizing
  the Serverless Workload at a Large Cloud Provider*, USENIX ATC 2020,
  <https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md>.
