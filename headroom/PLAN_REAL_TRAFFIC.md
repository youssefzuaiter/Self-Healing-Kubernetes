# Plan: can the networks learn to handle real traffic?

**Status: approved by the author on 2026-12-18 ("Approve and publish"), as drafted on 2026-12-18.
Nothing ran before the plan was on `main`.**

**Stopped on 2026-12-18 at the first stopping point (Section 6).** The new teacher led the opponent by
0.0129, and 0.03 was needed. No network was trained, and the Huawei recordings were not downloaded.
The numbers are in [README.md](README.md#training-on-real-traffic-stopped-at-the-first-check). The text
below is the plan as approved, apart from the details listed in Section 12.

The networks beat a tuned HPA rule by about 1.7% on generated traffic and lost to it by about 3.8%
on recorded traffic ([README.md](README.md#test-on-unfamiliar-conditions)). This plan changes how
they are trained, then tests them once on recordings that nobody in this project has opened. It is
exploratory work after Stage 3, like the rest of this folder: not a stage, no frozen file changes,
and the sealed suite stays closed.

## 1. Questions

1. **Primary.** After training on recorded traffic, do the networks beat the best simple rule on
   recordings from systems they have never seen?
2. **Secondary.** Are they better there than the ten networks that lost?

Real traffic still drives a simulator here. This plan says nothing about a real cluster.

## 2. Why the networks lost, and what changes

They ran too few pods. On the 36 windows where they cost over 10% more than the rule, they used
14% fewer pod-seconds and had 52% more SLO and failure cost. Their teacher, the planner, was also
over 10% worse on 35 of those 36. Two possible causes, neither tested yet:

| Possible cause | Change |
|---|---|
| **The teacher assumes steady traffic.** It prices every action as if traffic stayed at the last step's mean, so spare pods look like waste | A teacher that prices actions against traffic that moves (Section 4) |
| **The training traffic was too tidy.** Six of the seven generated types have no random noise | Half of the training traffic comes from recordings (Section 3) |

The network's inputs and architecture stay the same. It already sees the last steps through its
memory, so it can tell jumpy traffic from calm traffic. A rule with one fixed target cannot. That
is the main reason to think that it could win.

## 3. Traffic

Three groups that never mix:

| Group | Source | Split |
|---|---|---|
| **Training** | Azure Functions 2019 and World Cup 1998, already on this Mac | The 165 owners used in the last test and 83 others; 23 of the 33 days |
| **Development** | The same two recordings | 100 owners never used before; the other 10 days |
| **Test** | Huawei Cloud 2023, two platforms. Not downloaded until Section 8, step 6 | All of it |

The 255 windows of the last test can no longer test anything, but they can train. World Cup days
were all used in that test, so development scores on them are weaker evidence than those on Azure.
348 Azure owners have a window busy enough to use: 165 + 83 + 100.

**The test recordings:**

| | Huawei private cloud | Huawei public cloud |
|---|---|---|
| What it records | Requests per second, 200 functions, 141 days | Requests per minute, 5,093 functions, 26 days |
| Windows | Up to 3 per function, on different days | Up to 3 per function, on different days |
| Independent unit | Function, all that qualify | Function, the first 300 that qualify in a random order |
| Download | 1.2 GB, Google Drive | 9.7 MB, Google Drive |
| Terms | CC BY 4.0 | CC BY 4.0 |

**Windows** are built as in [PLAN_UNFAMILIAR.md](PLAN_UNFAMILIAR.md) Section 3.1: 30 minutes, at
least 100 requests a minute on average, rates joined with straight lines (10-second bins for
per-second recordings, 1-minute bins for the others), scaled so that the highest one-minute mean
is drawn evenly from 100 to 800 requests/s, then a Poisson count for each second. A window is
redrawn only if the recording has a gap. Controller scores play no part in any choice. In training,
windows may overlap, and each use gets a new level and new noise.

**Seeds.** Every new random choice, including new generated traces, uses seeds from 960,000,000 to
969,999,999. None of them has been used before.

**Not used:** Azure Functions 2021 (18 MB for two weeks, so probably too few busy functions), and
Azure's language-model traces (two services, so too few independent units).

## 4. Teachers and training

The method stays the same: the network drives the simulator, the teacher prices every action at
each state it reaches, and the network learns the cheap ones. All settings stay as they were (12
rounds, 84 episodes per round, same learning rate, same loss), except the teacher and the traffic.

| Teacher | How it prices an action |
|---|---|
| **Steady** (the old one) | Traffic stays at the last step's mean for the next 2 minutes |
| **Actual future** | The traffic that really came next. The network never sees it, so it can only learn what is right on average. The code exists. One earlier trial, on generated traffic with a different loss weight, did worse than the steady teacher |
| **Typical moves** (new) | The average over 8 futures. Each is a 2-minute stretch from another moment of the same 30 minutes, scaled to start at the last step's mean. So the teacher knows how jumpy this traffic is, but not what comes next |

After the first action, each lookahead continues with a simple rule. For the new teacher this is
the best of five on the development windows: the opponent of Section 5 (if that is an HPA rule), or
an HPA rule with target 0.6, 0.7, 0.8 or 0.9.

**Trials.** Four new settings, B to E, with three networks each. They are scored on the development
windows next to three of the existing networks, A:

| Setting | Teacher | Traffic per round |
|---|---|---|
| A | Steady | 84 generated. Already trained (runs 3, 4 and 5) |
| B | Steady | 42 recorded, 42 generated |
| C | Actual future | 42 recorded, 42 generated |
| D | Typical moves | 42 recorded, 42 generated |
| E | Typical moves | 84 generated |

"Generated" keeps its mix: half usual, half near the database limit. Recorded means equal parts
Azure and World Cup. A, B, D and E together show which of the two causes matters.

**Final networks.** Ten new runs with the best of B to E by mean development score, each with its
own traces. The last network of each run is used; none is picked.

## 5. The opponent

The last test showed that a rule tuned on recorded traffic is much harder to beat: networks lost to
it by 0.0647, against 0.0370 for the published opponent. The networks now learn from recordings, so
the rule does too.

- Tune both simple rules on the training windows: the HPA rule with 2,760 settings (the default
  target of 0.70 is one of them) and the threshold rule with 231.
- The better of the two on the development windows is **the opponent**. It is fixed before any
  network of Section 4 is trained.

Also scored, for description: the old opponent, `sim_hpa`, `tuned_reactive_threshold`, `static` and
the ten old networks.

## 6. Two points where the work stops early

S is ln(cost / `static` cost) and lower is better, as before. Development scores average the
windows within an owner or day, then the units, then the two sources.

1. **After building the new teacher, before any training.** It runs as a controller on the
   development windows. **Stop if it is not at least 0.03 better than the opponent.** On generated
   traffic the networks kept about half of their teacher's lead (0.0167 of 0.0343), and half of
   0.03 is about the smallest lead the test can find.
2. **After the trials.** **Stop if the best setting's mean is not at least 0.01 better than the
   opponent.** The best of four is flattered by the choice, so a smaller lead would mean little.

If the work stops, the Huawei recordings are never downloaded and stay usable for a later test. The
stop and its numbers are reported in this folder.

## 7. The test and the pass rule

**One number.** D is the new networks' mean S minus the opponent's, so **D below 0 means that the
networks win**. Average D within each function, then within each source, then over the two sources.
Its variance is a quarter of the sum of the two sources' squared standard errors, plus the variance
between networks divided by 10. The 95% interval uses ±1.96 standard errors.

| 95% interval for D | What the report will say |
|---|---|
| Entirely below 0 | The networks beat the tuned rule on these two recordings |
| Includes 0 | Not shown. This is not evidence of a tie |
| Entirely above 0 | The tuned rule is better on these recordings |

**Secondary.** The same calculation against the ten old networks, with its own 95% interval. The
report will give it next to the primary result. It cannot rescue a failed primary test.

**How sure the test can be.** With 100 private and 300 public functions, the chance that the
interval is entirely below 0. Each range runs from "the windows of one function are identical" to
"they are independent". The spread between functions is unknown, so three values from the last test
are shown.

| Spread between units, and where it was seen | True D −0.05 | −0.03 | −0.0167 | −0.01 |
|---|---|---|---|---|
| 0.27: old networks against the retuned rule, Azure | 88% to 100% | 47% to 90% | 18% to 44% | 9% to 19% |
| 0.13: the same, World Cup | 100% | 97% to 100% | 58% to 95% | 25% to 57% |
| 0.07: `sim_hpa` against the retuned rule, Azure | 100% | 100% | 95% to 100% | 58% to 91% |

The large spread came from the windows that went badly wrong. If training fixes those, the spread
should shrink too. If it does not, only a large win can be found.

**Stop before scoring** if fewer than 60 private or 100 public functions qualify.

**Always reported, whatever the outcome:** each source alone; each network alone; cost, SLO +
failure cost and pod-seconds; steady and other windows; how many windows cost over 10% more or less
than the opponent; and all controllers on 420 new generated traces, to show whether the old win was
lost on the way.

## 8. Order of work

Each step needs the one before it.

1. **Approve and publish this plan.** It goes to GitHub before any run or download.
2. **Write the code, tests first** (Section 9), in new files in this folder.
3. **Build the training and development windows. Tune the rules. Check the new teacher** (first
   stopping point).
4. **Run the trials** (second stopping point).
5. **Train the ten final networks, then publish their hashes** with the code and the opponent's
   setting.
6. **Download the Huawei recordings and build the windows.** Plot them and check them for gaps.
   Score nothing.
7. **Publish the lock:** the hashes of all code, networks, downloads and windows. Pushed to GitHub
   before scoring.
8. **Score once.** The script refuses to start without the lock or if anything differs from it, and
   refuses to run a second time.
9. **Report** in this folder and the README, whichever way it goes. The paper changes only if the
   author asks for it.

The window code for step 6 is written from Huawei's published description and made-up files. If the
real files differ, the reader is corrected before scoring and the change is listed in Section 12. A
bug found after step 8 is fixed and reported as such, with both sets of numbers.

**Computer time on this Mac,** about 7 hours in total, in parts that can run on different days:

| Part | Estimate | Based on |
|---|---|---|
| Tuning the rules, checking the teacher | 30 minutes | 0.13 ms per rule episode, 0.35 s per labelled episode, timed on a made-up trace |
| Trials, 12 networks | 2 hours | 15 minutes for three networks side by side last time; about 40 with 8 futures |
| Final training, 10 networks | up to 3 hours | The same |
| Scoring | 1 to 2 hours | 0.25 s per network episode, up to about 38,000 episodes at 4 processes |

## 9. Code and its tests

| New file | Job |
|---|---|
| `moves.c` | The new teacher. It includes `teacher.c`, as that file includes `fast.c` |
| `real_traffic.py` | Windows of all three groups, tuning, trials, final training, lock, scoring |
| `check_real_traffic.py` | The tests below |

Tests that must fail first and then pass:

1. With 8 identical steady futures, the new teacher gives exactly the old teacher's prices.
2. Changing the traffic that really comes next does not change the new teacher's prices, as long as
   the 8 stretches it uses stay the same.
3. On a made-up trace that jumps often, the new teacher keeps more pods than the old one. On a
   constant trace they act the same.
4. No owner, day or function is in two groups.
5. The same files and seed give identical windows.
6. A made-up Huawei file with a known shape gives the expected rate, peak and Poisson mean, and
   gaps are skipped.
7. The analysis returns a known D and standard error on made-up scores.
8. Each stopping point stops when its number is missed, and the download refuses to start before
   the final networks' hashes are published.
9. Scoring refuses to start without the lock, with one changed byte, or a second time.
10. New seeds lie outside every range used before, and the leakage guard still passes.

`sim/`, `rl/`, `rl3/` and every file in the published lock stay byte-identical, and the 1,070
project tests and this folder's 102 must still pass.

## 10. What I expect

Written by Claude Code before any run, so that the result can be compared with it.

- **Against the old networks: a clear improvement.** The teacher's blind spot is large, and the old
  networks never saw recorded traffic.
- **Against the tuned rule: a win is less likely than not.** The networks must make up about 0.065.
  Stopping at one of the two points would not surprise me.
- **Both changes matter, the teacher more.** With the steady teacher, recorded traffic teaches the
  network to copy a planner that itself does badly there.
- **Generated traffic: part of the old win is lost,** because half of the training moves away from
  it and spare pods cost something on smooth traffic.

## 11. Limits that will remain

- Still a simulator, one application of five services, and one cost function.
- Both test recordings come from one company, and they count calls to cloud functions, not visits
  to a web site. They are not "real traffic in general".
- The public recording does not say which functions belong together. If related functions move
  together, the interval is too narrow.
- The level of each window is set by us, and per-minute recordings are smooth within a minute.
- The same AI tool wrote the networks' code, this plan and the analysis.

## 12. Decisions approved on 2026-12-18

- The plan, with the pass rule in Section 7 and the two stopping points in Section 6.
- Training and tuning on the 255 windows of the last test, which can then never be a test again.
- Downloading about 1.2 GB from Huawei's links on Google Drive at step 6.

### Details filled in, and changes after approval

| Date | Detail or change | Reason |
|---|---|---|
| 2026-12-18 | The fixed sets hold 3 windows per owner and 10 per day: 974 for tuning the rules, 400 for development | The plan did not say how many. Set before any controller ran on them |
| 2026-12-18 | A future never goes above the highest second of its own 30 minutes, and a step with under 1 request/s counts as 1 when scaling | Without this, a stretch that starts near silence would be scaled up without limit |
| 2026-12-18 | In the Huawei recordings, a gap is a missing row or value. Zero requests are a real value, as for Azure | The plan defined gaps only for the earlier recordings |
| 2026-12-18 | The HPA grid has 2,748 different settings, not 2,760 | 12 settings were counted twice |

## Sources

- Huawei Cloud 2023: A. Joosen et al., *How Does It Function? Characterizing Long-term Trends in
  Production Serverless Workloads*, ACM SoCC 2023,
  <https://github.com/sir-lab/data-release/blob/main/README_data_release_2023.md>.
- Azure Functions 2019 and World Cup 1998: as in [PLAN_UNFAMILIAR.md](PLAN_UNFAMILIAR.md#sources).
- Azure Functions 2021 and the language-model traces, not used:
  <https://github.com/Azure/AzurePublicDataset>.
