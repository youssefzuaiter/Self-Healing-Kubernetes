# Paper plan: workshop paper on Stages 2 and 3

Status: approved 2026-12-05. After the literature phase (`LITERATURE.md`), you accepted the new
gap sentence and positioning on 2026-12-05. Nothing here is drafted yet.

## Settled with you

- **Form:** a workshop paper, 8 pages plus an appendix, in a standard ML-conference style,
  so it can be cut to 4 pages for a venue that asks for that. The venue is open: no 2027
  call that fits was out on 2026-12-05.
- **Scope:** Stages 2 and 3 as one story.
- **Thesis, in your words:** *PPO autoscalers in a simulated microservice mesh
  over-provision, and simple baselines win even after targeted fixes.*

## To confirm

- **Title.** Three candidates:
  1. *Extra Pods Buy Nothing: PPO Autoscalers Over-Provision in a Simulated Microservice
     Mesh*
  2. *Simple Rules Still Win: A Pre-Registered Study of PPO Autoscalers and Three Targeted
     Fixes*
  3. *Do Graph-Based PPO Autoscalers Beat Simple Rules? A Pre-Registered Negative Result*
- **Contributions.** These are my proposals; edit, drop or add. C1 to C3 carry the thesis.
  C4 and C5 are optional.
  - **C1, the comparison.** Six PPO architectures were each trained on 10 seeds: flat
    MLPs, GATv2, GATv2 with self-loops, a complete-graph variant and GATv2 + GRU. Five were
    tuned, and the complete-graph variant inherited its configuration. They were evaluated
    once on a held-out suite against three baselines that were not tuned on the training
    distribution. Every learned model had a higher cost than every baseline: all 18
    intervals lie above 0.
  - **C2, the diagnosis.** The extra cost is resources. Learned controllers used about
    41k–50k pod-seconds per episode against about 28k for the scaling baselines, at about
    the same SLO and failure cost. The extra pods bought no service quality.
  - **C3, the fixes.** Three targeted fixes were pre-registered with an exit rule fixed
    before any screening run:
    - F1, symmetric actions;
    - F2, a reward normalized by `static`'s cost;
    - F3, a hold-biased start.

    None met the rule. The best pair scored −0.325 against a threshold of −0.378.
  - **C4, the graph result (optional).** Among learned models, message passing and
    recurrence each lowered cost significantly: `D_msg` and `D_rec` both reject a zero mean
    under Holm. Graph structure helps PPO, but not enough to beat simple rules. If kept, it
    must say that `D_rec` does not survive the `TRUNC-BOOT` variant: its 95% t-interval
    there is [−0.049, +0.048].
  - **C5, the artefact (optional).** A deterministic, open simulator with its safety
    shield, plus 1,288 tests and mutation checks.
- **Gap sentence (accepted 2026-12-05).** *Zhang et al. (2026) found that a calibrated
  threshold rule cost less than six deep-RL algorithms when scaling a single service, and
  left multi-service scaling open. That is the setting graph-based autoscalers are built
  for, since scaling one service changes the load on the services it calls. We ask whether
  simple rules still win there, against PPO policies that see the call graph, and if so why,
  using a protocol fixed before the data.* It replaces the earlier placeholder, which said
  RL autoscalers are *usually* compared with untuned rules. The literature does not support
  "usually": Autothrottle, for example, tuned its rule baselines.
- **Positioning against Zhang et al. (2026).** The paper does not claim to be first to find
  that rules beat RL in simulated autoscaling. It differs in six ways:
  - a multi-service mesh with a shared database that cannot scale;
  - topology-aware policies (GATv2, GATv2 + GRU);
  - about 20 times the training budget (1,036,800 steps per run) and 10 seeds;
  - baselines not tuned on the training distribution, which still win;
  - the pod-seconds diagnosis at about the same SLO and failure cost (C2);
  - three pre-registered fixes with an exit rule (C3).

  Their RL agents also held more replicas than the rule, which agrees with C2 and is cited
  as such.

## Sections

The page budget is for 8 pages of main text.

| # | Section | Pages | Purpose |
|---|---|---|---|
| 1 | Introduction | 0.9 | Problem, gap, thesis, contributions C1–C3 (C4–C5 if kept) |
| 2 | Related work | 0.6 | Autoscaling rules, ML/RL for microservices, rigour in deep RL |
| 3 | The simulated mesh | 1.0 | Topology, dynamics, shield, reward, workloads, score S, baselines |
| 4 | Learning and evaluation protocol | 1.0 | PPO, models, tuning, seeds, checkpoint selection, held-out test, pre-registration |
| 5 | Results: PPO against simple rules | 1.4 | C1, C2, C4 |
| 6 | Results: three targeted fixes | 1.4 | C3, the critic and training-stability findings |
| 7 | Discussion and threats to validity | 1.2 | Why the rules win (hypotheses), the three skeptic objections, lessons |
| 8 | Conclusion | 0.3 | One paragraph |
| – | Appendix | open | Full tables, per-seed results, reproducibility, secondary variants |

### 1. Introduction

- Open with the setting: scaling one service changes the load downstream; pods take time
  to boot; capacity costs money.
- RL, and graph RL in particular, looks like a natural fit, because a policy can see the
  call graph and the recent past.
- The gap sentence (see above).
- **What we did:** a staged study in which every rule was fixed before the data it
  governs, and the RL side was given the advantage: tuning, ten seeds and three targeted
  fixes, against untuned rules.
- **The headline:** over-provisioning, and the baselines win, stated with its scope.
- The contribution list.

### 2. Related work

Every citation comes from the verified list in `LITERATURE.md`. Nothing is cited from
memory. The closest prior work is Zhang et al. (2026), placed first. These are the four
strands:

- **Autoscaling rules:** the Kubernetes HPA documentation, threshold and queueing-based
  autoscalers.
- **ML and RL for microservice resources:** FIRM (OSDI 2020), Sinan (ASPLOS 2021), and
  graph-based autoscalers, which still need a search.
- **Rigour and negative results in deep RL:** Henderson et al. 2018; Agarwal et al. 2021;
  Engstrom et al. 2020; Karl et al. 2024, "Embracing negative results".
- **Methods used:** PPO (Schulman et al. 2017), GATv2 (Brody et al. 2022), GAE, Holm
  (1979), and PopArt (van Hasselt et al. 2016), for the critic-scale discussion.

### 3. The simulated mesh

- **Figure 1:** the topology, a Gateway calling Auth, Catalog and Order, which all call a
  Database that cannot scale. It also shows the control loop: observation → policy →
  shield → token → `env.step`.
- **Dynamics:** 1 s substeps and 5-substep control steps; 360 steps per episode, which is
  30 simulated minutes; FIFO queues with timeouts and retries; database contention.
- **Capacity:** 20 s boot, 30 s scale-down cooldown and a 28-pod quota. Each of the four
  scalable services takes an action of −1, 0, +1 or +2.
- **Reward:** the negative weighted cost, with SLO 2.0, failure 5.0, resources 0.5 and
  scaling 0.2.
- **Workloads:** the seven workloads.
- **Score:** S, the mean over traces of ln(cost / `static` cost). Lower is better, and
  `static` scores 0.
- **Baselines:** `static`; `sim_hpa`, a proportional utilization rule inspired by the
  HPA; and `tuned_reactive_threshold`. The text says plainly that none was tuned on the
  RL training distribution.

### 4. Learning and evaluation protocol

- **PPO:** shield in the loop, so the loss scores the sampled action and never the
  approved one. GAE, 5 epochs × 4 minibatches, separate actor and critic, and about 53k
  parameters per model.
- **Models:** M1, M2, M3, M3-self-loop, M4 and M3-complete.
- **Tuning (Gate 2B):** 8 configurations × 2 seeds × 5 models, scored on validation only.
- **Final runs (Gate 2C):** 10 seeds, 360 iterations. The selected checkpoint is the best
  of 19 on the 21 validation traces.
- **The held-out test:** 25 traces, 7 canonical and 18 for generalization. They were run
  once, after a commit that pinned every checkpoint and the analysis code.
- **Statistics:** the primary family `D_msg` and `D_rec`, with Holm at α = 0.05. The
  baseline comparison is descriptive, with intervals only.
- **Stage 3 protocol:** a spec signed off before any run, a sealed suite, screening on
  validation and an exit rule. The rule: continue only if the best pair's mean is below
  the better baseline + 0.05, a threshold fixed before screening.

### 5. Results: PPO against simple rules

- **Table 1:** canonical S for every controller, from the Gate 2C report.
- **Figure 2:** the 18 intervals S(model) − S(baseline), all above 0. This exists already
  as `results/gate2c/gate2c_results_claim4.svg`.
- **Figure 3 (new):** the key figure for C2. It plots pod-seconds against SLO + failure
  cost for every controller. Learned models sit far to the right at the same height as
  the scaling baselines.
- **Table 2:** a subset of the mandatory metrics: SLO, failure, resource and scaling cost,
  pod-seconds, p95 and overrides.
- **C4:** `D_msg` +0.047 [+0.008, +0.086]; `D_rec` −0.049 [−0.083, −0.015].
- **`CONST-QUOTA`:** 33 tuning checkpoints followed the trivial "scale to quota, then hold"
  policy. No final checkpoint matches it exactly, but they use a similar number of pods:
  41k–50k pod-seconds against the reference's 50k.

### 6. Results: three targeted fixes

- **Why each fix.** Each traces to a Gate 3A diagnostic:
  - F1: a uniform random policy reaches the quota at step 7 (median) with the +2 action and
    at step 16 without it (D1).
  - F2: `static`'s episode cost spans a 78-fold range, so a few expensive traces dominate
    the raw reward (D2).
  - F3: training starts from a policy that already favours holding.
- **Design:** 2 models × 5 arms × 3 seeds = 30 runs; selection rules and an exit rule fixed
  in advance.
- **Figure 4 (new):** arm means with per-seed points against the baseline lines and the
  exit threshold.
- **Result:** the exit rule fails. M3-self-loop F123 scores −0.325 and M4's best is F0, with
  no fix. Every arm averages above both baselines.
- **Two mechanisms, descriptive:**
  - the critic's explained variance drops by 0.18–0.30 in every F2 arm;
  - 26 of 30 runs end worse than their best checkpoint, and two end exactly at `static`'s
    score.

### 7. Discussion and threats to validity

- **Why might rules win here?** These are hypotheses, labelled as such:
  - The database cannot scale, and beyond about 28k pod-seconds extra pods did not lower
    SLO cost. The cost-optimal policy may therefore be "few pods", a narrow target.
  - Per-step resource cost competes with rare, large SLO penalties.
  - A 20 s boot delay stretches credit assignment.
- **The three skeptic objections:**
  1. **Scope:** answered by the title and claim, which cover PPO in this simulator only.
  2. **"RL didn't train":** the configurations were tuned; the score uses the best of 19
     checkpoints, so late degradation cannot explain the gap; and three fixes targeted
     diagnosed failure modes. Still untested: longer budgets, other algorithms (SAC,
     DQN), value normalization and residual RL.
  3. **Untuned baselines:** this favours RL, yet the rules still win.
- **Other threats:**
  - the validation traces are reused for selection, so its scores are optimistic;
  - the score S is one choice of metric;
  - the "HPA" baseline is inspired by the HPA, not the real one;
  - there is one simulator configuration;
  - nothing ran on a real cluster.
- **Lessons:**
  - compare against tuned simple rules;
  - report pod-seconds next to SLO cost;
  - fix stopping rules before screening.

### 8. Conclusion

One paragraph: the thesis, the scope and the next step, residual RL on top of a rule.

### Appendix

- Per-seed and per-trace tables for Stages 2 and 3.
- The generalization suite, the last-finite checkpoints, and the secondary variants
  `TRUNC-BOOT` and `GAMMA-1`.
- Tuning near-ties (Gate 2B).
- Stage 3 power analysis (σ_plan 0.06, N = 15), recorded but unused.
- Reproducibility: commits, specs, 1,288 tests, mutation checks and run times.
- Statements: AI-use disclosure (Claude Code wrote the implementation under audited specs),
  data and code availability, ethics, conflicts and funding.

## Evidence map

| Claim | Source in the repository |
|---|---|
| C1, Table 1, Figure 2 | `results/gate2c/GATE2C_RESULTS_REPORT.md` §5–6, `gate2c_analysis.json` |
| C2, Table 2, Figure 3 | the same report §7.5; `gate2c_analysis.json` under `metrics` |
| C3, Figure 4 | `results/stage3/gate3b/GATE3B_REPORT.md` §3–4, `gate3b_selection.json` |
| C4 | the Gate 2C results report §3 |
| D1 and D2 motivation | `results/stage3/gate3a/GATE3A_REPORT.md` §3 |
| Critic and stability | the Gate 3B report §2 and §5 |
| Protocol | `docs/SPEC_03_RL_TRAINING.md`, `docs/SPEC_04_STAGE3.md` |

## Before submission

1. Your audit of the Gate 3B report, since the paper quotes it.
2. A literature phase with every citation checked. Done 2026-12-05; two details are left
   for formatting: GAE's venue and a DOI for MS-RA.
3. Anonymity for double-blind review: the public GitHub repository names you, so the
   submission links to an anonymized copy.
4. The AI-use statement in the form the chosen venue asks for.
5. The venue, once a 2027 call fits. The page cut follows from it.

## Next steps once you approve

Literature phase, then the figures (3 and 4 new, 1 drawn), then a section-by-section
draft, then an internal review round.
