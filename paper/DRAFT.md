<!--
Working draft, round 1, revised 2026-12-05 after internal review round 1
(paper/review/REVIEW_ROUND1.md). The round 0 text is kept in paper/review/DRAFT_R0.md.
Round 1 applied every review item except S2 (the per-trace table), as you chose.
Notes for the author, not paper text:

- Title: candidate 3 of PLAN.md with the fallback subtitle "Under a Protocol Fixed in
  Advance" (review M7). The paper no longer says "pre-registered" about this study.
- Section 4, last paragraph, states which parts of the protocol were pushed before the
  runs, from GitHub's push record. It does not claim the repository was public then.
  The stage-3 branch was first pushed 2026-12-07 08:26 UTC (GitHub activity record), so
  the Stage 3 sentence now says SPEC_04 reached GitHub only with its results.
- Round 2 (paper/review/REVIEW_ROUND2.md) found five small problems in the round 1 text,
  N1-N5. All five are fixed; the round 1 text is kept in paper/review/DRAFT_R1.md.
- Contributions C1-C7 were confirmed by the author on 2026-12-23 ("Keep all seven").
- C4 is written the way the Gate 2C report reads: message passing over the call graph
  RAISED cost (D_msg > 0), recurrence lowered it. PLAN.md's C4 had the D_msg direction
  reversed.
- Section 6 quotes the Stage 3 pod-seconds replay (paper/analysis/STAGE3_PODSECONDS.md).
  Its register entry S3-44 was accepted as revised on 2026-12-09 and goes into SPEC_04
  1.0.2. The audit corrected one sentence of the note (M4 F2 seed 13001 reproduces
  CONST-QUOTA exactly); the paper does not use that sentence.
- The Gate 3B report was audited and accepted on 2026-12-09; Section 6 quotes it.
- Citations: visible author-year, then a hidden "ref:" comment marker with the key from
  LITERATURE.md. The draft cites 44 distinct keys, all in that file. Round 1 recorded
  read scopes for 13 entries and narrowed the sentences that went beyond them (review
  M6). Eleven entries carry no scope line: ten are cited only to name a method or tool
  (PPO, GAE, Adam, GATv2, GRU, Holm, the bootstrap, Gymnasium, PyTorch, NumPy), and the
  Kubernetes page was fetched and its content recorded.
- References (ARS Phase 5a), formatted 2026-12-07: APA 7th list below, and
  paper/references.bib for LaTeX. 44 entries, no orphans either way; every DOI and arXiv
  ID resolved. Six corrections and six flagged items are in paper/review/CITATION_AUDIT.md.
- Word count: 4,630 words of prose in Sections 1-8 against a target of about 4,490
  (+3%). By section: 1 +12%, 2 +19%, 3 +13%, 4 +17%, 5 -27%, 6 +9%, 7 -3%, 8 +1% (after round 2).
  Section 5 is short in words because Table 1 and Figures 2-3 fill its page budget.
  Sections 2-4 are the place to cut if the venue's page limit binds.
- Checked: Tables 1 and 2 match gate2c_analysis.json, the Gate 2C report and
  stage3_podseconds.json cell by cell.
- Abstract (ARS Phase 5b), written 2026-12-07: English only, as CONFIG.md sets. 265
  words, inside the ARS conference range of 200-500; cut it if the venue's limit is
  lower. Its counts were rechecked against gate2c_analysis.json (18 intervals, all above
  zero) and stage3_podseconds.json (28 of 30 runs above the threshold rule). Six
  keywords, none repeating the title.
- LaTeX (ARS Phase 7), 2026-12-07: main.tex and main.pdf (17 pages, article class,
  11 pt, apacite citations), built with `tectonic main.tex`. tools/md2tex.py regenerates
  main.tex from this file; its docstring gives the steps. The PDF's reference list is the
  APA 7 list below, not apacite's APA 6 output. The build found two in-text APA errors,
  now fixed: multi-citation order (2 places) and initials for the two Zhang papers
  (CITATION_AUDIT.md items 7-8). Figure 2 comes from the repository SVG with its title
  removed; its row labels still read tuned_reactive_threshold.
- ICLR 2027 style, 2026-12-07: iclr2027/main.tex and main.pdf, built with
  `cd iclr2027 && tectonic main.tex` against the official style files, unmodified
  (`tools/md2tex.py --iclr` regenerates it). 15 pages; the main text runs about 10.5 pages,
  against ICLR's 9-page main-track limit. Each workshop sets its own limit, so the cut waits
  for the workshop. Citations and references come from references.bib through the ICLR
  style. Keywords go in the OpenReview form, not the PDF.
- AI-use statement and CRediT rewritten 2026-12-14 in ICLR 2027's form, from the author's
  answers (ideas and critiques from Gemini and ChatGPT; no hands-on checking by the author;
  full responsibility accepted). Ledger, form version and placement:
  paper/AI_USE_DISCLOSURE.md. The author confirmed the text as accurate on 2026-12-14.
- 2026-12-14, from the number check (paper/NUMBERS_TO_CHECK.md): Section 4 now says the
  Stage 2 spec was signed off and pushed on 2026-11-27, a day after a draft of it
  (1.0.0-rc4, `2b1b937`, pushed 2026-11-26 13:45 UTC). The AI-use statement no longer says
  every number is in the repository: the "9 of them were selected" count comes from
  ~/rl_autoscaler_artifacts/gate2b_diagnostic/all33/SUMMARY.md.
- 2026-12-14: Sections 1 and 2 no longer say Zhang et al.'s rule beat all six RL
  algorithms on cost. Their Table 2 has DDPG cheaper, with 300–989 SLO violations, which
  their caption's cut-off excludes. LITERATURE.md records the check.
- 2026-12-16, the imitation follow-up (headroom/README.md) is in:
  - New Section 7 and Table 3. Discussion is now Section 8 and Conclusion Section 9.
  - New contribution C6, "Learning to scale by imitation" in Section 2, and four sources.
  - The abstract, Sections 1, 8 and 9, the statements and the appendix outline changed to
    match. "Every rule that decided an outcome was committed before the data" now covers
    Stages 2 and 3 only, because the follow-up's rules were not committed in advance.
  - The AI-use statement now covers the follow-up. The author confirmed the new text as
    accurate on 2026-12-16.
  - The title is unchanged. It is still true: it asks about PPO.
  - Sections 1-9 now have about 5,900 words. The abstract has 316. In the ICLR style the main
    text runs about 12.5 pages (10.5 before), so the cut for a workshop is now larger. The
    counts above are from before this change.
- 2026-12-17, the test on real traffic (headroom/README.md) is in:
  - New Section 8 with Tables 4 and 5. Discussion is now Section 9 and Conclusion Section 10.
  - New contribution C7, and two sources: the World Cup logs and the Azure Functions paper.
  - The abstract, Sections 1, 7, 9 and 10, the statements and the appendix outline now say that
    the follow-up's win does not hold on real traffic.
  - Corrected: "about 1.7% on a typical trace" now reads "on average". It is the geometric mean
    over traces. The median gain is 0.6%, which Section 7 now gives.
  - Corrected: the networks cost less on 277 of the 420 traces, not 287. Ten traces are exact ties
    that rounding noise had counted as wins.
  - The AI-use statement has new text. The author confirmed it as accurate on 2026-12-18: see
    AI_USE_DISCLOSURE.md.
- 2026-12-18, the second planner (headroom/PLAN_REAL_TRAFFIC.md), stopped at its first check, is in:
  - Section 8 ends with a note on it. Sections 9 and 10 and appendix item H changed to match. The
    abstract, the introduction and the contributions are unchanged.
  - The AI-use statement says two new things. The author confirmed them as accurate on
    2026-12-18: see AI_USE_DISCLOSURE.md.
- 2026-12-20, the second attempt (headroom/PLAN_FORESIGHT.md), stopped after nine trial networks, is in:
  - Section 8 ends with it and has a new Table 6. Sections 9 and 10 and appendix item H changed to
    match. The abstract, the introduction and the contributions are unchanged.
  - Removed, because it is no longer true: "Whether recorded training traffic would help the
    networks remains untested."
  - The AI-use statement has new wording. The author confirmed it as accurate on 2026-12-20: see
    AI_USE_DISCLOSURE.md.
-->

# Do Graph-Based PPO Autoscalers Beat Simple Rules? A Negative Result Under a Protocol Fixed in Advance

*Anonymous author(s)*

**Abstract.** Graph-based deep reinforcement learning (RL) autoscalers read a microservice
call graph, so in principle they can anticipate downstream load that a per-service rule
cannot see. We test whether they beat simple rules when several services must scale
together. In a deterministic simulator of a five-service mesh whose shared database
cannot scale, we trained proximal policy optimization (PPO) policies with six
architectures, from multilayer perceptrons to a graph attention network with a recurrent
unit, on ten seeds each. Every selected checkpoint was evaluated once on held-out traces,
and every rule that decided a PPO outcome was committed before the data it governed. Every
learned model scored worse than every baseline, a fixed allocation and two scaling rules:
all 18 of the 95% intervals over seeds lie above zero. The learned policies used 42–77%
more pod-seconds than the scaling rules, for service-level-objective and failure costs
within 2% of theirs. Message passing over the call graph did not help; a variant whose
policy saw each service alone scored better. We then diagnosed two training problems,
exploration that drifts to the pod quota and a return dominated by expensive traces, and
screened three targeted fixes in 30 runs against an exit rule fixed in advance. No fix
met the rule, and 28 of the 30 policies still used more pods than both scaling rules on
the validation traces. In an exploratory follow-up, the best of these architectures learned
from a planner that tries every action in the simulator, instead of from PPO. On 420 new
traces from the training generator it beat a scaling rule tuned for the purpose, by about
1.7% on average, with equal service-level-objective and failure costs and 5% fewer
pod-seconds. The win did not carry over to real traffic. In a test whose plan was public in
advance, ten such networks cost about 3.8% more than the same rule on 255 windows recorded
from a web site and a serverless platform (95% interval 1.5% to 6.1%). So the architecture
can beat a tuned rule on its training traffic, where PPO could not, but the simple rules won
outside it. The findings are bounded to this simulator and these baselines. The simulator,
code, specifications and results are public.

**Keywords:** deep reinforcement learning, microservices, Kubernetes, resource
provisioning, over-provisioning, reproducibility

## 1 Introduction

Microservice applications split a request across services that call one another, so
scaling one service changes the load on the services it calls. A new pod takes tens of
seconds to become ready, and every pod costs money while it runs. The Kubernetes
Horizontal Pod Autoscaler uses a per-service proportional rule. It sets the replica count
from the ratio of observed to target utilization, skips small changes and delays
scale-downs (Kubernetes Authors, 2026)<!--ref:kubernetes2026hpa-->. It sees one service
and the present moment.

Deep reinforcement learning (RL) has been applied to resource management since Mao et
al. (2016)<!--ref:mao2016deeprm-->, and graph-based autoscalers go further by reading the
call graph. GRAF predicts tail latency with a graph neural network over the call graph
(Park et al., 2021)<!--ref:park2021graf-->. DeepScaler learns a spatiotemporal graph model
of the application (Meng et al., 2023)<!--ref:meng2023deepscaler-->. HGraphScale feeds a
hierarchical graph of containers to a deep RL scaling policy (Fang et al.,
2026)<!--ref:fang2026hgraphscale-->. A policy that sees the call graph and the recent past
could, in principle, anticipate downstream load in a way a per-service rule cannot.

Whether it does is less settled than the volume of work suggests. In a preprint, G. Zhang
et al. (2026)<!--ref:zhang2026rlscale--> compared an HPA-style rule at a 70% CPU target
with six deep RL algorithms on a single service. The rule cost less than every algorithm
that met their cut-off for SLO violations. They left
multi-service scaling open, which is the setting graph-based autoscalers are built for. We
ask whether simple rules still win there, against PPO policies that see the call graph,
and if so why.

We built a deterministic simulator of a five-service mesh whose shared database cannot
scale, with a safety shield between every policy and the environment. In Stage 2 we
trained PPO with six architectures, from MLPs to GATv2 with a GRU, on ten seeds each, and
evaluated every selected checkpoint once on held-out traces. In Stage 3 we diagnosed the
loss, fixed three training changes and an exit rule in advance, and screened the changes
in 30 runs. Every rule that decided an outcome in these two stages was committed before the
data it governed. The comparison favours RL: the policies were tuned on the training
distribution and the rules were not.

The rules won. On held-out traces every learned model scored worse than every baseline:
all 18 intervals of a model's score minus a baseline's lie above zero. The difference is
pods: 41,078–50,164 pod-seconds per episode against about 28,000–29,000 for the scaling
rules, with SLO and failure costs within 2% of the rules'. No fix met the exit rule, and
on the validation traces 28 of the 30 Stage 3 policies still used more pods than the
threshold rule. The finding is scoped to PPO, this simulator and these baselines.

We then asked whether the network or its training was at fault. We trained the same
architecture, on the same observations, to copy a planner that tries every action in the
simulator. On 420 new traces from the training generator it beat a rule tuned for the purpose
(Section 7). The gain is small, about 1.7% on average, and the follow-up is exploratory.

Last, we tested ten such networks on traffic recorded from real systems, with a plan and a
pass rule published in advance (Section 8). There they lost to the same rule, by about 3.8% on
average.

**Contributions:**

- **C1, a controlled comparison.** Six PPO architectures, 10 seeds each and about 20 times
  the training budget of the closest prior study, against rules not tuned on the training
  distribution. Every learned model costs more than every rule.
- **C2, a diagnosis.** The gap is resource cost: 42–77% more pod-seconds buy SLO and
  failure costs within 2% of the rules'.
- **C3, a repair attempt with rules fixed in advance.** Three fixes for diagnosed failure
  modes, with selection and stopping rules fixed before screening. None closes the gap.
- **C4, a graph result.** Among learned models, message passing over the call graph
  raised cost and recurrence lowered it. Neither brought PPO to the rules.
- **C5, an artefact.** The simulator, shield, training code, specifications and results,
  with 1,288 tests and mutation checks.
- **C6, a positive control (exploratory).** The architecture that loses to the rules under
  PPO beats a tuned rule when it copies a planner, on new traces from the same generator. So
  neither the architecture nor the observation explains PPO's loss.
- **C7, a test outside the training traffic.** Under a plan published in advance, that win does
  not hold on recorded web and serverless traffic. The simple rules are better there.

## 2 Related work

**Autoscaling rules and models.** Reviews cover autoscaling for cloud applications
(Lorido-Botran et al., 2014)<!--ref:loridobotran2014review--> and, since 2018, for
microservices (Xu et al., 2025)<!--ref:xu2025survey-->. Model-based alternatives solve a
queueing model at run time, as ATOM does with a layered queueing network (Gias et al.,
2019)<!--ref:gias2019atom-->.

**Learned resource management for services.** Several systems learn parts of the
problem:
- FIRM localizes SLO violations with an SVM, then adjusts fine-grained resources with RL
  (Qiu et al., 2020)<!--ref:qiu2020firm-->.
- Sinan uses learned models for QoS-aware resource management of microservices (Y. Zhang et
  al., 2021)<!--ref:zhang2021sinan-->.
- Rossi et al. (2019)<!--ref:rossi2019rl--> scale containers horizontally and vertically
  with RL.
- gym-hpa trains RL autoscalers on real clusters and reports gains over default scaling
  mechanisms (Santos et al., 2023)<!--ref:santos2023gymhpa-->.
- AWARE deploys RL autoscalers in production with safeguards (Qiu et al.,
  2023)<!--ref:qiu2023aware-->.
- Autothrottle pairs a learned controller with per-service heuristics and tunes its rule
  baselines by hand (Wang et al., 2024)<!--ref:wang2024autothrottle-->.

Decima learned cluster scheduling policies with RL over job dependency graphs and beat
hand-tuned heuristics (Mao et al., 2019)<!--ref:mao2019decima-->. Garí et al.
(2021)<!--ref:gari2021survey--> survey RL autoscaling.

The closest work is a preprint by G. Zhang et al. (2026)<!--ref:zhang2026rlscale-->. In a
single-service simulator calibrated to a Kind cluster, they compared PPO, DQN, A2C, SAC,
TD3 and DDPG with an HPA-style rule at a 70% CPU target, over five seeds. Among the
policies that met their cut-off for SLO violations, the rule had the lowest cost on every
workload. DDPG cost less but missed that cut-off on every workload. They also report that
the RL agents held more replicas on average. That agrees with our C1 and the direction of
our C2. We differ in five ways:
- a mesh with a bottleneck that cannot scale;
- topology-aware policies;
- about 20 times their 50,000-step budget, with 10 seeds;
- a per-term cost decomposition, with pod-seconds, on held-out traces;
- fixes with an exit rule fixed in advance.

**Learning to scale by imitation.** Copying an expert is an established alternative to RL.
DAgger lets the learner act, asks the expert what it should have done in the states it
reaches, and retrains (Ross et al., 2011)<!--ref:ross2011dagger-->. Three systems use
imitation to provision cloud resources:
- CILP copies a co-simulator that acts as an oracle, to provision virtual machines (Tuli et
  al., 2023)<!--ref:tuli2023cilp-->.
- IMITA copies an expert's scale-out decisions and carries them to new deployments
  (Hakimzadeh et al., 2021)<!--ref:hakimzadeh2021imita-->.
- DRPC trains distributed students to copy a central RL teacher (Bai et al.,
  2024)<!--ref:bai2024drpc-->.

Section 7 uses the same idea for a different purpose. Holding the architecture and the
observation fixed, it separates what the network can do from what PPO taught it.

**Rigour and negative results in deep RL.** Run-to-run variance can make deep RL results
hard to interpret (Henderson et al., 2018)<!--ref:henderson2018matters-->, and
implementation choices strongly affect on-policy results (Andrychowicz et al.,
2021<!--ref:andrychowicz2021matters-->; Engstrom et al.,
2020<!--ref:engstrom2020implementation-->). Results should therefore be reported with
intervals rather than point scores (Agarwal et al., 2021)<!--ref:agarwal2021precipice-->.
On continuous-control benchmarks, linear and RBF policies were competitive with neural
networks (Rajeswaran et al., 2017)<!--ref:rajeswaran2017simplicity-->. Pre-registration has
been piloted in machine learning (Albanie et al., 2022)<!--ref:albanie2022prereg-->, and
negative results have been argued for as contributions (Karl et al.,
2024)<!--ref:karl2024negative-->. Based on searches of Crossref, the arXiv API and the web
up to 2026-12-05, we know of no autoscaling study that fixed its training fixes and a
stopping rule before screening them.

## 3 The simulated mesh

**Topology.** The mesh has five services (Figure 1). A Gateway calls Auth 1.0 times,
Catalog 0.8 times and Order 0.2 times per request. Auth, Catalog and Order call a
Database 0.3, 0.5 and 1.0 times per call. The four upstream services scale between 1 and
10 pods. The Database is fixed at one pod serving 300 calls/s. One external request
implies 0.9 database calls, so the Database alone caps fully served traffic at about 333
requests/s, however many upstream pods run.

> **Figure 1** (`paper/figures/fig1_system`). The five-service mesh with its call
> multiplicities, and one control step: observation, policy, shield, approved-action
> token, environment step.

**Dynamics.** Time advances in 1 s substeps, and a controller acts every 5 s, for 360
control steps (30 simulated minutes) per episode. Each service keeps a FIFO queue in
age buckets. Work that has waited 5 s times out, and half of it is retried. When the
Database's queue passes half its capacity, contention lowers the throughput of the
services that call it. Latency is a modelled proxy, not a measured percentile. Each
service's latency combines its base latency with its queueing delay, and the end-to-end
proxy follows the call graph. A new pod takes 20 s to boot and 5 s to terminate. A
service cannot scale down for 30 s after it scales up. The cluster quota is 28 pods,
counting ready, pending and terminating pods.

**Actions and the shield.** At each control step a controller proposes a change of −1,
0, +1 or +2 pods for each scalable service. A shield converts the proposal into an
approved action. It applies replica bounds and cooldowns, and arbitrates the quota:
scale-downs first, then scale-ups one pod per service in a fixed round-robin order. The
result is issued as a single-use token bound to that step, in the spirit of shielded RL
(Alshiekh et al., 2018)<!--ref:alshiekh2018shielding-->. The environment refuses anything
but a fresh token, so no controller can bypass the shield. The environment follows the
Gymnasium interface (Towers et al., 2024)<!--ref:towers2024gymnasium-->. Each observation
has nine features per service: arrival rate, retry rate, queue pressure, utilization,
ready and pending replicas, latency proxy, failure ratio and cooldown.

**Cost.** The cost of a control step is

J = 2.0 · V + 5.0 · E + 0.5 · R + 0.2 · A,

where:
- V is the excess of the latency proxy over a 250 ms SLO, relative to 250 ms and capped
  at 5;
- E is an end-to-end failure proxy in [0, 1];
- R is the pods in use divided by the quota;
- A is the number of approved replica changes divided by 8.

The reward is −J. Episode cost C is the sum of J over the 360 steps.

**Workloads.** Traces come from seven generator families: constant, step jump, gradual
ramp, flash crowd, burst and drop, database bottleneck, and bursty Poisson. Each draws its
rates, times and durations at random. Three more families appear only in the
generalization test suite (Section 4).

**Score.** A controller's score on a set of traces is the mean log cost ratio to
`static` on each trace:

S = mean over traces of ln(C / C_static).

Lower is better, and `static` scores 0. The score weights every trace equally, so
expensive traces do not dominate. It also means a cheap trace on which a controller
doubles its cost weighs as much as an expensive one.

**Baselines.**
- `static` holds the initial two pods per scalable service.
- `sim_hpa` is a proportional utilization rule after the HPA formula, with a 0.70
  utilization target, a 0.10 tolerance and steps clipped to [−1, +2]. It imitates the HPA
  and is not the real controller (Kubernetes Authors,
  2026)<!--ref:kubernetes2026hpa-->.
- The threshold rule (`tuned_reactive_threshold` in the code) adds one or two pods when
  utilization or queue pressure crosses fixed thresholds. It removes one when utilization
  is low and the service's queue is empty.

All three were specified with the simulator, before any RL work. None was tuned on the RL
training distribution, whatever the threshold rule's name in the code suggests.

## 4 Learning and evaluation protocol

**PPO with the shield in the loop.** We train with PPO (Schulman et al.,
2017)<!--ref:schulman2017ppo-->, using generalized advantage estimation with γ = 0.99 and
λ = 0.95 (Schulman et al., 2016)<!--ref:schulman2016gae-->. The optimizer is Adam (Kingma
& Ba, 2015)<!--ref:kingma2015adam-->. Each iteration collects eight whole episodes (2,880
steps) and runs 5 epochs × 4 minibatches. Every proposal goes through the shield exactly
once. The loss scores the sampled action, never the approved one, so the shield acts as
part of the environment. Actor and critic are separate networks with no shared
parameters. Step 0 always holds.

**Models.** Six architectures have about 53,000 parameters each (52,933–54,197):
- **M1:** an MLP on the current observation.
- **M2:** an MLP on an 8-step window.
- **M3:** a two-layer GATv2 (Brody et al., 2022)<!--ref:brody2022gatv2--> over the call
  graph, with forward and reverse edges and an 8-step window per node.
- **M3-self-loop:** M3 with only self-loops, so no message crosses an edge.
- **M4:** GATv2 over the call graph followed by a per-node GRU (Cho et al.,
  2014)<!--ref:cho2014gru-->.
- **M3-complete** (secondary): M3 on a complete graph.

**Tuning, training and selection.**
- **Tuning.** Each primary model was tuned over the same eight configurations:
  learning rate {1e-4, 3e-4} × entropy coefficient {0.001, 0.01} × clip {0.1, 0.2}. Each
  configuration ran on two seeds for 345,600 steps and was scored on validation traces
  only. M3-complete inherited M3's configuration.
- **Final runs.** Each model then trained on 10 seeds for 360 iterations: 1,036,800 steps
  and 7,200 updates.
- **Selection.** A checkpoint was evaluated at iteration 0 and every 20 iterations, and
  the run kept the one with the lowest score on 21 fixed validation traces (S_val).
- **Leakage guard.** Training traces are drawn per episode from the seven families. A
  draw is rejected if it duplicates or nearly duplicates a validation or test trace.

**Held-out test and statistics.** The test suite has 25 traces:
- 7 canonical traces from fixed generator parameters;
- 18 generalization traces, with unseen seeds, shifted timings, higher amplitudes and
  three unseen families.

We write S for the score on the canonical traces, S_gen on the generalization traces and
S_val on the validation traces. Where the suite does not matter, as in Sections 3 and 7 to 9,
S means the score in general. No policy saw a test trace before a commit that pinned
every checkpoint's hash and the analysis code. The suite then ran once: 5,350 episodes
with no invalid episode and no rerun.

The primary family has two paired contrasts over seeds (n = 10):
- D_msg = S(M3) − S(M3-self-loop), for message passing;
- D_rec = S(M4) − S(M3), for recurrence.

Each is tested with a paired t-test, and Holm's procedure controls the family-wise error
at α = 0.05 (Holm, 1979)<!--ref:holm1979-->. Sign-flip tests and percentile bootstrap
intervals (Efron & Tibshirani, 1993)<!--ref:efron1993bootstrap--> are secondary checks.
The comparison with baselines is descriptive: a 95% t-interval of the per-seed
differences (Agarwal et al., 2021)<!--ref:agarwal2021precipice-->. Every interval is over
training seeds on a fixed set of traces, so it reflects seed variance, not variation
across workloads.

**What was fixed in advance.** Each stage's protocol was a specification, signed off by
the author and committed before the runs it governs. It fixed:
- the tuning grid and budgets;
- the selection rules;
- the statistical family;
- for Stage 3, an exit rule with its threshold.

Commit times are set by the committer. The hosting service's record of pushes is
independent of the author. The Stage 2 specification was signed off and pushed on
2026-11-27, a day after a draft of it. It fixed the tuning grid, the selection rule and
the statistical family before any tuning run. Its
later amendments (the tuning selections and the final-run scope) and the commit that
pinned the held-out evaluation were first pushed on 2026-12-03, about nine minutes after
that evaluation finished. The Stage 3 specification was first pushed on 2026-12-07, with
the Stage 3 results, so only its commit times date it before those runs. Nothing was
deposited with an external registry or reviewed in advance, as in the pre-registration
track piloted by Albanie et al. (2022)<!--ref:albanie2022prereg-->. Stage 3 also set
aside a sealed test suite, to be run only if the exit rule passed (Section 6).

## 5 Results: PPO against simple rules

**Every learned model scored worse than every baseline.** Table 1 gives the held-out
results. For each model and baseline we took the 10 per-seed differences in canonical
score and formed a 95% t-interval. All 18 intervals lie above zero (Figure 2). They
describe seed variance on these seven traces. M4 has the smallest gaps: +0.1626
[+0.1229, +0.2023] against `sim_hpa`, and +0.0883 [+0.0486, +0.1279] against `static`.

The learned models also score above `static`, which looks odd at first. Their total cost
(1,729–1,763) is below `static`'s (1,885), but S weights every trace equally, and one
trace, at constant load, dominates the gap. On that trace `static` costs 57.9 and the
scaling rules 52.5, while the learned models cost 129–180. About 75% of
S(M4) − S(`sim_hpa`) comes from that trace and 14% from the flash crowd. The learned
models over-provision most at low load. On the generalization suite the learned models'
mean scores (−0.0208 to +0.0046) lie above both rules' (−0.0450 and −0.0493). We report
those as endpoints only, without intervals.

> **Table 1.** Held-out results, canonical suite (7 traces). Learned rows: means over 10
> seeds, selected checkpoints. S_gen is the score on the 18 generalization traces. Costs
> are weighted episode sums. Pod-s: pod-seconds per episode. Overrides: shield overrides
> per episode. The canonical traces were unseen by the policies but known to the
> designers (Section 9).
>
> | Controller | S | S_gen | Total cost | SLO + failure | Resource | Pod-s | Overrides |
> |---|---|---|---|---|---|---|---|
> | `static` | 0.0000 | 0.0000 | 1,885.1 | 1,827.3 | 57.9 | 16,200 | 0.0 |
> | `sim_hpa` | −0.0744 | −0.0450 | 1,684.8 | 1,580.6 | 101.0 | 28,278 | 107.4 |
> | threshold rule | −0.0766 | −0.0493 | 1,679.1 | 1,573.0 | 103.5 | 28,970 | 119.3 |
> | M1 | +0.1529 | +0.0007 | 1,740.3 | 1,560.5 | 177.8 | 49,788 | 353.3 |
> | M2 | +0.1641 | +0.0046 | 1,763.1 | 1,583.3 | 179.2 | 50,164 | 355.9 |
> | M3 | +0.1372 | −0.0060 | 1,730.0 | 1,553.9 | 174.8 | 48,942 | 238.8 |
> | M3-self-loop | +0.0898 | −0.0026 | 1,730.3 | 1,580.8 | 146.7 | 41,078 | 163.0 |
> | M4 | +0.0883 | −0.0208 | 1,728.9 | 1,572.0 | 155.6 | 43,573 | 232.9 |
> | M3-complete | +0.1074 | −0.0029 | 1,733.6 | 1,567.6 | 164.2 | 45,971 | 205.4 |
> | CONST-QUOTA (reference) | +0.1542 | −0.0030 | 1,746.4 | 1,566.9 | 179.0 | 50,125 | 355.0 |

> **Figure 2** (`results/gate2c/gate2c_results_claim4.svg`). The 18 intervals
> S(model) − S(baseline) on the canonical suite, all above zero.

**The extra cost is pods.** Figure 3 plots pod-seconds against SLO + failure cost. The
two scaling rules sit at about 28,000–29,000 pod-seconds. The learned models sit at
41,078–50,164, which is 42% to 77% more. Their SLO + failure cost (1,554–1,583) brackets
the rules' (1,573–1,581). No model is more than 2% below either rule, and we did not test
these differences. Resource cost rises in step with pods, to 146.7–179.2 against
101.0–103.5, and accounts for most or all of the gap in total cost. The extra pods bought
little service quality. This agrees with G. Zhang et al.
(2026)<!--ref:zhang2026rlscale-->, whose RL agents also held more replicas than their
rule, on a single service.

> **Figure 3** (`paper/figures/fig3_pods_vs_quality`). Pod-seconds against SLO + failure
> cost on the canonical suite. Each point is a mean over the seven episodes. (a) Every
> seed and each model's mean, the three baselines and the CONST-QUOTA reference. (b) A
> zoom on the model means, the two scaling rules and CONST-QUOTA.

**Many policies are close to filling the quota.** CONST-QUOTA is a reference trajectory,
not a baseline. It holds at step 0 and then proposes +1 for every service, so it reaches
the 28-pod quota and stays there. It uses 50,125 pod-seconds, 77% more than `sim_hpa`,
and its SLO + failure cost of 1,566.9 is only 0.4% and 0.9% below the rules'. At the
tuning budget, 33
checkpoints reproduced this trajectory exactly on the validation suite, and 9 of them
were selected. No final checkpoint matches it on every held-out episode. The final
models still use between 82% and 100% of its pod-seconds. 14 of the 60 selected
canonical scores are worse than its +0.1542.

**Inside the learned family, graph messages hurt and recurrence helped.** Both primary
contrasts reject a zero mean under Holm:
- D_msg = S(M3) − S(M3-self-loop) is +0.0474 [+0.0084, +0.0864], Holm-adjusted
  p = 0.023. Message passing over the call graph *raised* cost, on 9 of 10 seeds.
- D_rec = S(M4) − S(M3) is −0.0489 [−0.0827, −0.0152], Holm-adjusted p = 0.019.
  Adding the GRU lowered cost, also on 9 of 10 seeds.

Two limits apply to D_rec. M4 also differs from M3 in fusion order and hidden width (48
against 64). And under a pre-specified variant that bootstraps the value at the episode
boundary (TRUNC-BOOT), D_rec is −0.0005 [−0.0493, +0.0484]. For D_msg the two models
differ only in their edge mask, but that has two consequences. M3-self-loop's actor heads
see no information from other services, so D_msg measures message passing together with
the information it carries. And 17,664 of M3-self-loop's 52,933 parameters never receive
a gradient, so only 35,269 learn. The model with less information and fewer learning
parameters cost less, and it used fewer pods (41,078 against 48,942). Neither effect
brought a learned model near the rules.

## 6 Results: three targeted fixes

**Diagnoses.** Before Stage 3 we measured two properties of the training problem, using
traces outside every evaluation suite.

The first is drift. A uniform random policy over {−1, 0, +1, +2} reached the quota in all
105 diagnostic episodes, at a median of step 7. Without +2 it still reached the quota in
every episode, at a median of step 16. Two asymmetries push such a walk upward: a replica
count cannot fall below its floor, and a scale-down is blocked for six control steps
after every approved scale-up. The diagnostic did not separate the two. A freshly
initialized policy is close to uniform, so exploration starts PPO near the quota. There,
a blocked scale-up costs nothing, because scaling cost counts approved changes only.

The second is a mismatch of scale. Across 21 such traces, three per family, `static`'s
episode cost ranges from 57.9 to 4,527.6, a 78-fold spread. The raw return is dominated by
expensive traces. The score weights every trace equally, and Section 5 showed that cheap
traces are where the learned models lose.

**Fixes and design.** Each fix targets one diagnosis:
- **F1, symmetric actions.** A fixed logit mask removes +2, leaving {−1, 0, +1} (Huang &
  Ontañón, 2022)<!--ref:huang2022masking-->. It removes the +2 bias, not the floor or the
  cooldown.
- **F2, endpoint-aligned reward.** During training only, each step's reward is divided by
  `static`'s mean cost per step on the same trace. The episode return becomes
  −360 · C / C_static, the first-order form of the score. We fixed this scaling in
  advance instead of tuning it by trial and error, which risks overfitting the reward
  (Booth et al., 2023)<!--ref:booth2023perils-->.
- **F3, a hold-biased start.** The actor's output bias for "hold" is set to ln(14/3), so
  the initial policy holds with probability about 0.7. F3 occurs only with F1, and the
  F123 arm's first checkpoint behaves like `static`.

The arms were F0 (no fix), F1, F2, F12 and F123. They were run on the two best Stage 2
models, M4 and M3-self-loop, with three seeds each: 30 runs at the Stage 2 budget. For a
given seed, every run saw the same traces.
- **Checkpoint selection.** Each run kept its best validation checkpoint.
- **Arm selection.** Each model kept the arm with the lowest mean over its three seeds.
- **Lead arm.** The better of the two models' chosen arms became the lead arm.
- **Exit rule.** The study would continue to a confirmatory run on a sealed suite only if
  the lead arm's mean S_val were below the better rule's S_val plus 0.05. That
  threshold is −0.4275 + 0.05 = −0.3775.

**No fix met the exit rule.** Figure 4 and Table 2 show the screening results.
- The lead arm was M3-self-loop with all three fixes, F123, at a mean of −0.3253. Its
  seeds scored −0.317, −0.342 and −0.317. It missed the threshold by 0.052.
- M4's best arm was F0, with no fix, at −0.2998.
- Every arm's mean lies above both rules' scores, −0.4275 and −0.3980.
- One run of 30 beat the threshold rule: M4 F12, seed 13001, at −0.4029. No run beat
  `sim_hpa`.
- F0 reproduces Stage 2's level: −0.2998 against Stage 2's −0.2935 for M4, and −0.2974
  against −0.3038 for M3-self-loop.

Stage 3 therefore stopped after screening, as the protocol required. The sealed suite
is unspent, and every Stage 3 result is exploratory.

> **Figure 4** (`paper/figures/fig4_stage3_screening`). Validation scores per arm and
> seed for both models, against `static`, the two rules and the exit threshold.

> **Table 2.** Stage 3 screening on the 21 validation traces. Arm rows: means over 21
> traces, then over 3 seeds, at each run's selected checkpoint.
>
> | Controller | S_val | Pod-s | SLO + failure | Scaling events |
> |---|---|---|---|---|
> | `static` | 0.0000 | 16,200 | 2,039.2 | 0.0 |
> | `sim_hpa` | −0.4275 | 27,102 | 1,314.9 | 119.5 |
> | threshold rule | −0.3980 | 30,793 | 1,318.8 | 100.8 |
> | CONST-QUOTA (reference) | −0.2631 | 50,125 | 1,297.9 | 19.0 |
> | M3-self-loop F0 | −0.2974 | 44,381 | 1,298.2 | 154.9 |
> | M3-self-loop F1 | −0.3155 | 42,859 | 1,296.1 | 21.9 |
> | M3-self-loop F2 | −0.2985 | 45,817 | 1,297.4 | 77.7 |
> | M3-self-loop F12 | −0.3072 | 37,697 | 1,364.7 | 21.8 |
> | M3-self-loop F123 | −0.3253 | 42,791 | 1,302.4 | 18.5 |
> | M4 F0 | −0.2998 | 41,656 | 1,330.6 | 70.0 |
> | M4 F1 | −0.2886 | 45,589 | 1,304.6 | 48.5 |
> | M4 F2 | −0.2787 | 48,571 | 1,297.2 | 19.1 |
> | M4 F12 | −0.2666 | 39,568 | 1,415.7 | 25.4 |
> | M4 F123 | −0.2095 | 33,002 | 1,554.2 | 10.9 |

**The fixed policies still over-provision.** The screening recorded only validation
scores, so we replayed the 30 selected checkpoints on the validation traces. The replay first
reproduced every recorded score and per-trace cost exactly. The results:
- 28 of the 30 runs used more pod-seconds than the threshold rule (30,793), and 29 more
  than `sim_hpa` (27,102).
- Arm means range from 33,002 to 48,571 pod-seconds. The mean run used 42,193, about
  two-thirds of the way from `sim_hpa` to the quota-filling reference.
- The median run's SLO + failure cost (1,300.9) is about 1% below `sim_hpa`'s.

F1 changed how often the policies scaled but not how many pods they ran. M3-self-loop's
scaling events fell from 154.9 to 21.9 per episode, while its pod-seconds barely moved,
from 44,381 to 42,859. The one run below both rules in pods, M4 F123 seed 13002,
collapsed towards holding: 15,019 pod-seconds and an S_val of −0.0101. Selection used
these same traces, so these numbers favour PPO.

**Two training signals.** These are descriptive, with three seeds per arm.
- **Critic fit.** F2 lowered the critic's explained variance over the last 20 iterations.
  The drop from F0 was 0.18–0.20 for M4 and 0.28–0.30 for M3-self-loop. F1 alone left it
  unchanged. There are two caveats. The F2 critics fit differently scaled targets. And
  M3-self-loop F123 had one of the lowest fits (0.445) and the best mean score. Adaptive
  value normalization (van Hasselt et al., 2016)<!--ref:vanhasselt2016popart--> was not
  tried.
- **Late degradation.** 26 of the 30 runs ended worse than their selected checkpoint.
  Four ended worse than `static`, at +0.018 to +0.131, and two M4 runs ended at exactly
  `static`'s score. Checkpoint selection shields the reported scores from this, so it
  does not explain the gap to the rules. Loss of plasticity (Dohare et al.,
  2024)<!--ref:dohare2024plasticity--> or a primacy bias (Nikishin et al.,
  2022)<!--ref:nikishin2022primacy--> may explain it. We did not test either.

## 7 Follow-up: the same network, taught by a planner

After Stage 3 stopped, we asked how much better than the rules any controller could be, and
whether the network or its training was at fault. This study is exploratory and has no
specification. We wrote its judging rules down before scoring the traces they govern, but
they reached the repository only with the results, so nothing independent dates them. It
did not touch the sealed suite.

**How much room is there?** We built a planner that cannot see the future. At each step it
assumes that traffic stays at the last step's mean. It tries all 256 joint actions in an
exact copy of the simulator, and the HPA rule completes each 24-step lookahead. On the 21
validation traces it scores −0.4870, against −0.4275 for `sim_hpa` and −0.4494 for the same
rule with the best single target, 0.75. Both settings were tuned on these traces, which
favours them. Tuned on the other 20 traces each time, the planner scores −0.4629. A search that knew all future traffic found schedules scoring
−0.5734. They use 18,168 pod-seconds, against 27,102 for `sim_hpa`. So the rules leave room,
and it lies at lower pod counts.

**Copying the planner.** We trained M4 to imitate this planner with DAgger (Ross et al.,
2011)<!--ref:ross2011dagger-->, keeping Stage 2's architecture and observation. The network
drives the simulator on training traces. In every state it reaches, the planner prices each
change to one service's action, and the network learns to pick the cheap ones. This repeats
for 12 rounds. Each trace's costs are divided by an HPA rule's cost on that trace, much as
in F2. At run time the network sees only its normal observation. We kept each run's last network and
picked no checkpoint. There were three steps:
- **First round.** Three networks, 672 episodes each, scored −0.4595 on the validation
  traces. That is below the 0.75-target rule, but only by half a standard error over traces.
- **PPO fine-tuning.** Training those networks further with Stage 2's PPO code changed the
  score by −0.0004, with a standard error of 0.0009.
- **Second round.** On development traces the networks did worst when traffic settled just
  below the Database's limit. Three new networks trained on 1,008 episodes each, half of
  them of that kind.

**Judged on new traces.** We then drew 420 new traces, 60 per family, from the training
generator and scored each controller on them once. The main opponent was an HPA rule tuned
on 210 other traces, the best of 1,388 settings. Our rule for a win was a mean gap of at
least two standard errors over traces. Table 3 shows the result.
- The second-round networks beat the tuned rule by 0.0167, with a 95% t-interval over
  traces of [−0.0223, −0.0112]. That is about 1.7% lower cost on average, and the median gain is
  0.6%. They cost less on 277 of the 420 traces and the same on 10, and each of the six
  imitation networks beats the rule on average.
- Their SLO + failure cost equals the rule's, with 4.8% fewer pod-seconds.
- Afterwards we scored the ten Stage 2 M4 networks on the same traces. Every one is worse
  than every rule. On average they use 72% more pod-seconds than the tuned rule, for the
  same SLO + failure cost.

> **Table 3.** The follow-up's 420 new traces. Network rows: means over traces, then over
> runs. The PPO row is the ten selected M4 checkpoints of Section 5, scored after the
> others. Gap: S minus the tuned rule's S, with its standard error over traces.
>
> | Controller | S | Gap | Total cost | SLO + failure | Resource | Pod-s |
> |---|---|---|---|---|---|---|
> | `sim_hpa` | −0.5014 | +0.0021 (0.0036) | 1,458.7 | 1,356.2 | 99.6 | 27,877 |
> | threshold rule | −0.4661 | +0.0374 (0.0063) | 1,471.4 | 1,354.7 | 114.4 | 32,039 |
> | tuned HPA rule | −0.5035 | reference | 1,455.2 | 1,360.3 | 92.1 | 25,778 |
> | planner (teacher) | −0.5378 | −0.0343 (0.0045) | 1,437.0 | 1,348.4 | 85.9 | 24,052 |
> | M4, PPO (10 runs) | −0.3694 | +0.1341 (0.0119) | 1,520.3 | 1,360.5 | 158.6 | 44,403 |
> | M4, imitation, first round (3) | −0.5179 | −0.0144 (0.0029) | 1,454.0 | 1,362.1 | 89.2 | 24,985 |
> | M4, imitation, second round (3) | −0.5202 | −0.0167 (0.0028) | 1,450.7 | 1,360.3 | 87.7 | 24,542 |

**What limits this result.**
- **It is small.** Summed over traces, raw cost falls by only 0.3%, because overloaded
  traces dominate the sum.
- **It is uneven.** The gap is −0.0919 at constant load, −0.0283 on step jumps and −0.0115 on
  flash crowds. On bursty Poisson traffic the networks lose, by 0.0132. Without the constant
  traces the gap shrinks to −0.0042, with a standard error of 0.0020.
- **The new traffic mix helped only where it was aimed.** The second round beats the first by
  0.0445 on the 29 traces near the Database's limit, and not at all on the other 391.
- **The teacher is privileged.** In training, the planner uses the simulator's exact dynamics
  and full state. A real cluster offers neither.
- **The traces are in distribution.** They come from the training generator. The interval is
  over traces, and there are only three networks per round. Section 8 tests both points.

## 8 Test on real traffic

Section 7 leaves two doubts. Its traces come from the training generator, and nothing
independent dates its judging rules. We therefore tested the same kind of network once more, on
recorded traffic and in a changed simulator. The plan fixed the opponent, the traffic, the score,
the pass rule and our expectations. It was pushed and merged on 2026-12-17, before any training
or download for this test. It changed once after that, still before any training: one run was
replaced, because an earlier trial had used half of its training traces. A lock with the hashes of
the code, networks and windows followed the same day, before the only scoring run.

**Networks and opponent.** We used ten networks: the three of the second round, and seven more
trained in the same way from other seeds. The opponent is the tuned HPA rule of Section 7,
unchanged.

**Traffic.** The test has 255 windows of 30 minutes, from two public recordings:
- 90 windows from 33 tournament days of the 1998 World Cup web site's request logs (Arlitt &
  Jin, 1998)<!--ref:arlitt1998worldcup-->.
- 165 windows of calls to HTTP functions on Azure Functions in 2019, one per owner (Shahrad et
  al., 2020)<!--ref:shahrad2020serverless-->.

Each window keeps its recorded shape. We scaled it so that its highest one-minute mean lies between
100 and 800 requests/s, as in the training traces, and drew each second's arrivals from a Poisson
distribution.

**Score and pass rule.** D is the networks' mean S minus the rule's, averaged within each day or
owner, then within each recording, then over the two recordings. Its standard error covers days or
owners, and networks. The win holds if the 95% interval lies entirely below zero, and does not
hold if it lies entirely above zero. An interval that includes zero shows neither.

**Result.** The win does not hold. D is +0.0370, with a 95% interval of [+0.0148, +0.0591], so the
networks cost about 3.8% more than the tuned rule on average (Table 4).
- All ten networks lose, by 0.0287 to 0.0439. D is +0.0382 on Azure and +0.0357 on the World Cup
  logs. The second interval, taken alone, just includes zero: [−0.0008, +0.0721].
- The networks also score worse than `sim_hpa` and the threshold rule. They still beat the PPO
  networks and the planner that taught them.
- Tuning on generated traffic did not pay off for the rule either: `sim_hpa`, with its default
  target, scores better. A rule retuned on half of the windows and scored on the other half beats
  the networks by 0.0647, with an interval of [+0.0341, +0.0954].
- Summed over windows, cost is nearly equal: the networks cost 0.1% more and use 3.5% fewer
  pod-seconds.

> **Table 4.** Real traffic, 255 windows. S is averaged as D is, for both recordings together and
> for each alone. Gap: S minus the tuned rule's S. The other columns are means per window.
>
> | Controller | S | Azure | World Cup | Gap | SLO + failure | Pod-s |
> |---|---|---|---|---|---|---|
> | `sim_hpa` | −0.6043 | −0.6539 | −0.5548 | −0.0254 | 2,213.9 | 32,998 |
> | threshold rule | −0.5776 | −0.6484 | −0.5067 | +0.0013 | 2,226.5 | 36,016 |
> | tuned HPA rule | −0.5789 | −0.5827 | −0.5751 | reference | 2,219.5 | 31,121 |
> | planner (teacher) | −0.4212 | −0.4442 | −0.3982 | +0.1577 | 2,245.6 | 30,393 |
> | M4, PPO (10 runs) | −0.4098 | −0.4278 | −0.3918 | +0.1691 | 2,221.0 | 44,173 |
> | M4, imitation (10 runs) | −0.5419 | −0.5444 | −0.5394 | +0.0370 | 2,226.5 | 30,037 |

**Where the loss comes from.** We looked at this after scoring, so it describes the result and
tests nothing. Most windows are close. The networks cost less on 164 of the 255, and the median gap
is −0.0038. But on 36 windows the gap is above 0.1, and on only 16 is it below −0.1. On those 36
the networks run 14% fewer pod-seconds than the rule and pay 52% more SLO + failure cost. The
teacher has the same weakness: its gap is above 0.1 on 70 windows, among them 35 of those 36.

**A changed simulator.** We also ran the networks and the rule on 140 new traces from the training
generator, under five settings (Table 5). On the unchanged simulator the win of Section 7 repeats.
The networks stay ahead when every service works at 80% speed. With slower pod starts, or with more
or fewer Database calls, the test shows no clear difference.

> **Table 5.** D for real traffic and for the changed simulator. Below zero the networks win. The
> four changed settings have 98.75% intervals, which allow for testing four at once. The others
> have 95% intervals.
>
> | Condition | D (standard error) | Interval | Reading |
> |---|---|---|---|
> | Real traffic | +0.0370 (0.0113) | [+0.0148, +0.0591] | behind |
> | Generated traffic, simulator unchanged | −0.0124 (0.0061) | [−0.0242, −0.0005] | ahead |
> | Pods boot in 40 s instead of 20 s | +0.0093 (0.0084) | [−0.0117, +0.0304] | unclear |
> | All services at 80% speed | −0.0168 (0.0030) | [−0.0244, −0.0093] | ahead |
> | 25% more Database calls | +0.0025 (0.0079) | [−0.0171, +0.0222] | unclear |
> | 20% fewer Database calls | −0.0164 (0.0100) | [−0.0414, +0.0086] | unclear |

**Our expectations were partly wrong.** The plan expected an unclear result on real traffic, and
the networks to fall behind with slower pods. The first was too optimistic, and the second did not
happen.

**What limits this test.**
- **Two recordings.** One web site from 1998 and one serverless platform from 2019. Neither records
  a microservice mesh, and other traffic may behave differently.
- **The shape is real, the level is ours.** The scaling and the Poisson arrivals are our choices.
  Azure counts calls per minute, so any burst within a minute is lost.
- **The same simulator.** The traffic is recorded, but every controller still runs in our model of
  a mesh.

**A first attempt at a repair, stopped early.** The planner assumes that traffic stays steady, and
recorded traffic does not. So we built a second planner that prices each action as its mean cost over
eight futures. Each future is a two-minute stretch from another moment of the same window, scaled to
the current level. Its plan was merged on 2026-12-18, before any of it ran. Training could start only
if the planner itself, run as a controller, led the best simple rule by at least 0.03, because the
networks of Section 7 kept only about half of their teacher's lead.

We compared them on 400 development windows: 300 from 100 Azure owners that the test above did not
use, and 100 from 10 of its World Cup days. The rule was an HPA rule, the best of 2,979 settings of
two rules on 974 windows from other owners and days.
- **The planner did not pass.** It scored −0.6557 against −0.6428 for the rule. The lead is 0.0129,
  and the 95% interval of the difference, [−0.0339, +0.0080], includes zero. It led on the World Cup
  (−0.0480) and not on Azure (+0.0221). We trained no network on it.
- **The comparison favours the planner.** The rule that completes its lookahead was the best of five
  on these same windows. Almost half of its stretches come from later in the window, which no
  controller in use could see.
- **The steady-traffic assumption did cost the first planner.** That planner trailed the same rule by
  0.2157. With its finishing rule unchanged, the new futures alone recover 0.1663 of this.
- **There is room, but it needs foresight.** A planner that knows the next two minutes of traffic led
  the rule by 0.1142.

**A second attempt, stopped after trial networks.** No controller in use can see two minutes ahead.
But a network can learn from a planner that does, and then act on its normal observation alone. The
first plan had ruled out any training after its stop. A second plan set this aside for networks with
other teachers. It was merged on 2026-12-19, before any of it ran.

We trained nine M4 networks, three in each of three settings, on 1,008 episodes each. Half of the
episodes used recorded traffic, from 248 Azure owners and 23 World Cup days outside the development
windows. Starting from the second round of Section 7, each setting adds one change (Table 6):
1. **Recorded traffic.** The teacher is still the planner of Section 7, which assumes steady traffic.
2. **A teacher with foresight.** The planner knows the next two minutes.
3. **A new training goal.** The old goal also rewards copying the teacher's best action. The new one
   keeps only the expected extra cost, and a small term against overconfidence.

Final networks would be trained, and tested on new recordings, only if the best setting passed two
conditions on the same 400 development windows. It had to lead the same rule by at least 0.02, and
also lead it on Azure alone.

> **Table 6.** The second attempt, on the 400 development windows. Network rows are means over three
> networks, and each row with a plus adds one change to the row above it. Columns as in Table 4. The
> rule is the one that the second planner was compared with.
>
> | Controller | S | Azure | World Cup | Gap | SLO + failure | Pod-s |
> |---|---|---|---|---|---|---|
> | best simple rule | −0.6428 | −0.6346 | −0.6510 | reference | 1,874.0 | 31,868 |
> | M4, second round of Section 7 | −0.5606 | −0.4973 | −0.6239 | +0.0822 | 1,918.6 | 27,568 |
> | + recorded traffic | −0.4946 | −0.4672 | −0.5219 | +0.1482 | 1,930.9 | 27,543 |
> | + teacher with foresight | −0.5656 | −0.5652 | −0.5660 | +0.0772 | 1,828.9 | 35,505 |
> | + new training goal | −0.5014 | −0.4868 | −0.5159 | +0.1414 | 1,826.5 | 42,542 |

- **No setting passed.** The best one trails the rule by 0.0772, with a 95% interval of [+0.0329,
  +0.1214]. That is about 8% more cost. On Azure alone it trails by 0.0694. The same windows picked
  it as the best of three, which favours it.
- **Foresight in the teacher helped. The other two changes hurt.** It improved S by 0.0710. Recorded
  traffic with the old teacher made S worse by 0.0660, and so the two nearly cancel. The new goal made S
  worse by 0.0642, although the plan expected it to do best. All three 95% intervals exclude zero, but
  they are rough with three networks per setting.
- **The loss comes from quiet traffic.** We looked at this afterwards. The best setting costs less than
  the rule on 270 of the 400 windows. But on the quarter of the windows with the least traffic it uses
  2.1 times the rule's pod-seconds, and its mean gap is +0.326. On the other quarters the mean gap lies
  between −0.021 and +0.002. The networks with the old teacher err the other way on quiet traffic. They
  use 17% to 18% fewer pod-seconds than the rule and pay 25% to 28% more SLO + failure cost.

So we trained no final networks, and did not download the recordings that were set aside for the final
test. The development windows have now been used for both attempts, and they are spent too.

## 9 Discussion and threats to validity

**Why might the rules beat PPO here?** Section 7 removes two explanations. On the generator's
traffic, the M4 architecture can express a controller that beats a tuned rule, and its
observation carries enough information for one. What fails is learning such a controller with
our PPO setup. The
imitation networks differ from it in three ways at once: the teacher, its access to the
simulator's dynamics, and a loss aligned with the score. So the follow-up does not say which
of them matters most. Three hypotheses about PPO fit the results, and none was tested
directly.

1. **The target is narrow and lies at low pod counts.** The fixed Database caps fully
   served traffic at about 333 requests/s. Beyond the rules' roughly 28,000
   pod-seconds, extra upstream pods bought little: CONST-QUOTA, at 50,125, is within 1%
   of the rules' SLO + failure cost. So the cost-optimal policy holds few pods and scales
   down when load is low, which is the behaviour the learned models got most wrong
   (Section 5). Section 7 supports this reading: the planner and the schedules found with
   known traffic both use fewer pods than the rules.
2. **The reward makes over-provisioning a safe local optimum.** The resource term adds
   at most 0.5 per step, small and steady. The SLO and failure terms can add up to 10
   and 5 per step, large and bursty. A policy that holds extra pods pays a little every
   step, while one that removes them risks a large, delayed penalty. Exploration
   already drifts to the quota (Section 6). F1 removed the +2 bias but left both
   asymmetries, the floor and the cooldown. Even F123 drifted up,
   although its first checkpoint behaves like `static`. Its selected checkpoints
   averaged 33,002 pod-seconds for M4 and 42,791 for M3-self-loop.
3. **Delays stretch credit assignment.** A pod is ready 20 s, or four control steps,
   after it is requested. A service cannot scale down for 30 s after it scales up. So a
   scale-up is paid for at once, while its effect on latency and failures arrives four
   or more steps later. Katsikopoulos and Engelbrecht
   (2003)<!--ref:katsikopoulos2003delays--> treat Markov decision processes with delays
   formally. Dulac-Arnold et al. (2021)<!--ref:dulacarnold2021challenges--> formalize
   challenges that real-world systems pose for RL.

**Why might the win not carry over?** The results of Section 8 fit one explanation, but do not prove
it. The planner assumes that traffic stays at the last step's mean. Six of the seven
training families have no random noise, so the assumption costs little there. Recorded traffic
moves all the time, and there the planner itself loses to the tuned rule, by 0.1577. A network that
copies it learns to keep little spare capacity. A utilization target keeps some spare capacity
whatever the traffic does. Dropping the assumption and retuning the planner brought it about level
with the best rule, but not clearly past it. Networks with the same training traffic did better when
their teacher knew the next two minutes, which also fits. Even so they lost to the rule, now by
keeping too many pods on quiet traffic. We did not test why.

**Three objections.**
- **Scope.** The claim covers PPO in this simulator against these baselines. It is not a
  claim about RL autoscaling in general, about other algorithms, or about real clusters.
- **"RL did not train."** The objection does not fit what was run:
  - The configurations were tuned on a fixed grid.
  - Each run ran about 20 times the budget of G. Zhang et al.
    (2026)<!--ref:zhang2026rlscale-->.
  - Scores use each run's best of 19 checkpoints, so late degradation cannot explain the
    gap.
  - Stage 3 reproduced Stage 2's level with no fix.
  - Three fixes aimed at measured failure modes did not close the gap.
  - PPO fine-tuning from networks that already beat the rules did not measurably improve
    them (Section 7).

  What remains untested is longer training, other algorithms such as DQN or SAC, adaptive
  value normalization and residual RL.
- **Rule tuning.** In Sections 5 and 6 the rules were not tuned on the training
  distribution. The asymmetry favours RL, yet the rules win. Systems work that tunes its
  rule baselines (Wang et al., 2024)<!--ref:wang2024autothrottle--> would set a higher bar
  still. Section 7 tunes one, and on new generated traces it scores only 0.0021 below `sim_hpa`.
  On real traffic it scores worse than `sim_hpa` (Section 8).

**Other threats.**
- **Checkpoint selection.** Validation traces chose the checkpoints, so validation scores
  are optimistic for PPO. The held-out results in Section 5 avoid this. The Stage 3
  results do not.
- **Trace coverage.** The intervals are over seeds on seven canonical traces, and one
  trace carries about 75% of M4's gap to `sim_hpa`. The 18 generalization traces point
  the same way, but they have no intervals.
- **The score.** S weights traces equally, which magnifies losses on cheap traces. Under
  raw total cost the learned models beat `static`, but they still lose to both rules
  (Table 1).
- **The baselines.** `sim_hpa` imitates the HPA and is not the real controller.
- **The simulator.** Except for four changed settings in Section 8, we ran one simulator
  configuration. Its latency is a model, and its bottleneck is fixed by design. Real
  microservice benchmarks such as DeathStarBench
  (Gan et al., 2019)<!--ref:gan2019deathstarbench--> differ in all of these. Nothing ran on
  a cluster.
- **Designer knowledge.** The canonical traces were unseen by the policies but known to
  the designers from earlier baseline work.

**Lessons.**
- **Measure the headroom first.** A planner in the simulator shows how much any controller
  could gain, and whether a trained network falls short because of its design or its
  training. Ours came after every PPO run. It should have come first.
- **Test outside the training generator before claiming a win.** Our networks won on 420 new
  traces from the generator they were trained on, and lost on recorded traffic. Held-out traces
  from the same generator gave no warning.
- **Compare learned autoscalers against simple rules, tuned where possible.** Simple
  policies can be competitive even in continuous control (Rajeswaran et al.,
  2017)<!--ref:rajeswaran2017simplicity-->.
- **Report pod-seconds next to SLO cost.** A single cost score hides where the cost
  comes from.
- **Fix stopping rules before screening.** Our exit rule ended Stage 3 after 30 runs,
  instead of an open-ended search through further arms.

## 10 Conclusion

In a simulated five-service mesh, PPO autoscalers lost to simple rules:
- six architectures, including GATv2 over the call graph and GATv2 with a GRU;
- tuned, and trained on 10 seeds each;
- evaluated once on held-out traces.

They over-provisioned, using 42% to 77% more pod-seconds than the rules for SLO and
failure costs within 2% of theirs. Three fixes aimed at the diagnosed causes did not
change this, and the protocol stopped the study there, as it said it would. The result is
bounded to PPO, this simulator and these baselines.

On the traffic it was trained on, the network was not the obstacle. In an exploratory follow-up,
the same architecture with the same observation copied a planner and beat a tuned rule on 420 new
traces, by about 1.7% on average and with 5% fewer pod-seconds. But that win did not carry over.
Under a plan published in advance, ten such networks lost to the same rule on recorded web and
serverless traffic, by about 3.8% on average. In this study, the simple rules remain the better
choice for traffic that the training did not cover.

Two attempts at a repair stopped early, under rules fixed in advance (Section 8). A planner that
expects traffic to move only about matched the best simple rule. Networks taught by a planner that knows
the next two minutes still cost about 8% more than that rule on development windows. A better teacher
alone was not enough.

Two steps follow. The first is to correct a rule instead of replacing it. Residual RL
(Johannink et al., 2019)<!--ref:johannink2019residual--> learns a correction on top of a
controller, so it would start from the rule's low pod count. Systems
that put a learned layer over heuristics, such as Autothrottle (Wang et al.,
2024)<!--ref:wang2024autothrottle--> and AWARE (Qiu et al.,
2023)<!--ref:qiu2023aware-->, suggest that this design is practical. We have not tested it, and a
test needs recordings that nobody has used yet, because the windows of Section 8 are spent. The second is
to relax the perfect teacher, by planning in a learned or deliberately wrong model.

## Statements

**Limitations.** Section 9 lists them: scope, validation reuse in Stage 3, intervals over
seeds on seven traces, the choice of score, an imitation of the HPA, essentially one simulator
configuration, no cluster experiment, and designer knowledge of the canonical traces.
Section 4 states which parts of the protocol were pushed to the repository before the
runs. Section 7 gives the limits of the imitation study, whose rules have no independent
date, and Section 8 those of the test on real traffic.

**Data and code availability.** The simulator, shield, training and evaluation code,
specifications, result files and analysis scripts are in a public repository [anonymized
link for review]. The checkpoints and episode manifests of the Stage 2 final runs and of
Stage 3 (about 2.2 GB) are kept outside the repository [archive and DOI to be added].
So are the imitation networks of Sections 7 and 8, and the tuning diagnostic behind one count in
Section 5 (the 9 selected checkpoints). The two recordings of Section 8 are public and are not
copied into the repository. It holds the script that fetches them, the list of windows with a hash
of each trace, and the costs per window.

**Ethics.** This study uses simulation only. It involves no human participants and no
deployed system. From the two public recordings it uses only the number of requests or calls
over time. The World Cup logs replace client addresses with integers, and we did not use them.
All runs used the CPU of one Apple M2 computer
(8 GB), with one thread per process.

**Author contributions (CRediT).** The sole author: conceptualization and methodology,
by choosing among AI-generated proposals; supervision; and project administration. The
software, validation, formal analysis, visualization and writing were done by the AI
tools named in the AI-use statement, under the author's direction.

**Competing interests.** None. **Funding.** None.

**AI-use statement.** The author used generative AI tools for most of this work:
- **Gemini (Google) and ChatGPT (OpenAI)** proposed the research idea and the designs for
  the simulator, the workloads, the baselines and the Stage 2 training protocol, from
  which the specifications were written. They also critiqued the specifications and the
  code at stage gates. The author collected their proposals, had the tools critique one
  another, and chose the ideas to keep.
- **Claude Code (Anthropic)** wrote the specifications from those designs. It implemented
  the simulator, the safety shield, the synthetic workload generators, and the training,
  evaluation and analysis code with its tests. It proposed the Stage 3 diagnoses, fixes
  and exit rule, the follow-up in Section 7 with its judging rules, the test in Section 8
  with its plan, its pass rule and its two recordings, and the two attempts at a repair in Section 8
  with their plans and stopping rules. It wrote the code that turns the
  recordings into traffic. It interpreted the results and proposed the explanations in Section 9.
  It searched and summarized the literature, identified the research gap, checked every
  citation against Crossref, the arXiv API or a publisher record, and formatted the
  references. It made the figures, ran simulated peer reviews of the draft, and drafted
  and edited the whole manuscript, including the title, abstract and structure.

No AI tool was used for theoretical results or proofs, or for translation; the paper has
none of these. The two recordings in Section 8 are external datasets and were not made by an AI
tool. No AI tool is an author.

The author signed off each specification before its runs and approved each stage after
it, choosing among AI-proposed options. The follow-up in Section 7 had no specification.
The author approved the planner study, the two training rounds and the fine-tuning before
each one ran; Claude Code added the comparison with the PPO networks while drafting. The author
approved the plan of the test in Section 8, with its training runs and downloads, before any of
them ran, and merged the plan and the lock into the public repository before scoring. The author
also approved and merged the plan of each attempt at a repair before any of it ran. Checking
relied on automated tests and mutation checks, cross-review between the AI tools, and a script that recomputes the reported
numbers from the result files. The author approved stages on the basis of these checks
and did not re-check results or text by hand. Every number in the paper comes from
recorded code runs, not from model-generated text. The author takes full responsibility
for the content of this paper.

## References

Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep
reinforcement learning at the edge of the statistical precipice. In *Advances in Neural
Information Processing Systems* (Vol. 34). https://arxiv.org/abs/2108.13264

Albanie, S., Henriques, J. F., Bertinetto, L., Hernández-García, A., Doughty, H., & Varol,
G. (Eds.). (2022). *NeurIPS 2021 Workshop on Pre-registration in Machine Learning*
(Proceedings of Machine Learning Research, Vol. 181). PMLR.
https://proceedings.mlr.press/v181/

Alshiekh, M., Bloem, R., Ehlers, R., Könighofer, B., Niekum, S., & Topcu, U. (2018). Safe
reinforcement learning via shielding. *Proceedings of the AAAI Conference on Artificial
Intelligence*, *32*(1). https://doi.org/10.1609/aaai.v32i1.11797

Andrychowicz, M., Raichuk, A., Stańczyk, P., Orsini, M., Girgin, S., Marinier, R.,
Hussenot, L., Geist, M., Pietquin, O., Michalski, M., Gelly, S., & Bachem, O. (2021). What
matters for on-policy deep actor-critic methods? A large-scale study. In *9th
International Conference on Learning Representations (ICLR 2021)*.
https://arxiv.org/abs/2006.05990

Arlitt, M., & Jin, T. (1998). *1998 World Cup web site access logs* [Data set]. Internet Traffic
Archive. https://ita.ee.lbl.gov/html/contrib/WorldCup.html

Bai, H., Xu, M., Ye, K., Buyya, R., & Xu, C. (2024). DRPC: Distributed reinforcement
learning approach for scalable resource provisioning in container-based clusters. *IEEE
Transactions on Services Computing*, *17*(6), 3473–3484.
https://doi.org/10.1109/TSC.2024.3433388

Booth, S., Knox, W. B., Shah, J., Niekum, S., Stone, P., & Allievi, A. (2023). The perils
of trial-and-error reward design: Misdesign through overfitting and invalid task
specifications. *Proceedings of the AAAI Conference on Artificial Intelligence*,
*37*(5), 5920–5929. https://doi.org/10.1609/aaai.v37i5.25733

Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph attention networks? In
*10th International Conference on Learning Representations (ICLR 2022)*.
https://arxiv.org/abs/2105.14491

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., &
Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for
statistical machine translation. In *Proceedings of the 2014 Conference on Empirical
Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734). Association for
Computational Linguistics. https://doi.org/10.3115/v1/D14-1179

Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P., Mahmood, A. R., & Sutton, R. S.
(2024). Loss of plasticity in deep continual learning. *Nature*, *632*(8026), 768–774.
https://doi.org/10.1038/s41586-024-07711-7

Dulac-Arnold, G., Levine, N., Mankowitz, D. J., Li, J., Paduraru, C., Gowal, S., & Hester,
T. (2021). Challenges of real-world reinforcement learning: Definitions, benchmarks and
analysis. *Machine Learning*, *110*(9), 2419–2468.
https://doi.org/10.1007/s10994-021-05961-4

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Springer US.
https://doi.org/10.1007/978-1-4899-4541-9

Engstrom, L., Ilyas, A., Santurkar, S., Tsipras, D., Janoos, F., Rudolph, L., & Madry, A.
(2020). Implementation matters in deep policy gradients: A case study on PPO and TRPO. In
*8th International Conference on Learning Representations (ICLR 2020)*.
https://arxiv.org/abs/2005.12729

Fang, Z., Ma, H., Chen, G., & Buyya, R. (2026). HGraphScale: Hierarchical graph learning
for autoscaling microservice applications in container-based cloud computing. *IEEE
Transactions on Services Computing*, *19*(1), 410–422.
https://doi.org/10.1109/TSC.2026.3651267

Gan, Y., Zhang, Y., Cheng, D., Shetty, A., Rathi, P., Katarki, N., Bruno, A., Hu, J.,
Ritchken, B., Jackson, B., Hu, K., Pancholi, M., He, Y., Clancy, B., Colen, C., Wen, F.,
Leung, C., Wang, S., Zaruvinsky, L., . . . Delimitrou, C. (2019). An open-source benchmark
suite for microservices and their hardware-software implications for cloud & edge
systems. In *Proceedings of the Twenty-Fourth International Conference on Architectural
Support for Programming Languages and Operating Systems (ASPLOS '19)* (pp. 3–18).
Association for Computing Machinery. https://doi.org/10.1145/3297858.3304013

Garí, Y., Monge, D. A., Pacini, E., Mateos, C., & García Garino, C. (2021). Reinforcement
learning-based application autoscaling in the cloud: A survey. *Engineering Applications
of Artificial Intelligence*, *102*, Article 104288.
https://doi.org/10.1016/j.engappai.2021.104288

Gias, A. U., Casale, G., & Woodside, M. (2019). ATOM: Model-driven autoscaling for
microservices. In *2019 IEEE 39th International Conference on Distributed Computing
Systems (ICDCS)* (pp. 1994–2004). IEEE. https://doi.org/10.1109/ICDCS.2019.00197

Hakimzadeh, K., Nicholson, P. K., Lugones, D., & Payberah, A. H. (2021). IMITA: Imitation
learning for generalizing cloud orchestration. In *2021 IEEE/ACM 21st International
Symposium on Cluster, Cloud and Internet Computing (CCGrid)* (pp. 237–246). IEEE.
https://doi.org/10.1109/CCGrid51090.2021.00033

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P.,
Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M.,
Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M.,
Peterson, P., . . . Oliphant, T. E. (2020). Array programming with NumPy. *Nature*,
*585*(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2

Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep
reinforcement learning that matters. *Proceedings of the AAAI Conference on Artificial
Intelligence*, *32*(1). https://doi.org/10.1609/aaai.v32i1.11694

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian
Journal of Statistics*, *6*(2), 65–70. https://www.jstor.org/stable/4615733

Huang, S., & Ontañón, S. (2022). A closer look at invalid action masking in policy
gradient algorithms. *The International FLAIRS Conference Proceedings*, *35*.
https://doi.org/10.32473/flairs.v35i.130584

Johannink, T., Bahl, S., Nair, A., Luo, J., Kumar, A., Loskyll, M., Ojea, J. A.,
Solowjow, E., & Levine, S. (2019). Residual reinforcement learning for robot control. In
*2019 International Conference on Robotics and Automation (ICRA)* (pp. 6023–6029). IEEE.
https://doi.org/10.1109/ICRA.2019.8794127

Karl, F., Kemeter, M., Dax, G., & Sierak, P. (2024). Position: Embracing negative results
in machine learning. In *Proceedings of the 41st International Conference on Machine
Learning* (Vol. 235, pp. 23256–23265). PMLR. https://proceedings.mlr.press/v235/karl24a.html

Katsikopoulos, K. V., & Engelbrecht, S. E. (2003). Markov decision processes with delays
and asynchronous cost collection. *IEEE Transactions on Automatic Control*, *48*(4),
568–574. https://doi.org/10.1109/TAC.2003.809799

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *3rd
International Conference on Learning Representations (ICLR 2015)*.
https://arxiv.org/abs/1412.6980

Kubernetes Authors. (2026, December 3). *Horizontal Pod Autoscaling*. Kubernetes
Documentation. Retrieved December 5, 2026, from
https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/

Lorido-Botran, T., Miguel-Alonso, J., & Lozano, J. A. (2014). A review of auto-scaling
techniques for elastic applications in cloud environments. *Journal of Grid Computing*,
*12*(4), 559–592. https://doi.org/10.1007/s10723-014-9314-7

Mao, H., Alizadeh, M., Menache, I., & Kandula, S. (2016). Resource management with deep
reinforcement learning. In *Proceedings of the 15th ACM Workshop on Hot Topics in
Networks (HotNets '16)* (pp. 50–56). Association for Computing Machinery.
https://doi.org/10.1145/3005745.3005750

Mao, H., Schwarzkopf, M., Venkatakrishnan, S. B., Meng, Z., & Alizadeh, M. (2019).
Learning scheduling algorithms for data processing clusters. In *Proceedings of the ACM
Special Interest Group on Data Communication (SIGCOMM '19)* (pp. 270–288). Association
for Computing Machinery. https://doi.org/10.1145/3341302.3342080

Meng, C., Song, S., Tong, H., Pan, M., & Yu, Y. (2023). DeepScaler: Holistic autoscaling
for microservices based on spatiotemporal GNN with adaptive graph learning. In *2023 38th
IEEE/ACM International Conference on Automated Software Engineering (ASE)* (pp. 53–65).
IEEE. https://doi.org/10.1109/ASE56229.2023.00038

Nikishin, E., Schwarzer, M., D'Oro, P., Bacon, P.-L., & Courville, A. (2022). The primacy
bias in deep reinforcement learning. In *Proceedings of the 39th International
Conference on Machine Learning* (Vol. 162, pp. 16828–16847). PMLR.
https://proceedings.mlr.press/v162/nikishin22a.html

Park, J., Choi, B., Lee, C., & Han, D. (2021). GRAF: A graph neural network based
proactive resource allocation framework for SLO-oriented microservices. In *Proceedings
of the 17th International Conference on Emerging Networking EXperiments and Technologies
(CoNEXT '21)* (pp. 154–167). Association for Computing Machinery.
https://doi.org/10.1145/3485983.3494866

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin,
Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison,
M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., . . . Chintala, S. (2019).
PyTorch: An imperative style, high-performance deep learning library. In *Advances in
Neural Information Processing Systems* (Vol. 32). https://arxiv.org/abs/1912.01703

Qiu, H., Banerjee, S. S., Jha, S., Kalbarczyk, Z. T., & Iyer, R. K. (2020). FIRM: An
intelligent fine-grained resource management framework for SLO-oriented microservices.
In *14th USENIX Symposium on Operating Systems Design and Implementation (OSDI 20)* (pp.
805–825). USENIX Association. https://www.usenix.org/conference/osdi20/presentation/qiu

Qiu, H., Mao, W., Wang, C., Franke, H., Youssef, A., Kalbarczyk, Z. T., Başar, T., &
Iyer, R. K. (2023). AWARE: Automate workload autoscaling with reinforcement learning in
production cloud systems. In *2023 USENIX Annual Technical Conference (USENIX ATC 23)*
(pp. 387–402). USENIX Association.
https://www.usenix.org/conference/atc23/presentation/qiu-haoran

Rajeswaran, A., Lowrey, K., Todorov, E., & Kakade, S. (2017). Towards generalization and
simplicity in continuous control. In *Advances in Neural Information Processing Systems*
(Vol. 30). https://arxiv.org/abs/1703.02660

Ross, S., Gordon, G., & Bagnell, D. (2011). A reduction of imitation learning and structured
prediction to no-regret online learning. In *Proceedings of the Fourteenth International
Conference on Artificial Intelligence and Statistics* (Vol. 15, pp. 627–635). PMLR.
https://proceedings.mlr.press/v15/ross11a.html

Rossi, F., Nardelli, M., & Cardellini, V. (2019). Horizontal and vertical scaling of
container-based applications using reinforcement learning. In *2019 IEEE 12th
International Conference on Cloud Computing (CLOUD)* (pp. 329–338). IEEE.
https://doi.org/10.1109/CLOUD.2019.00061

Santos, J., Wauters, T., Volckaert, B., & De Turck, F. (2023). gym-hpa: Efficient
auto-scaling via reinforcement learning for complex microservice-based applications in
Kubernetes. In *NOMS 2023 – 2023 IEEE/IFIP Network Operations and Management Symposium*
(pp. 1–9). IEEE. https://doi.org/10.1109/NOMS56928.2023.10154298

Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-dimensional
continuous control using generalized advantage estimation. In *4th International
Conference on Learning Representations (ICLR 2016)*. https://arxiv.org/abs/1506.02438

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal
policy optimization algorithms* (arXiv:1707.06347). arXiv.
https://arxiv.org/abs/1707.06347

Shahrad, M., Fonseca, R., Goiri, Í., Chaudhry, G., Batum, P., Cooke, J., Laureano, E., Tresness,
C., Russinovich, M., & Bianchini, R. (2020). Serverless in the wild: Characterizing and
optimizing the serverless workload at a large cloud provider. In *2020 USENIX Annual Technical
Conference (USENIX ATC 20)* (pp. 205–218). USENIX Association.
https://www.usenix.org/conference/atc20/presentation/shahrad

Towers, M., Kwiatkowski, A., Terry, J., Balis, J. U., De Cola, G., Deleu, T., Goulão, M.,
Kallinteris, A., Krimmel, M., KG, A., Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai,
J. J., Tan, H., & Younis, O. G. (2024). *Gymnasium: A standard interface for
reinforcement learning environments* (arXiv:2407.17032). arXiv.
https://arxiv.org/abs/2407.17032

Tuli, S., Casale, G., & Jennings, N. R. (2023). CILP: Co-simulation-based imitation learner
for dynamic resource provisioning in cloud computing environments. *IEEE Transactions on
Network and Service Management*, *20*(4), 4448–4460.
https://doi.org/10.1109/TNSM.2023.3268250

van Hasselt, H., Guez, A., Hessel, M., Mnih, V., & Silver, D. (2016). Learning values
across many orders of magnitude. In *Advances in Neural Information Processing Systems*
(Vol. 29). https://arxiv.org/abs/1602.07714

Wang, Z., Li, P., Liang, C.-J. M., Wu, F., & Yan, F. Y. (2024). Autothrottle: A practical
bi-level approach to resource management for SLO-targeted microservices. In *21st USENIX
Symposium on Networked Systems Design and Implementation (NSDI 24)* (pp. 149–165). USENIX
Association. https://www.usenix.org/conference/nsdi24/presentation/wang-zibo

Xu, M., Liao, J., Wen, L., Wu, H., Ye, K., Buyya, R., & Xu, C. (2025). *Auto-scaling
approaches for microservice applications: A survey and taxonomy* (arXiv:2507.17128).
arXiv. https://arxiv.org/abs/2507.17128

Zhang, G., Sun, C., Zhao, K., Chu, X., Sarkani, S., & Fossaceca, J. (2026). *When does
deep RL beat calibrated baselines? A benchmark study on adaptive resource control*
(arXiv:2605.26418). arXiv. https://arxiv.org/abs/2605.26418

Zhang, Y., Hua, W., Zhou, Z., Suh, G. E., & Delimitrou, C. (2021). Sinan: ML-based and
QoS-aware resource management for cloud microservices. In *Proceedings of the 26th ACM
International Conference on Architectural Support for Programming Languages and
Operating Systems (ASPLOS '21)* (pp. 167–181). Association for Computing Machinery.
https://doi.org/10.1145/3445814.3446693

## Appendix (outline)

- **A.** Per-seed canonical scores for Stage 2, and the generalization suite.
- **B.** Secondary results: last-finite checkpoints, TRUNC-BOOT, and GAMMA-1 (training
  with γ = 1 instead of 0.99).
- **C.** Gate 2B tuning results, including the near-ties between configurations.
- **D.** Stage 3 per-run table, critic fit per seed, and the power analysis. That
  analysis (σ_plan = 0.06, N = 15, power 0.851) was recorded and not used.
- **E.** The Stage 3 pod-seconds replay and its checks.
- **F.** Reproducibility: commits, specifications, the three test suites (1,070 + 110 +
  108 = 1,288 tests), the mutation check (23 of 23 mutants killed), run times and the
  software versions (PyTorch 2.15.0, Python 3.13.0; Harris et al.,
  2020<!--ref:harris2020numpy-->; Paszke et al., 2019<!--ref:paszke2019pytorch-->).
- **G.** The imitation study: the planner, the loss, the settings tried on development
  traces, the rules written before scoring, per-run scores, and the gap by traffic family with
  standard errors.
- **H.** The test on real traffic: the plan, the choice of windows, per-network scores, the
  steady and unsteady windows apart, the five versions of the second planner, the nine trial networks,
  and the 156 tests of the follow-up's code.
