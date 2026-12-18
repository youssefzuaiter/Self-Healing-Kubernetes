# Literature Search Report

Phase 1 of the workshop paper, searched on 2026-12-05. It follows `CONFIG.md` (strict
citation verification, `cs_ml` evidence profile) and the four strands in `PLAN.md` §2.
Nothing here is drafted paper text.

## What this changes in the plan

Four findings matter before drafting. The plan is unchanged until you decide on them.

1. **There is close prior work.** Zhang et al. (2026), an arXiv preprint, found that a
   rule-based HPA at a 70% CPU target cost less than each of six deep-RL algorithms (PPO,
   DQN, A2C, SAC, TD3, DDPG) on all six workloads they tested. Their RL agents also kept
   more replicas on average: 2.7–3.8 against 2.0–3.0. That is the same direction as our
   C1 and C2. Their setting is one service, 50k training steps and 5 seeds. They name
   multi-service scaling as open work, which is exactly what this project did. So the
   paper cannot present "rules beat RL in simulated autoscaling" as new. It can present:
   - the multi-service mesh with a shared bottleneck that cannot scale;
   - topology-aware policies (GATv2, GATv2 + GRU);
   - about 20 times the training budget (1,036,800 steps per run) and 10 seeds;
   - baselines that were *not* tuned on the training distribution, and still win;
   - the pod-seconds diagnosis at about the same SLO and failure cost;
   - three pre-registered fixes with an exit rule, which I found no counterpart to.
2. **The placeholder gap sentence is only partly supported.** It said RL autoscalers are
   *usually* reported against default or untuned rules. Some are: gym-hpa reports its
   gains against "default scaling mechanisms" (abstract). But careful systems papers tune
   their rule baselines. Autothrottle tried several CPU thresholds for each experiment and
   tuned Sinan by hand (§5.1, Appendix F). I did not count the literature systematically,
   so "usually" cannot stay. A proposed replacement is in [Identified gaps](#identified-gaps).
3. **Title 3 now fits best.** "Do Graph-Based PPO Autoscalers Beat Simple Rules? A
   Pre-Registered Negative Result" names the two things Zhang et al. do not have. Title 1
   still works. This is your call.
4. **A robustness note on C4, from the repository.** While checking which statistics the
   paper cites, I saw in the Gate 2C results report that `D_rec` under the `TRUNC-BOOT`
   variant has a 95% t-interval of [−0.049, +0.048]. If C4 stays, the paper should say the
   recurrence effect does not survive that variant. This is already in the report; it just
   needs to reach the paper.

## Search strategy

**Question.** Do PPO autoscalers, including graph-based ones, beat simple rules in a
simulated microservice mesh, and if not, why, and do targeted training fixes close the gap?

**Concepts.** Autoscaling (horizontal pod autoscaling, replica scaling, elastic
provisioning); learned resource management (reinforcement learning, PPO, machine learning
for systems); service topology (microservice call graph, graph neural networks, GATv2);
evaluation rigour (baselines, seeds, pre-registration, negative results).

**Sources searched.**

| Source | Use |
|---|---|
| Crossref REST API | DOI lookup for every DOI cited; title search for 9 works whose DOI was unknown or wrong |
| arXiv API | Lookup of every arXiv ID cited; abstracts and comments for venue |
| Web search (13 queries) | Discovery of graph-based autoscalers, rule-versus-RL comparisons, negative results, pre-registration in ML; confirmation of USENIX, JSTOR and PMLR records |
| Publisher and proceedings pages | USENIX (FIRM, AWARE, Autothrottle), PMLR (Karl et al., 2024; PMLR 181), Kubernetes documentation |
| Full text, selected sections | Zhang et al. (2026), Autothrottle and FIRM, where the gap sentence depends on their baselines |

dblp and Semantic Scholar refused automated requests (a bot check and a rate limit), so
neither was used. No bot check was bypassed.

**Search strings** (web search, 2026-12-05):

```
graph neural network reinforcement learning microservice autoscaling Kubernetes horizontal scaling
reinforcement learning autoscaling microservices evaluation baselines default Kubernetes HPA threshold untuned comparison critique reproducibility
reinforcement learning autoscaler fails to outperform simple threshold heuristic negative result cloud autoscaling
deep reinforcement learning autoscaler over-provisioning more replicas than needed microservices learned policy resource waste analysis
pre-registration machine learning experiments NeurIPS preregistration workshop proceedings PMLR
```

The other eight queries looked up named works: ATOM, FIRM, Holm (1979), AWARE,
Autothrottle, Erlang/COLA, gym-hpa and Andrychowicz et al. (2021).

**Inclusion criteria.**

- Peer-reviewed papers, or preprints admitted by the `cs_ml` profile, on:
  - autoscaling rules;
  - learned resource management for services;
  - graph-based autoscalers;
  - rigour in deep RL;
  - the methods the project uses.
- Every work must resolve by DOI, arXiv ID or a publisher record.
- The Kubernetes HPA documentation is included as the primary description of the rule
  `sim_hpa` imitates.

**Exclusion criteria.**

- Grey literature: theses, SSRN uploads, GitHub READMEs, preprints.org reviews.
- Works whose relevant claim could not be checked.
- Off-topic hits.

**Date range.** No lower bound for foundational methods (Holm, 1979; Efron & Tibshirani,
1993). 2014–2026 for the autoscaling and RL literature.

### Coverage distribution advisory

No distributional skew advisory triggered. No single value reaches 70% of the 66
sources in any dimension:

- **Time:** 2020s, 37 of 66 (56%).
- **Method:** systems prototypes, 21 of 66 (32%). Taken together with experimental
  studies, they reach 37 of 66 (56%).
- **Venue tier:** preprint-only, 7 of 66 (11%).

Geography does not apply.

## Screening results

| Step | Count |
|---|---|
| Web search results scanned (13 queries) | about 120 |
| Candidates assessed, named in the plan or found by search | 79 |
| Excluded after a title, abstract or record check | 13 |
| **Final included sources** | **66**, all verified (42 core, 24 reserve) |

**Excluded, with reasons.**

| Work | Reason |
|---|---|
| Wanigasooriya & Ekanayake (2026), NimbusGuard, arXiv:2604.11017 | The abstract claims better cost efficiency than HPA, but a search summary of the body describes the opposite. Not read, and not peer-reviewed as far as checked. |
| Santos et al. (2025), NOMS, 10.1109/NOMS57970.2025.11073717 | Only the title was seen; not needed. |
| Arjona-Medina et al., RUDDER, arXiv:1806.07857 | Verified, but Katsikopoulos & Engelbrecht (2003) covers the delay argument. |
| Sutton & Barto (2018) | No DOI in Crossref; not needed. |
| Calheiros et al. (2011), CloudSim | Verified, but the paper does not compare simulators. |
| Schroeder et al. (2023), arXiv:2311.18659 | Off-topic: ML inference-serving frameworks. |
| Knox et al. (2023), reward misdesign in driving | Booth et al. (2023) covers the point. |
| Six other hits: Smart HPA, KIS-S, VERA, HPAQT, an edge-serverless RL preprint and a preprints.org review | Not read; peripheral or grey literature. |

**Correction.** I first had ATOM (Gias et al., 2019) as `10.1109/ICDCS.2019.00179`. That
DOI resolves to a different ICDCS paper. The correct DOI, found by a Crossref title
search, is `10.1109/ICDCS.2019.00197`.

**Retractions (advisory).** Crossref shows no `update-to` record, meaning no retraction or
correction notice, for any of the 38 cited DOIs. No arXiv record carries a withdrawal
comment.

The raw verification records are in `paper/lit/`: the Crossref JSON and the arXiv XML.

## Annotated bibliography

Each entry gives its key, how it was verified, and its use. **Core** sources are likely to
be cited; **reserve** sources back a point if a reviewer asks.

Method weaknesses follow the ARS per-source rule. Most entries were checked at the level of
metadata and abstract only, so they say "not assessed". Three works were read in part,
because the gap sentence depends on them, and those carry assessed items.

### A. Autoscaling rules and models

**kubernetes2026hpa** — The Kubernetes Authors. *Horizontal Pod Autoscaling*. Kubernetes
documentation, last modified 2026-12-03, accessed 2026-12-05.
- **Verification:** page fetched.
- **Type:** primary technical documentation.
- **Content:** the controller sets desired replicas to the ceiling of current replicas
  times the ratio of current to desired metric value. It skips changes within a 0.1
  tolerance, and its downscale stabilization window defaults to 5 minutes.
- **Use (core):** Section 3, to define what `sim_hpa` imitates and where it differs.
- **Method weaknesses:** not applicable (documentation).

**burns2016borg** — Burns, B., Grant, B., Oppenheimer, D., Brewer, E., & Wilkes, J. (2016).
Borg, Omega, and Kubernetes. *ACM Queue*, 14(1), 70–93.
- **Verification:** Crossref, `10.1145/2898442.2898444`.
- **Type:** practitioner article.
- **Use (reserve):** Introduction, the Kubernetes context.
- **Method weaknesses:** not assessed (read scope: metadata).

**loridobotran2014review** — Lorido-Botran, T., Miguel-Alonso, J., & Lozano, J. A. (2014).
A review of auto-scaling techniques for elastic applications in cloud environments.
*Journal of Grid Computing*, 12(4), 559–592.
- **Verification:** Crossref, `10.1007/s10723-014-9314-7`.
- **Type:** review. It classifies autoscalers as threshold rules, RL, queueing theory,
  control theory and time-series analysis.
- **Use (core):** Related work, the taxonomy of rules.
- **Method weaknesses:** not assessed (read scope: metadata; Crossref has no abstract, checked 2026-12-05).
- **Draft use, round 1:** cited only as a review of cloud autoscaling. The taxonomy under
  "Type" is not cited, because the metadata does not show it.

**qu2018autoscaling** — Qu, C., Calheiros, R. N., & Buyya, R. (2018). Auto-scaling web
applications in clouds: A taxonomy and survey. *ACM Computing Surveys*, 51(4), 1–33.
- **Verification:** Crossref, `10.1145/3148149`. Issued online 2018-07-13; print 2019.
- **Type:** survey.
- **Use (reserve):** Related work.
- **Method weaknesses:** not assessed (read scope: metadata).

**gias2019atom** — Gias, A. U., Casale, G., & Woodside, M. (2019). ATOM: Model-driven
autoscaling for microservices. In *2019 IEEE 39th International Conference on Distributed
Computing Systems (ICDCS)* (pp. 1994–2004).
- **Verification:** Crossref, `10.1109/ICDCS.2019.00197` (corrected DOI).
- **Type:** systems paper. A layered queueing network model is solved at run time to
  choose the scaling. The abstract reports 30–37% more throughput than rule-based
  controllers under heavy load.
- **Relevance:** a model-based multi-service autoscaler, the non-RL alternative.
- **Use (reserve):** Related work.
- **Method weaknesses:** not assessed (read scope: abstract, via search summary).

**rzadca2020autopilot** — Rzadca, K., Findeisen, P., Swiderski, J., Zych, P., Broniek, P.,
Kusmierek, J., Nowak, P., Strack, B., Witusowski, P., Hand, S., & Wilkes, J. (2020).
Autopilot: Workload autoscaling at Google. In *Proceedings of the Fifteenth European
Conference on Computer Systems (EuroSys '20)* (pp. 1–16).
- **Verification:** Crossref, `10.1145/3342195.3387524` (11 authors).
- **Type:** production systems paper.
- **Relevance:** autoscaling at scale in production uses mostly recommender and heuristic
  methods.
- **Use (reserve):** Introduction or Discussion.
- **Method weaknesses:** not assessed (read scope: metadata).

**delimitrou2014quasar** — Delimitrou, C., & Kozyrakis, C. (2014). Quasar:
Resource-efficient and QoS-aware cluster management. In *Proceedings of ASPLOS '14*
(pp. 127–144).
- **Verification:** Crossref, `10.1145/2541940.2541941`.
- **Relevance:** the cost of over-reserving capacity, for the motivation.
- **Use (reserve):** Introduction.
- **Method weaknesses:** not assessed (read scope: metadata).

**gan2019deathstarbench** — Gan, Y., et al. (2019). An open-source benchmark suite for
microservices and their hardware-software implications for cloud & edge systems. In
*Proceedings of ASPLOS '19* (pp. 3–18).
- **Verification:** Crossref, `10.1145/3297858.3304013` (24 authors).
- **Relevance:** the standard real microservice benchmark. The paper should say ours is a
  simulator, not DeathStarBench.
- **Use (core):** Threats to validity.
- **Method weaknesses:** not assessed (read scope: metadata).

**xu2025survey** — Xu, M., Liao, J., Wen, L., Wu, H., Ye, K., Buyya, R., & Xu, C. (2025).
Auto-scaling approaches for microservice applications: A survey and taxonomy.
arXiv:2507.17128.
- **Verification:** arXiv API, v2 of 2026-03-09; no journal reference.
- **Type:** survey of microservice autoscalers since 2018.
- **Use (core):** Related work, as a single pointer to the field.
- **Method weaknesses:** not assessed (read scope: abstract).

### B. Learned resource management for services

**zhang2026rlscale** — Zhang, G., Sun, C., Zhao, K., Chu, X., Sarkani, S., & Fossaceca, J.
(2026). When does deep RL beat calibrated baselines? A benchmark study on adaptive
resource control. arXiv:2605.26418.
- **Verification:** arXiv API, v3 of 2026-06-14. No journal reference, so not peer-reviewed
  as far as checked.
- **Type:** benchmark study. Six DRL algorithms × six workloads × five seeds against an
  HPA-style rule at a 70% CPU target, in a single-service simulator calibrated to a Kind
  cluster. The abstract's "240 runs" fits 8 policies (the six, the rule and a random
  policy) × 6 × 5; that breakdown is our arithmetic, not stated by the authors.
- **Key findings:**
  - The rule had the lowest cost on every workload among policies that met the authors'
    cut-off for SLO violations (Table 2 caption). DDPG cost less on every workload (0.0011
    against 0.0021–0.0033) but had 300–989 SLO violations (Table 3), so the abstract's
    "lowest cost on all six workloads" holds only under that cut-off. Checked 2026-12-14
    against v3 (abstract, Sections 3.2–3.3, 4.1–4.2, 5).
  - RL agents held more replicas on average.
  - PPO cut violations on bursty traffic, but only at higher cost.
  - Discrete-action algorithms did far better than continuous ones.
- **Relevance:** the closest prior work. It agrees with C1 and with the direction of C2,
  for one service.
- **Use (core):** Introduction (gap), Related work, Discussion.
- **Method weaknesses** (empirical; read: abstract, §1, §2 in part, §3.1, §3.3–3.4,
  §4.1 opening, §5):
  - checked: found: external validity, internal validity | checked: none found: — | not
    checked: research hypothesis clarity, variable operational definitions, statistical
    reporting completeness, conclusion conservatism.
  - One service in a simulator calibrated to one Kind cluster. This distorts transfer to
    meshes where services share a downstream dependency. [author-acknowledged, section:
    §5 Limitations]
  - A 50k-step training budget. This distorts the comparison if RL needs longer to
    converge. [author-acknowledged, section: §5 Limitations]
  - "Calibrated" means the common 70% production target, with no per-workload search.
    This distorts the label when another target would cost less. [reader-inferred]

**qiu2020firm** — Qiu, H., Banerjee, S. S., Jha, S., Kalbarczyk, Z. T., & Iyer, R. K.
(2020). FIRM: An intelligent fine-grained resource management framework for SLO-oriented
microservices. In *14th USENIX Symposium on Operating Systems Design and Implementation
(OSDI 20)* (pp. 805–825).
- **Verification:** USENIX page; arXiv:2008.08509.
- **Type:** systems paper. An SVM localizes SLO violations, and RL then adjusts
  fine-grained resources.
- **Baselines:** the Kubernetes autoscaling mechanism and an AIMD rule (§4.4). AIMD beat
  the Kubernetes mechanism.
- **Use (core):** Related work.
- **Method weaknesses** (empirical; read: abstract, §4.4 baseline passages):
  - checked: found: internal validity | not checked: the other five criteria.
  - The baselines are two rule-based controllers, and the read sections do not say how
    they were configured. This distorts the size of the gains if a better-configured rule
    would close part of the gap. [reader-inferred]

**zhang2021sinan** — Zhang, Y., Hua, W., Zhou, Z., Suh, G. E., & Delimitrou, C. (2021).
Sinan: ML-based and QoS-aware resource management for cloud microservices. In
*Proceedings of ASPLOS '21* (pp. 167–181).
- **Verification:** Crossref, `10.1145/3445814.3446693`.
- **Type:** systems paper. Learned models of the QoS of the microservice graph guide
  allocation.
- **Use (core):** Related work.
- **Method weaknesses:** not assessed (read scope: metadata; Crossref has no abstract, checked 2026-12-05).
- **Draft use, round 1:** cited only for learned, QoS-aware resource management of
  microservices, as the title states.

**gan2019seer** — Gan, Y., Zhang, Y., Hu, K., Cheng, D., He, Y., Pancholi, M., &
Delimitrou, C. (2019). Seer: Leveraging big data to navigate the complexity of performance
debugging in cloud microservices. In *Proceedings of ASPLOS '19* (pp. 19–33).
- **Verification:** Crossref, `10.1145/3297858.3304004`.
- **Use (reserve):** Related work, learned models of microservice graphs.
- **Method weaknesses:** not assessed (read scope: metadata).

**park2021graf** — Park, J., Choi, B., Lee, C., & Han, D. (2021). GRAF: A graph neural
network based proactive resource allocation framework for SLO-oriented microservices. In
*Proceedings of CoNEXT '21* (pp. 154–167).
- **Verification:** Crossref, `10.1145/3485983.3494866`.
- **Type:** systems paper. A GNN predicts tail latency over the call graph to allocate CPU.
- **Use (core):** Related work, graph-based autoscalers.
- **Method weaknesses:** not assessed (read scope: abstract, via search summary).

**park2024graf** — Park, J., Choi, B., Lee, C., & Han, D. (2024). Graph neural
network-based SLO-aware proactive resource autoscaling framework for microservices.
*IEEE/ACM Transactions on Networking*, 32(4), 3331–3346.
- **Verification:** Crossref, `10.1109/TNET.2024.3393427`.
- **Type:** journal extension of GRAF.
- **Use (reserve):** cite together with park2021graf.
- **Method weaknesses:** not assessed (read scope: metadata).

**nguyen2022graphphpa** — Nguyen, H. X., Zhu, S., & Liu, M. (2022). Graph-PHPA: Graph-based
proactive horizontal pod autoscaling for microservices using LSTM-GNN. In *2022 IEEE 11th
International Conference on Cloud Networking (CloudNet)* (pp. 237–241).
- **Verification:** Crossref, `10.1109/CloudNet55617.2022.9978781`.
- **Relevance:** a graph-based horizontal autoscaler; the search summary reports a
  comparison against default Kubernetes autoscaling.
- **Use (reserve):** Related work.
- **Method weaknesses:** not assessed (read scope: abstract, via search summary).

**meng2023deepscaler** — Meng, C., Song, S., Tong, H., Pan, M., & Yu, Y. (2023). DeepScaler: Holistic autoscaling for
microservices based on spatiotemporal GNN with adaptive graph learning. In *38th IEEE/ACM
International Conference on Automated Software Engineering (ASE)* (pp. 53–65).
- **Verification:** Crossref, `10.1109/ASE56229.2023.00038`; arXiv:2309.00859 (arXiv API).
- **Use (core):** Related work, graph-based autoscalers.
- **Method weaknesses:** not assessed (read scope: metadata).

**fang2026hgraphscale** — Fang, Z., Ma, H., Chen, G., & Buyya, R. (2026). HGraphScale: Hierarchical graph learning
for autoscaling microservice applications in container-based cloud computing. *IEEE
Transactions on Services Computing*, 19(1), 410–422.
- **Verification:** Crossref, `10.1109/TSC.2026.3651267`; arXiv:2511.01881.
- **Type:** a hierarchical graph of containers feeding a deep RL scaling policy, the
  closest design to our M3 and M4.
- **Use (core):** Related work.
- **Method weaknesses:** not assessed (read scope: abstract, via search summary).

**tong2023gma** — Tong, G., Meng, C., Song, S., Pan, M., & Yu, Y. (2023). GMA: Graph multi-agent microservice autoscaling
algorithm in edge-cloud environment. In *2023 IEEE International Conference on Web
Services (ICWS)* (pp. 393–404).
- **Verification:** Crossref, `10.1109/ICWS60048.2023.00058`.
- **Use (reserve):** Related work, graph RL.
- **Method weaknesses:** not assessed (read scope: metadata).

**wang2022deepscaling** — Wang, Z., et al. (2022). DeepScaling: Microservices autoscaling
for stable CPU utilization in large scale cloud systems. In *Proceedings of the 13th
Symposium on Cloud Computing (SoCC '22)* (pp. 16–30).
- **Verification:** Crossref, `10.1145/3542929.3563469`.
- **Use (reserve):** Related work.
- **Method weaknesses:** not assessed (read scope: metadata).

**luo2022prediction** — Luo, S., et al. (2022). The power of prediction: Microservice auto
scaling via workload learning. In *Proceedings of SoCC '22* (pp. 355–369).
- **Verification:** Crossref, `10.1145/3542929.3563477`.
- **Use (reserve):** Related work, predictive autoscaling.
- **Method weaknesses:** not assessed (read scope: metadata).

**yu2019microscaler** — Yu, G., Chen, P., & Zheng, Z. (2019). Microscaler: Automatic scaling
for microservices with an online learning approach. In *2019 IEEE International Conference
on Web Services (ICWS)* (pp. 68–75).
- **Verification:** Crossref, `10.1109/ICWS.2019.00023`.
- **Use (reserve):** Related work.
- **Method weaknesses:** not assessed (read scope: metadata).

**rossi2019rl** — Rossi, F., Nardelli, M., & Cardellini, V. (2019). Horizontal and vertical
scaling of container-based applications using reinforcement learning. In *2019 IEEE 12th
International Conference on Cloud Computing (CLOUD)* (pp. 329–338).
- **Verification:** Crossref, `10.1109/CLOUD.2019.00061`.
- **Use (core):** Related work, RL for container scaling.
- **Method weaknesses:** not assessed (read scope: metadata).

**khaleq2021intelligent** — Khaleq, A. A., & Ra, I. (2021). Intelligent autoscaling of
microservices in the cloud for real-time applications. *IEEE Access*, 9, 35464–35476.
- **Verification:** Crossref, `10.1109/ACCESS.2021.3061890`.
- **Use (reserve):** Related work.
- **Method weaknesses:** not assessed (read scope: metadata).

**santos2023gymhpa** — Santos, J., Wauters, T., Volckaert, B., & De Turck, F. (2023).
gym-hpa: Efficient auto-scaling via reinforcement learning for complex microservice-based
applications in Kubernetes. In *NOMS 2023 – IEEE/IFIP Network Operations and Management
Symposium* (pp. 1–9).
- **Verification:** Crossref, `10.1109/NOMS56928.2023.10154298`.
- **Type:** a Gym framework that trains RL autoscalers on real clusters, built around
  microservice dependencies.
- **Finding:** the abstract reports less resource use and lower response time than
  "default scaling mechanisms".
- **Use (core):** Related work. It is the one example in this set where the baseline is
  described as default.
- **Method weaknesses:** not assessed (read scope: abstract, via search summary).

**qiu2023aware** — Qiu, H., Mao, W., Wang, C., Franke, H., Youssef, A., Kalbarczyk, Z. T.,
Başar, T., & Iyer, R. K. (2023). AWARE: Automate workload autoscaling with reinforcement
learning in production cloud systems. In *2023 USENIX Annual Technical Conference (USENIX
ATC 23)* (pp. 387–402).
- **Verification:** USENIX page.
- **Relevance:** deploying RL autoscalers safely in production, with meta-learning and
  bootstrapped exploration.
- **Use (core):** Related work and Discussion (residual and safe RL).
- **Method weaknesses:** not assessed (read scope: abstract, via search summary).

**wang2024autothrottle** — Wang, Z., Li, P., Liang, C.-J. M., Wu, F., & Yan, F. Y. (2024).
Autothrottle: A practical bi-level approach to resource management for SLO-targeted
microservices. In *21st USENIX Symposium on Networked Systems Design and Implementation
(NSDI 24)* (pp. 149–165).
- **Verification:** USENIX page; arXiv:2212.12180.
- **Type:** systems paper. A learned controller sets CPU-throttle targets, and per-service
  heuristic controllers meet them.
- **Baselines:** the Kubernetes CPU rule in two speeds, with thresholds searched by hand
  for each experiment, and Sinan, tuned by hand (§5.1, Appendix F).
- **Relevance:** evidence that careful systems work does tune rule baselines. Its
  architecture is also a learned layer over heuristics, a precedent for the residual-RL
  next step.
- **Use (core):** Related work and Discussion.
- **Method weaknesses** (empirical; read: abstract, §1, §5.1 baseline passages):
  - checked: found: internal validity | not checked: the other five criteria.
  - None found in the read sections; the baselines are tuned explicitly.
    [author-acknowledged, section: §5.1]

**sachidananda2024erlang** — Sachidananda, V., & Sivaraman, A. (2024). Erlang:
Application-aware autoscaling for cloud microservices. In *Proceedings of the Nineteenth
European Conference on Computer Systems (EuroSys '24)* (pp. 888–923).
- **Verification:** Crossref, `10.1145/3627703.3650084`. The search summary links it to the
  authors' earlier COLA preprint, arXiv:2112.14845.
- **Relevance:** a cost-minimizing microservice autoscaler under a latency constraint.
- **Use (reserve):** Related work.
- **Method weaknesses:** not assessed (read scope: metadata).

**baarzi2021showar** — Baarzi, A. F., & Kesidis, G. (2021). SHOWAR: Right-sizing and
efficient scheduling of microservices. In *Proceedings of SoCC '21* (pp. 427–441).
- **Verification:** Crossref, `10.1145/3472883.3486999`.
- **Use (reserve):** Related work, non-RL microservice autoscaling.
- **Method weaknesses:** not assessed (read scope: metadata).

**nunes2024msra** — Nunes, J. P. K. S., Nejati, S., Sabetzadeh, M., & Nakagawa, E. Y.
(2024). Self-adaptive, requirements-driven autoscaling of microservices. arXiv:2403.08798.
- **Verification:** arXiv API. The arXiv comment says it was accepted at SEAMS 2024; the
  DOI is still to be found at the formatting stage.
- **Finding:** an SLO-driven rule loop met the SLOs with far fewer resources than the HPA.
- **Relevance:** rule design matters as much as rule versus learning.
- **Use (reserve):** Discussion.
- **Method weaknesses:** not assessed (read scope: abstract).

**gari2021survey** — Garí, Y., Monge, D. A., Pacini, E., Mateos, C., & García Garino, C.
(2021). Reinforcement learning-based application autoscaling in the cloud: A survey.
*Engineering Applications of Artificial Intelligence*, 102, 104288.
- **Verification:** Crossref, `10.1016/j.engappai.2021.104288`.
- **Type:** survey of RL autoscaling.
- **Use (core):** Related work.
- **Method weaknesses:** not assessed (read scope: metadata).

**mao2016deeprm** — Mao, H., Alizadeh, M., Menache, I., & Kandula, S. (2016). Resource
management with deep reinforcement learning. In *Proceedings of HotNets '16* (pp. 50–56).
- **Verification:** Crossref, `10.1145/3005745.3005750`.
- **Use (core):** Introduction, where deep RL for resource management starts.
- **Method weaknesses:** not assessed (read scope: metadata).

**mao2019decima** — Mao, H., Schwarzkopf, M., Venkatakrishnan, S. B., Meng, Z., &
Alizadeh, M. (2019). Learning scheduling algorithms for data processing clusters. In
*Proceedings of SIGCOMM '19* (pp. 270–288).
- **Verification:** Crossref, `10.1145/3341302.3342080`.
- **Relevance:** GNN policies trained with policy gradients for a systems problem, the
  closest precedent for graph RL policies.
- **Use (core):** Related work.
- **Method weaknesses:** not assessed (read scope: abstract, arXiv:1810.01963, read 2026-12-05 for review round 1).
  The abstract supports RL over job dependency graphs and a gain over hand-tuned heuristics.

### C. Rigour, baselines and negative results in RL

**henderson2018matters** — Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., &
Meger, D. (2018). Deep reinforcement learning that matters. *Proceedings of the AAAI
Conference on Artificial Intelligence*, 32(1).
- **Verification:** Crossref, `10.1609/aaai.v32i1.11694`.
- **Relevance:** seed variance and reporting practice; the case for 10 seeds and
  intervals.
- **Use (core):** Protocol.
- **Method weaknesses:** not assessed (read scope: abstract, arXiv:1709.06560, read 2026-12-05 for review round 1).
  The abstract supports run-to-run variance making results hard to interpret.

**agarwal2021precipice** — Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., &
Bellemare, M. G. (2021). Deep reinforcement learning at the edge of the statistical
precipice. In *Advances in Neural Information Processing Systems 34 (NeurIPS 2021)*.
- **Verification:** arXiv:2108.13264. The arXiv comment confirms NeurIPS 2021 and its
  Outstanding Paper award.
- **Use (core):** Protocol, interval estimates rather than point scores.
- **Method weaknesses:** not assessed (read scope: abstract).

**engstrom2020implementation** — Engstrom, L., Ilyas, A., Santurkar, S., Tsipras, D.,
Janoos, F., Rudolph, L., & Madry, A. (2020). Implementation matters in deep policy
gradients: A case study on PPO and TRPO. In *International Conference on Learning
Representations (ICLR 2020)*.
- **Verification:** arXiv:2005.12729; the arXiv comment confirms the ICLR 2020 version.
- **Relevance:** reward scaling and code-level details change PPO's results. This bears on
  F2.
- **Use (core):** Section 6 and Discussion.
- **Method weaknesses:** not assessed (read scope: abstract).

**andrychowicz2021matters** — Andrychowicz, M., et al. (2021). What matters for on-policy
deep actor-critic methods? A large-scale study. In *ICLR 2021*.
- **Verification:** arXiv:2006.05990 (titled "What Matters In On-Policy Reinforcement
  Learning?" on arXiv). Web search confirms the ICLR 2021 listing.
- **Relevance:** design choices in PPO, including separate actor and critic networks and
  initialization.
- **Use (core):** Protocol, to justify design choices.
- **Method weaknesses:** not assessed (read scope: abstract, re-read 2026-12-05). The
  abstract supports design choices strongly affecting on-policy results. It does not
  mention separate actor and critic networks, so the draft no longer cites it for them.

**karl2024negative** — Karl, F., Kemeter, M., Dax, G., & Sierak, P. (2024). Position:
Embracing negative results in machine learning. In *Proceedings of the 41st International
Conference on Machine Learning* (Vol. 235, pp. 23256–23265). PMLR.
- **Verification:** PMLR page (karl24a); arXiv:2406.03980. Phase 5a (2026-12-07): the PMLR
  page lists the second author as Malte Kemeter and gives the pages; arXiv has Lukas Malte Kemeter.
- **Type:** position paper.
- **Use (core):** Introduction or Discussion, why a negative result is worth publishing.
- **Method weaknesses:** not assessed (read scope: metadata).

**patterson2024empirical** — Patterson, A., Neumann, S., White, M., & White, A. (2024).
Empirical design in reinforcement learning. *Journal of Machine Learning Research*, 25.
- **Verification:** arXiv:2304.01315; the comment confirms JMLR 2024.
- **Use (core):** Protocol.
- **Method weaknesses:** not assessed (read scope: metadata).

**colas2018seeds** — Colas, C., Sigaud, O., & Oudeyer, P.-Y. (2018). How many random seeds?
Statistical power analysis in deep reinforcement learning experiments. arXiv:1806.08295.
- **Verification:** arXiv API.
- **Relevance:** the Stage 3 power analysis.
- **Use (reserve):** Appendix.
- **Method weaknesses:** not assessed (read scope: metadata).

**islam2017reproducibility** — Islam, R., Henderson, P., Gomrokchi, M., & Precup, D.
(2017). Reproducibility of benchmarked deep reinforcement learning tasks for continuous
control. ICML 2017 Reproducibility in ML Workshop. arXiv:1708.04133.
- **Verification:** arXiv API.
- **Use (reserve):** Protocol.
- **Method weaknesses:** not assessed (read scope: metadata).

**rajeswaran2017simplicity** — Rajeswaran, A., Lowrey, K., Todorov, E., & Kakade, S. (2017).
Towards generalization and simplicity in continuous control. In *Advances in Neural
Information Processing Systems 30 (NIPS 2017)*.
- **Verification:** arXiv:1703.02660; the comment confirms NIPS 2017.
- **Relevance:** simple policies match deep ones, so simple baselines matter.
- **Use (core):** Discussion.
- **Method weaknesses:** not assessed (read scope: abstract, arXiv:1703.02660, read 2026-12-05 for review round 1).
  The abstract supports linear and RBF policies competitive with neural networks on
  continuous-control benchmarks.

**mania2018random** — Mania, H., Guy, A., & Recht, B. (2018). Simple random search provides
a competitive approach to reinforcement learning. arXiv:1803.07055.
- **Verification:** arXiv API. Cited as the preprint, because the venue version was not
  checked.
- **Use (reserve):** Discussion.
- **Method weaknesses:** not assessed (read scope: metadata).

**dulacarnold2021challenges** — Dulac-Arnold, G., Levine, N., Mankowitz, D. J., Li, J.,
Paduraru, C., Gowal, S., & Hester, T. (2021). Challenges of real-world reinforcement
learning: Definitions, benchmarks and analysis. *Machine Learning*, 110(9), 2419–2468.
- **Verification:** Crossref, `10.1007/s10994-021-05961-4`.
- **Relevance:** action delays, safety constraints and multiple objectives, which are all
  present in our simulator.
- **Use (core):** Discussion, the hypotheses on why the rules win.
- **Method weaknesses:** not assessed (read scope: abstract of arXiv:2003.11881 v2, read 2026-12-05 for review round 1).
  That record is titled "An empirical investigation of the challenges of real-world
  reinforcement learning", with the same seven authors in the same order and no journal
  reference, so its match to the journal version rests on authors and topic. The abstract
  does not mention delays; the draft cites it only for formalizing real-world challenges.

**kapoor2023leakage** — Kapoor, S., & Narayanan, A. (2023). Leakage and the
reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.
- **Verification:** Crossref, `10.1016/j.patter.2023.100804`.
- **Relevance:** the leakage guard and the held-out suite run once.
- **Use (reserve):** Protocol.
- **Method weaknesses:** not assessed (read scope: metadata).

**booth2023perils** — Booth, S., Knox, W. B., Shah, J., Niekum, S., Stone, P., & Allievi,
A. (2023). The perils of trial-and-error reward design: Misdesign through overfitting and
invalid task specifications. *Proceedings of the AAAI Conference on Artificial
Intelligence*, 37(5), 5920–5929.
- **Verification:** Crossref, `10.1609/aaai.v37i5.25733` (6 authors).
- **Relevance:** why F2 was pre-registered rather than tuned by trial and error.
- **Use (core):** Section 6.
- **Method weaknesses:** not assessed (read scope: metadata).

**albanie2022prereg** — Albanie, S., Henriques, J. F., Bertinetto, L., Hernández-García,
A., Doughty, H., & Varol, G. (Eds.). (2022). *NeurIPS 2021 Workshop on Pre-registration in
Machine Learning*. Proceedings of Machine Learning Research, 181.
- **Verification:** PMLR v181 preface page.
- **Relevance:** pre-registration as an accepted publication model in ML.
- **Use (core):** Protocol.
- **Method weaknesses:** not applicable (proceedings volume; read scope: PMLR v181 preface
  page).

**dohare2024plasticity** — Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P.,
Mahmood, A. R., & Sutton, R. S. (2024). Loss of plasticity in deep continual learning.
*Nature*, 632(8026), 768–774.
- **Verification:** Crossref, `10.1038/s41586-024-07711-7`.
- **Relevance:** one possible reading of the late degradation (26 of 30 runs ended worse
  than their best checkpoint). A hypothesis only.
- **Use (reserve):** Section 6.
- **Method weaknesses:** not assessed (read scope: metadata).

**nikishin2022primacy** — Nikishin, E., Schwarzer, M., D'Oro, P., Bacon, P.-L., &
Courville, A. (2022). The primacy bias in deep reinforcement learning. In *Proceedings of
the 39th International Conference on Machine Learning* (Vol. 162, pp. 16828–16847). PMLR.
- **Verification:** arXiv:2205.07802; the comment confirms ICML 2022. Phase 5a
  (2026-12-07): volume and pages from the PMLR page (nikishin22a).
- **Use (reserve):** Section 6, as with Dohare et al.
- **Method weaknesses:** not assessed (read scope: metadata).

### D. Methods used

**schulman2017ppo** — Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O.
(2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- **Verification:** arXiv API.
- **Use (core):** Section 4.

**schulman2016gae** — Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P.
(2016). High-dimensional continuous control using generalized advantage estimation. In
*4th International Conference on Learning Representations (ICLR 2016)*.
- **Verification:** arXiv API, first posted 2015.
- **Note:** the arXiv record has no venue comment. Phase 5a (2026-12-07): a web search
  summary reports that a later arXiv version's PDF header reads "Published as a conference
  paper at ICLR 2016", so it is cited as the ICLR 2016 paper.
- **Use (core):** Section 4.

**brody2022gatv2** — Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph
attention networks? In *ICLR 2022*.
- **Verification:** arXiv:2105.14491; the comment confirms ICLR 2022.
- **Use (core):** Section 4.

**velickovic2018gat** — Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., &
Bengio, Y. (2018). Graph attention networks. In *ICLR 2018*.
- **Verification:** arXiv:1710.10903; the comment confirms ICLR 2018.
- **Use (reserve):** Section 4.

**cho2014gru** — Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F.,
Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN
encoder–decoder for statistical machine translation. In *Proceedings of EMNLP 2014*
(pp. 1724–1734).
- **Verification:** Crossref, `10.3115/v1/D14-1179`.
- **Use (core):** Section 4, the GRU in M4.

**kingma2015adam** — Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic
optimization. In *ICLR 2015*.
- **Verification:** arXiv:1412.6980; the comment confirms ICLR 2015.
- **Relevance:** the Stage 2 spec trains with Adam (7,200 updates per final run).
- **Use (core):** Section 4.

**holm1979** — Holm, S. (1979). A simple sequentially rejective multiple test procedure.
*Scandinavian Journal of Statistics*, 6(2), 65–70.
- **Verification:** web search; JSTOR 4615733; no DOI.
- **Use (core):** Section 4.

**efron1993bootstrap** — Efron, B., & Tibshirani, R. J. (1993). *An introduction to the
bootstrap*. Springer US / Chapman & Hall.
- **Verification:** Crossref, `10.1007/978-1-4899-4541-9`.
- **Relevance:** the percentile bootstrap intervals in Gate 2C and Stage 3.
- **Use (core):** Section 4.

**vanhasselt2016popart** — van Hasselt, H., Guez, A., Hessel, M., Mnih, V., & Silver, D.
(2016). Learning values across many orders of magnitude. In *Advances in Neural Information
Processing Systems 29 (NIPS 2016)*.
- **Verification:** arXiv:1602.07714; the comment confirms NIPS 2016.
- **Relevance:** adaptive value normalization; the untested option behind the drop in
  critic fit under F2.
- **Use (core):** Section 6 and Discussion.
- **Method weaknesses:** not assessed (read scope: abstract, arXiv:1602.07714, read 2026-12-05 for review round 1).

**alshiekh2018shielding** — Alshiekh, M., Bloem, R., Ehlers, R., Könighofer, B., Niekum,
S., & Topcu, U. (2018). Safe reinforcement learning via shielding. *Proceedings of the AAAI
Conference on Artificial Intelligence*, 32(1).
- **Verification:** Crossref, `10.1609/aaai.v32i1.11797`.
- **Relevance:** the shield concept behind the `ApprovedAction` shield.
- **Use (core):** Section 3.
- **Method weaknesses:** not assessed (read scope: abstract, arXiv:1708.08611, read 2026-12-05 for review round 1).

**huang2022masking** — Huang, S., & Ontañón, S. (2022). A closer look at invalid action
masking in policy gradient algorithms. *The International FLAIRS Conference Proceedings*,
35.
- **Verification:** Crossref, `10.32473/flairs.v35i.130584`; arXiv:2006.14171.
- **Relevance:** logit masking, as in F1.
- **Use (core):** Section 6.
- **Method weaknesses:** not assessed (read scope: abstract, arXiv:2006.14171, read 2026-12-05 for review round 1).

**katsikopoulos2003delays** — Katsikopoulos, K. V., & Engelbrecht, S. E. (2003). Markov
decision processes with delays and asynchronous cost collection. *IEEE Transactions on
Automatic Control*, 48(4), 568–574.
- **Verification:** Crossref, `10.1109/TAC.2003.809799`.
- **Relevance:** the 20 s boot delay as an action delay; the credit-assignment hypothesis.
- **Use (core):** Discussion.
- **Method weaknesses:** not assessed (read scope: metadata; Crossref has no abstract, checked 2026-12-05). The draft
  cites it only as a formal treatment of MDPs with delays, which the title states.

**johannink2019residual** — Johannink, T., et al. (2019). Residual reinforcement learning
for robot control. In *2019 International Conference on Robotics and Automation (ICRA)*
(pp. 6023–6029).
- **Verification:** Crossref, `10.1109/ICRA.2019.8794127`.
- **Use (core):** Conclusion, residual RL on top of a rule as the next step.
- **Method weaknesses:** not assessed (read scope: abstract, arXiv:1812.03201, read 2026-12-05 for review round 1).

**silver2018residual** — Silver, T., Allen, K., Tenenbaum, J., & Kaelbling, L. (2018).
Residual policy learning. arXiv:1812.06298.
- **Verification:** arXiv API.
- **Use (reserve):** Conclusion.

**ross2011dagger** — Ross, S., Gordon, G., & Bagnell, D. (2011). A reduction of imitation
learning and structured prediction to no-regret online learning. In *AISTATS 2011* (PMLR
15, pp. 627–635).
- **Verification:** PMLR page metadata; arXiv:1011.0686 (same title and authors).
- **Use (core):** Sections 2 and 7, the DAgger algorithm.
- **Method weaknesses:** not assessed (read scope: abstract, PMLR and arXiv, read 2026-12-16).

**tuli2023cilp** — Tuli, S., Casale, G., & Jennings, N. R. (2023). CILP: Co-simulation-based
imitation learner for dynamic resource provisioning in cloud computing environments. *IEEE
Transactions on Network and Service Management*, 20(4), 4448–4460.
- **Verification:** Crossref, `10.1109/TNSM.2023.3268250`; arXiv:2302.05630.
- **Relevance:** the closest method to Section 7. The teacher is a co-simulator used as an
  oracle (§IV-C). It provisions virtual machines, not service replicas.
- **Use (core):** Section 2.
- **Method weaknesses:** not assessed (read scope: abstract and the passages of the arXiv
  version on imitation and training, read 2026-12-16).

**hakimzadeh2021imita** — Hakimzadeh, K., Nicholson, P. K., Lugones, D., & Payberah, A. H.
(2021). IMITA: Imitation learning for generalizing cloud orchestration. In *CCGrid 2021*
(pp. 237–246).
- **Verification:** Crossref, `10.1109/CCGrid51090.2021.00033`. Crossref runs the affiliation
  marks into three surnames ("Hakimzadehy"); the spelling here is from the authors' PDF.
- **Relevance:** scaling decisions for Cassandra learned from an expert, compared with
  threshold policies.
- **Use (core):** Section 2.
- **Method weaknesses:** not assessed (read scope: abstract, authors' PDF, read 2026-12-16).

**bai2024drpc** — Bai, H., Xu, M., Ye, K., Buyya, R., & Xu, C. (2024). DRPC: Distributed
reinforcement learning approach for scalable resource provisioning in container-based
clusters. *IEEE Transactions on Services Computing*, 17(6), 3473–3484.
- **Verification:** Crossref, `10.1109/TSC.2024.3433388`; arXiv:2407.10169.
- **Relevance:** distributed student networks copy a central TD3 teacher (§IV-B, §IV-C).
- **Use (core):** Section 2.
- **Method weaknesses:** not assessed (read scope: abstract and §IV of the arXiv version, read
  2026-12-16).

**arlitt1998worldcup** — Arlitt, M., & Jin, T. (1998). 1998 World Cup web site access logs [Data
set]. Internet Traffic Archive.
- **Verification:** the archive's page, https://ita.ee.lbl.gov/html/contrib/WorldCup.html, read
  2026-12-17. It gives this reference for publications.
- **Use (core):** Section 8, one of the two recordings. Free for non-commercial use, notice kept.
- **Method weaknesses:** one web site, 1998, one-second timestamps (read scope: the archive's page).

**shahrad2020serverless** — Shahrad, M., Fonseca, R., Goiri, Í., Chaudhry, G., Batum, P., Cooke, J.,
Laureano, E., Tresness, C., Russinovich, M., & Bianchini, R. (2020). Serverless in the wild:
Characterizing and optimizing the serverless workload at a large cloud provider. In *USENIX ATC 20*
(pp. 205–218).
- **Verification:** metadata of the USENIX page, read 2026-12-17.
- **Use (core):** Section 8, the source of the Azure Functions 2019 recording (CC BY 4.0).
- **Method weaknesses:** calls are counted per minute (read scope: the dataset's documentation and the
  USENIX page, not the paper's full text).

**towers2024gymnasium** — Towers, M., et al. (2024). Gymnasium: A standard interface for
reinforcement learning environments. arXiv:2407.17032.
- **Verification:** arXiv API. The comment says it was accepted at NeurIPS Datasets and
  Benchmarks 2025.
- **Use (core):** Section 3 and the artefact statement.

**paszke2019pytorch** — Paszke, A., et al. (2019). PyTorch: An imperative style,
high-performance deep learning library. In *NeurIPS 2019*.
- **Verification:** arXiv:1912.01703; the comment confirms NeurIPS 2019.
- **Use (core):** Reproducibility appendix.

**harris2020numpy** — Harris, C. R., et al. (2020). Array programming with NumPy.
*Nature*, 585(7825), 357–362.
- **Verification:** Crossref, `10.1038/s41586-020-2649-2`.
- **Use (core):** Reproducibility appendix.

Section D entries are method citations, so per-source method weaknesses are not assessed
(read scope: metadata).

## Literature matrix

**Themes:**

- **T1:** rule-based or model-based autoscaling.
- **T2:** learned autoscaling (ML or RL).
- **T3:** graph or topology-aware policies.
- **T4:** rule versus learned evidence, or baseline strength.
- **T5:** rigour, reproducibility or negative results.
- **T6:** a method this project uses.

"main" marks a source's primary theme; "x" marks a secondary one.

**Method:**

- **Exp:** experimental or computational.
- **Sys:** systems prototype.
- **Rev:** review or survey.
- **Pos:** position paper.
- **Doc:** documentation.
- **Meth:** method paper.
- **Stat:** statistics.

**Quality** describes the peer-review status of the venue only; it is not a reading of the
paper.

| Source | T1 | T2 | T3 | T4 | T5 | T6 | Method | Quality |
|---|---|---|---|---|---|---|---|---|
| kubernetes2026hpa | main | | | | | x | Doc | Primary doc |
| burns2016borg | main | | | | | | Pos | Practitioner |
| loridobotran2014review | main | x | | | | | Rev | Journal |
| qu2018autoscaling | main | x | | | | | Rev | Journal |
| gias2019atom | main | | x | | | | Sys | Conference |
| rzadca2020autopilot | main | x | | | | | Sys | Conference |
| delimitrou2014quasar | x | main | | | | | Sys | Conference |
| gan2019deathstarbench | x | | x | | | | Sys | Conference |
| xu2025survey | main | x | x | | | | Rev | Preprint |
| zhang2026rlscale | x | x | | main | x | | Exp | Preprint |
| qiu2020firm | | main | x | x | | | Sys | Conference |
| zhang2021sinan | | main | x | | | | Sys | Conference |
| gan2019seer | | main | x | | | | Sys | Conference |
| park2021graf | | x | main | | | | Sys | Conference |
| park2024graf | | x | main | | | | Sys | Journal |
| nguyen2022graphphpa | | x | main | x | | | Sys | Conference |
| meng2023deepscaler | | x | main | | | | Sys | Conference |
| fang2026hgraphscale | | x | main | | | | Sys | Journal |
| tong2023gma | | x | main | | | | Sys | Conference |
| wang2022deepscaling | | main | x | | | | Sys | Conference |
| luo2022prediction | | main | | | | | Sys | Conference |
| yu2019microscaler | | main | | | | | Sys | Conference |
| rossi2019rl | | main | | x | | | Exp | Conference |
| khaleq2021intelligent | | main | | | | | Exp | Journal |
| santos2023gymhpa | | main | x | x | | | Exp | Conference |
| qiu2023aware | | main | | | | | Sys | Conference |
| wang2024autothrottle | x | main | | x | | | Sys | Conference |
| sachidananda2024erlang | x | main | | | | | Sys | Conference |
| baarzi2021showar | main | x | | | | | Sys | Conference |
| nunes2024msra | main | | | x | | | Exp | Conference (DOI pending) |
| gari2021survey | | main | | | | | Rev | Journal |
| mao2016deeprm | | main | | | | | Exp | Workshop |
| mao2019decima | | x | main | | | | Sys | Conference |
| henderson2018matters | | | | | main | | Exp | Conference |
| agarwal2021precipice | | | | | main | | Exp | Conference |
| engstrom2020implementation | | | | | main | x | Exp | Conference |
| andrychowicz2021matters | | | | | main | x | Exp | Conference |
| karl2024negative | | | | | main | | Pos | Conference |
| patterson2024empirical | | | | | main | | Pos | Journal |
| colas2018seeds | | | | | main | | Stat | Preprint |
| islam2017reproducibility | | | | | main | | Exp | Workshop |
| rajeswaran2017simplicity | | | | x | main | | Exp | Conference |
| mania2018random | | | | x | main | | Exp | Preprint |
| dulacarnold2021challenges | | | | x | main | | Rev | Journal |
| kapoor2023leakage | | | | | main | | Rev | Journal |
| booth2023perils | | | | | main | x | Exp | Conference |
| albanie2022prereg | | | | | main | | Pos | Workshop proceedings |
| dohare2024plasticity | | | | | x | main | Exp | Journal |
| nikishin2022primacy | | | | | x | main | Exp | Conference |
| schulman2017ppo | | | | | | main | Meth | Preprint |
| schulman2016gae | | | | | | main | Meth | Preprint |
| brody2022gatv2 | | | x | | | main | Meth | Conference |
| velickovic2018gat | | | x | | | main | Meth | Conference |
| cho2014gru | | | | | | main | Meth | Conference |
| kingma2015adam | | | | | | main | Meth | Conference |
| holm1979 | | | | | x | main | Stat | Journal |
| efron1993bootstrap | | | | | x | main | Stat | Book |
| vanhasselt2016popart | | | | | | main | Meth | Conference |
| alshiekh2018shielding | | | | | | main | Meth | Conference |
| huang2022masking | | | | | | main | Meth | Conference |
| katsikopoulos2003delays | | | | | | main | Meth | Journal |
| johannink2019residual | | x | | | | main | Meth | Conference |
| silver2018residual | | | | | | main | Meth | Preprint |
| towers2024gymnasium | | | | | | main | Meth | Preprint (accepted) |
| paszke2019pytorch | | | | | | main | Meth | Conference |
| harris2020numpy | | | | | | main | Meth | Journal |

## Identified gaps

These gaps are bounded by the searches above, not by a systematic review.

1. **Multi-service scaling under a calibrated comparison.** The one study that compares
   deep RL with a calibrated rule studies a single service. Its authors list
   multi-service and cluster-level scaling as open work (Zhang et al., 2026, §5
   Limitations). The graph-based autoscalers are motivated by the call graph (GRAF,
   DeepScaler, HGraphScale), but I did not read their evaluation sections. The paper
   should therefore make no claim about how they chose baselines.
2. **Where the extra cost comes from.** Zhang et al. (2026, §4.1) report that RL agents
   held more replicas on average. In the searches above I found no decomposition showing
   that learned autoscalers' extra cost is resources at an unchanged SLO and failure cost,
   which is our C2. The over-provisioning query returned papers that *claim* RL reduces
   waste, mostly against default rules or in grey literature.
3. **Fixes with a stopping rule fixed in advance.** Pre-registration exists in ML
   (Albanie et al., 2022), and negative results are argued for (Karl et al., 2024). In
   these searches I found no autoscaling study that pre-registered training fixes with an
   exit rule, which is our C3.
4. **How strong the baselines are varies, and it matters.** Some systems papers tune their
   rule baselines (Autothrottle, §5.1 and Appendix F). Others describe the baseline as
   default (gym-hpa, abstract). FIRM's read sections do not say. This set does not support
   a claim about what is *usual*.

### Proposed gap sentence

This is a proposal for you to accept or edit. It replaces the placeholder in `PLAN.md`:

> Zhang et al. (2026) found that a calibrated threshold rule cost less than every deep-RL
> algorithm that met their cut-off for SLO violations, when scaling a single service, and
> left multi-service scaling open. That is
> the setting graph-based autoscalers are built for, since scaling one service changes the
> load on the services it calls. We ask whether simple rules still win there, against PPO
> policies that see the call graph, and if so why, using a protocol fixed before the data.

It makes no claim about what other papers usually do. Each fact in it is checked against
the text that was read.

## Recommended sources by paper section

| Section | Core sources |
|---|---|
| 1 Introduction | mao2016deeprm, zhang2026rlscale, park2021graf, fang2026hgraphscale, karl2024negative, kubernetes2026hpa |
| 2 Related work | loridobotran2014review, xu2025survey, gari2021survey, qiu2020firm, zhang2021sinan, rossi2019rl, santos2023gymhpa, wang2024autothrottle, qiu2023aware, meng2023deepscaler, mao2019decima, zhang2026rlscale, henderson2018matters, agarwal2021precipice, rajeswaran2017simplicity |
| 3 The simulated mesh | kubernetes2026hpa, alshiekh2018shielding, towers2024gymnasium, gan2019deathstarbench (as the contrast) |
| 4 Protocol | schulman2017ppo, schulman2016gae, brody2022gatv2, cho2014gru, kingma2015adam, andrychowicz2021matters, holm1979, efron1993bootstrap, albanie2022prereg, patterson2024empirical |
| 5 Results I | zhang2026rlscale (agreement on replica counts) |
| 6 Results II | huang2022masking, engstrom2020implementation, booth2023perils, vanhasselt2016popart |
| 7 Discussion | dulacarnold2021challenges, katsikopoulos2003delays, rajeswaran2017simplicity, wang2024autothrottle, zhang2026rlscale, gan2019deathstarbench |
| 8 Conclusion | johannink2019residual, qiu2023aware |
| Appendix | colas2018seeds, paszke2019pytorch, harris2020numpy |

That is about 40 distinct sources, which a 0.6-page related-work section cannot carry. The
draft phase will keep only those a sentence needs.

## Verification summary

| Check | Result |
|---|---|
| DOIs resolved in Crossref with matching title and authors | 38 of 38 cited, after one correction (ATOM) |
| arXiv IDs resolved in the arXiv API with matching title and authors | 31 of 31 looked up; 28 named in this report |
| Author lists in this report compared with the Crossref or arXiv record | all match |
| Checked on publisher pages or by web search | FIRM, AWARE and Autothrottle (USENIX); Karl et al. and PMLR 181 (PMLR); Holm (1979, JSTOR); the Kubernetes documentation |
| Retraction or correction notices (advisory) | none found |
| Venues taken from arXiv comments only | Brody et al. 2022, Veličković et al. 2018, Kingma & Ba 2015, van Hasselt et al. 2016, Rajeswaran et al. 2017, Nikishin et al. 2022, Engstrom et al. 2020, Paszke et al. 2019, Agarwal et al. 2021, Patterson et al. 2024, Towers et al. (NeurIPS D&B 2025), Nunes et al. (SEAMS 2024), Islam et al. (ICML 2017 workshop) |
| Still to check at the formatting stage | the GAE venue and the SEAMS DOI for MS-RA |

Every source in this report was checked by its identifier on 2026-12-05. None is cited
from memory.
