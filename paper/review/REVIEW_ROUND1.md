# Review round 1, step 6b: the review

- **Draft reviewed:** `paper/DRAFT.md`, SHA-256
  `084216b699e119afde3bacfd9e6fa3ebd60867c7c06b4d022c1d46a6bbceb870`. The hash was checked
  again before this review.
- **Criteria:** fixed first in `paper/review/ROUND1_PRECOMMITMENT.md`, under the ARS
  `evaluator_full` contract. The block and warn wording below quotes that file.
- **Sources checked:**
  - `results/gate2c/GATE2C_RESULTS_REPORT.md`
  - `results/stage3/gate3a/GATE3A_REPORT.md`
  - `results/stage3/gate3b/GATE3B_REPORT.md`
  - `paper/analysis/STAGE3_PODSECONDS.md` and the replay log
  - `docs/SPEC_01_SIMULATOR.md`, `docs/SPEC_03_RL_TRAINING.md` and `docs/SPEC_04_STAGE3.md`
  - `paper/figures/make_figures.py` and `paper/figures/README.md`
  - `paper/LITERATURE.md`
- **Not revised:** the draft was left unchanged. Revision is a separate step, and you
  choose what goes into it.

## Dimension Scores

| Dimension | Score | Trigger matched (from 6a) | Where |
|---|---|---|---|
| D1 originality | **warn** | "contribution overstated relative to nearest prior work" | §2: "untuned baselines" listed as a difference from Zhang et al., whose rule also uses the default 70% target (issue M8) |
| D2 methodological_rigor (mandatory) | **warn** | "a material confound or reporting gap is undisclosed" | §5 D_msg: one of the two consequences SPEC_03 requires with every D_msg result is missing (M3). §4–5: the intervals cover seeds, not traces, and the draft never says so (M4) |
| D3 evidence_sufficiency | **warn** | "a claim exceeds its evidence" and "a citation is used beyond what was read" | §5 CONST-QUOTA "no better than the rules'" is false; "no measurable service quality" was not tested (M2). §6 drift cause (M5). Eight citations go beyond their recorded read scope (M6) |
| D4 argument_coherence | **warn** | "a gap or inconsistency between sections" | §1 and §5 say every model "cost more than every baseline", while §5 and §7 say the models beat `static` on raw cost (M1). The title says "Pre-Registered", while §4 says "internal only" (M7) |
| D5 writing_quality | **warn** | "terminology or notation is inconsistent" | "cost" means both C and S. "Primary pair" and "primary family" differ. "Gate" and "GAMMA-1" are never defined. Seeds are written as "13,001" (m1–m3, m9) |

No dimension blocks:
- **D2:** the design can support the main claim, as scoped.
- **D3:** every main claim has evidence.
- **D4:** the conclusion does not contradict the results.
- **D5:** the text can be interpreted.

## Failure Condition Checks

| ID | Condition | Triggered? | Reason |
|---|---|---|---|
| F1 | mandatory dimension blocks | no | D2 is warn, not block |
| F2 | mandatory dimension warns | **yes** | D2 warns (M3, M4) → request_revision, severity 70 |
| F3 | high-priority dimension blocks | no | D1, D3 and D4 warn; none blocks |
| F6 | normal-priority dimension blocks | no | D5 warns |
| F4 | high or normal dimension warns, with no mandatory block or warn | no | it does not apply, because the mandatory D2 warns |
| F5 | round 2 with a mandatory block still present | no | this is round 1 |
| F0 | all mandatory dimensions pass and nothing blocks | no | D2 does not pass |

The highest-severity condition triggered is F2.

## Review Body

### 1. Reviewer Summary

| Item | Value |
|---|---|
| Title | Do Graph-Based PPO Autoscalers Beat Simple Rules? A Pre-Registered Negative Result |
| Round | 1 of at most 2 |
| Verdict | **Major Revision** |
| calibration_status | NOT_CALIBRATED |

**Why Major and not Minor.** The issues touch the wording of the two central claims, C1
and C2, and a protocol-required disclosure. Each one can be repaired. None needs a new
training run or held-out evaluation: every required fix is a text change. Two optional
items would need a new descriptive analysis of existing result files (S2) or more reading
(M6, option a).

### 2. Initial Impression

**Strong:** the protocol and the evidence.
- The protocol is fixed in advance and stated.
- The held-out evaluation ran once (5,350 episodes, no rerun).
- The cost decomposition makes the negative result checkable.
- The pod-seconds pattern holds across Stage 2 and Stage 3.

**Weak:** the prose sometimes claims more than the numbers.
- "Cost more than every baseline" holds only under the score.
- "No measurable service quality" was not tested.
- CONST-QUOTA's SLO + failure cost is in fact slightly *lower* than the rules'.
- The D_msg paragraph omits a reading limit that the protocol requires.

### 3. Criterion-Bound Dimension Judgements

| Dimension | Criterion source | Judgement | Evidence | Rationale / uncertainty | Decision bearing? |
|---|---|---|---|---|---|
| Originality | 6a D1 | PARTLY_MEETS | §1 C1–C5; §2 ¶ on Zhang et al.; LITERATURE.md zhang2026rlscale | The mesh with a fixed bottleneck, the topology-aware models, 20× the budget with 10 seeds, and fixes with an exit rule fixed in advance are real differences. "Untuned baselines" is not one (M8). The novelty claim is correctly bounded by the searches. Medium uncertainty: only Zhang et al. was read in depth. | Yes (warn) |
| Methodological rigor | 6a D2 | PARTLY_MEETS | §4; §5 D_msg ¶; SPEC_03 §1.10 item 1; GATE2C report line 67 | Held-out evaluation run once, Holm over a fixed family, intervals, the baseline asymmetry stated: strong. Two reporting gaps (M3, M4). Low uncertainty: both are checkable against the spec. | Yes (F2) |
| Evidence sufficiency | 6a D3 | PARTLY_MEETS | Table 1; §5 CONST-QUOTA ¶; §6 drift ¶; SPEC_01 §29; LITERATURE.md read scopes | Every number checked traces to a source (list in §6 below). One factual misstatement and some overreach in wording (M2, M5). Citation use beyond read scope (M6). | Yes (warn) |
| Argument coherence | 6a D4 | PARTLY_MEETS | §1 ¶5, §5 heading vs §5 ¶2, §7 "The score"; title vs §4 last ¶ | The thesis, results and conclusion agree in substance, and the hypotheses are marked as untested. Two inconsistencies between sections (M1, M7). | Yes (warn) |
| Writing quality | 6a D5 | MEETS with minor issues | §6 "primary pair", "Gate 3B", "seed 13,001"; Appendix B "GAMMA-1" | Clear, checkable prose. A few undefined internal terms and one overloaded term ("cost"). Sections 1–2 run long and §7 short. | Yes (warn), low weight |

### 4. Strengths

1. **A protocol fixed before the data, held to.** §4 "What was fixed in advance" and §6
   "Stage 3 therefore stopped after screening, as the protocol required". The sealed
   suite stayed unspent, and §6 labels all Stage 3 results exploratory.
2. **Held-out evaluation run once, with the analysis pinned.** §4: a commit pinned every
   checkpoint's hash and the analysis code. The suite ran once, 5,350 episodes. This
   matches GATE2C report lines 9 and 44.
3. **Stated asymmetry against the authors' hypothesis.** §1 ¶4 and §7 "Untuned baselines":
   the comparison favours RL, and the rules still win.
4. **The cost decomposition.** §5 "The extra cost is pods" and Figure 3 explain *why* the
   score is worse, and they make the result checkable by readers.
5. **Consistency across stages.** Stage 3 F0 reproduces Stage 2 (§6). The pod-seconds
   replay first reproduced every recorded S_val and per-trace cost exactly
   (STAGE3_PODSECONDS.md "Checks").
6. **Honest scope.** §1 ¶5, §7 "Scope" and §8 bound the claim to PPO, this simulator and
   these baselines.
7. **Novelty bounded by the searches run.** §2, last ¶.
8. **The D_rec caveats sit next to the result.** §5: the fusion-order and width confound,
   and the TRUNC-BOOT interval that crosses zero.

### 5. Issues by Severity

#### 5.1 Critical

None.

#### 5.2 Major

**M1. The headline says "cost more"; it is only true under the score.**
- **Section:** §1 ¶5, the §5 first heading, and C1.
- **Issue:** "Every learned model cost more than every baseline." Under raw total cost the
  learned models beat `static`. §5 ¶2 and §7 "The score" say so.
- **Evidence:** Table 1: total cost 1,728.9–1,763.1 against `static`'s 1,885.1.
- **Suggested fix:** Write "scored worse than every baseline (higher S)" in §1 and in the
  §5 heading. Keep C1's "costs more than every rule", which holds under both measures.
- **Effort:** Quick.

**M2. Service-quality claims exceed the numbers, and one is false.**
- **Section:** §5 CONST-QUOTA ¶, §5 "extra pods" ¶, C2 and §7 hypothesis 1.
- **Issue:**
  - "Its SLO + failure cost of 1,566.9 is no better than the rules'" is false. 1,566.9 is
    *below* both rules' 1,573.0 and 1,580.6, by 0.4–0.9%.
  - "No measurable service quality" (C2 and §5) was not tested.
  - "Extra upstream pods did not lower SLO + failure cost" (§7) is likewise too strong.
  - "That accounts for the whole gap in total cost" fails for M2 against the threshold
    rule.
- **Evidence:**
  - Table 1: CONST-QUOTA 1,566.9; M3 1,553.9, 1.2% below the threshold rule's 1,573.0.
  - Table 1: M2 − threshold total gap 84.0, of which resource cost is 75.7.
  - §6: the Stage 3 median is 1% below `sim_hpa`.
- **Suggested fix:** "At most about 1% lower SLO + failure cost, for 42–77% more
  pod-seconds (not tested)." Change C2 to "buy little measurable service quality", and
  "accounts for the whole gap" to "accounts for most or all of the gap". The argument
  survives intact.
- **Effort:** Quick.

**M3. D_msg is missing a reading limit that the protocol requires.**
- **Section:** §5, D_msg ¶.
- **Issue:** SPEC_03 (H-graph) requires two consequences with every D_msg result:
  - (i) M3-self-loop's actor heads lose all inter-node information, so D_msg measures the
    mechanism and the information it carries together;
  - (ii) 17,664 parameters cannot learn.

  The draft reports only (ii). It also calls D_msg "cleaner", which reads as unconfounded.
- **Evidence:** SPEC_03 lines 308–315 and 1198–1201; the GATE2C report, line 67.
- **Suggested fix:** Replace "D_msg is cleaner" with both consequences:
  - only the edge mask differs;
  - the self-loop model loses inter-node information;
  - 35,269 of its 52,933 parameters learn.

  Then note that the model with less information and fewer learning parameters cost
  *less*.
- **Effort:** Quick.

**M4. The intervals cover seed variance only, and the draft does not say so.**
- **Section:** §4 "Held-out test and statistics", and §5 ¶1.
- **Issue:** The 95% intervals are over 10 training seeds on one fixed set of 7 canonical
  traces. They say nothing about variation across workloads, and one trace carries about
  75% of the M4 − `sim_hpa` gap. A reader can take "all 18 intervals lie above zero" as a
  claim about workloads in general.
- **Evidence:** §4; §5 ¶2 (75% and 14%); RL-38 (statistics on the canonical suite only).
- **Suggested fix:** Add one sentence in §4 and one in §5: "The intervals reflect seed
  variance on these seven traces, not variation across workloads." Optionally, add the
  per-trace descriptive counts of S2.
- **Effort:** Quick for the text; Moderate with S2.

**M5. The drift explanation names one cause; the simulator has two.**
- **Section:** §6, the drift ¶, and §7 hypothesis 2.
- **Issue:** "A replica count cannot fall below its floor, so a random walk drifts upward."
  The simulator also blocks every scale-down for six control steps after an approved
  scale-up (stated in §3). Under a uniform policy that asymmetry pushes upward too. D1 did
  not separate the two. Gate 3A's reading names only the floor, so the draft repeats an
  untested attribution.
- **Evidence:** SPEC_01 §29 items 1 and 4; §3 "Dynamics"; GATE3A report lines 164–167.
- **Suggested fix:** "Two asymmetries push the walk upward: the replica floor, and the
  cooldown that blocks scale-downs after each scale-up. D1 did not separate them." This
  also explains why F1, which removes only +2, did not stop the drift.
- **Effort:** Quick.

**M6. Eight citations go beyond their recorded read scope.**
- **Section:** §2, §4, §7.
- **Issue:** Each of these sentences states content that the recorded read scope does not
  cover:

  | Key | Read scope | Content claimed in the draft |
  |---|---|---|
  | henderson2018matters | metadata | seed variance and implementation details change conclusions |
  | rajeswaran2017simplicity | metadata | simple policies match deep ones (cited twice) |
  | mao2019decima | metadata | GNN policies trained with policy gradients |
  | dulacarnold2021challenges | metadata | action delays as a known difficulty |
  | loridobotran2014review | metadata | the five-way taxonomy |
  | zhang2021sinan | metadata | "QoS models of the microservice graph" |
  | katsikopoulos2003delays | no scope recorded | delays as a difficulty for RL |
  | andrychowicz2021matters | abstract | the separate actor and critic networks, which the abstract does not support |

  Five more entries record no read scope at all: albanie2022prereg, huang2022masking,
  vanhasselt2016popart, johannink2019residual and alshiekh2018shielding.
- **Evidence:** `paper/LITERATURE.md`, each entry's "read scope" line.
- **Suggested fix:** For each key, either:
  - (a) read the abstract or the relevant section and record the scope;
  - (b) narrow the sentence to what the title supports; or
  - (c) attest your own reading with `/ars-mark-read`.

  For Andrychowicz et al., cite the section that recommends separate networks, or drop the
  citation from that sentence.
- **Effort:** Moderate.

**M7. "Pre-Registered" in the title against "internal only" in §4.**
- **Section:** the title, C3 and §4, last ¶.
- **Issue:** In ML, "pre-registered" usually means a registered report or an external,
  dated deposit. §4 correctly says the pre-registration was internal only. Two further
  limits:
  - git commit dates are set by the committer;
  - the Stage 3 commits are on a branch that has not been pushed, so no third party can
    yet check that SPEC_04 came before the screening.
- **Evidence:** §4 last ¶; the repository state (branch `stage-3` exists only locally).
- **Suggested fix:**
  - Use the title fallback already in the author notes: "… Under a Protocol Fixed in
    Advance".
  - Rename C3 "a repair attempt with rules fixed in advance".
  - In §4, state what outside evidence exists for each stage, for example push dates on
    the hosting service if they predate the runs. Say plainly where there is none.
- **Effort:** Quick for the text. Pushing is your decision.

**M8. One of the "six differences" from Zhang et al. is not a difference.**
- **Section:** §2, the Zhang ¶, and §1 ¶3.
- **Issue:**
  - "Untuned baselines": Zhang et al.'s rule uses the common 70% target with no search per
    workload (LITERATURE.md, reader-inferred), and `sim_hpa` uses the same 0.70 target.
  - "A cost decomposition" is a difference of degree only: Zhang et al. also report
    replicas and violations separately.
  - §1 calls their rule "a calibrated threshold rule", while §2 calls it "an HPA-style
    rule".
- **Evidence:** LITERATURE.md zhang2026rlscale (key findings, method weaknesses); §3
  `sim_hpa` target 0.70.
- **Suggested fix:**
  - Drop "untuned baselines", which leaves five differences.
  - Say "a per-term cost decomposition with pod-seconds on held-out traces".
  - Use "an HPA-style rule at a 70% CPU target" in both places.
- **Effort:** Quick.

#### 5.3 Minor

| # | Section | Issue | Evidence | Suggested fix | Effort |
|---|---|---|---|---|---|
| m1 | §6 | Seeds are written "13,001" and "13,002", like quantities | §6, two places | "seed 13001" | Quick |
| m2 | §6, App. B | "Gate 3B" and "GAMMA-1" are never defined. "Primary pair" (§6) is easy to confuse with the "primary family" (§4) | §4, §6 | Say "the screening"; define GAMMA-1 (γ = 1 runs) in App. B; rename to "the chosen model and arm" | Quick |
| m3 | §3 | Lists seven generator families, while §4 mentions three unseen families | §3 "Workloads", §4 | Add "Three more families appear only in the generalization suite" | Quick |
| m4 | Fig. 3 caption | "Per canonical episode" reads as one point per episode. Each point is one seed's mean over the 7 episodes | `make_figures.py`; figures README line 17 | "Each point is one seed's mean over the seven canonical episodes" | Quick |
| m5 | §1 ¶4 | "We tuned five of them, trained each on ten seeds": "each" is ambiguous, since all six trained on 10 seeds | RL-34 | "and trained all six on ten seeds each" | Quick |
| m6 | §1 ¶5 | "28 of the 30 Stage 3 policies…" doesn't say these are validation traces, which were also used for selection | §6 | Add "on the validation traces" | Quick |
| m7 | Statements | "One laptop CPU": the reports record an Apple M2 (8 GB), CPU only, one thread, not a laptop. "About 2.2 GB" of checkpoints is not traced: the Gate 2C README gives 1.6 GB for the final runs | GATE3A report line 143; `results/gate2c/README.md` line 45 | "One Apple M2 machine (8 GB), CPU only, one thread"; measure the archive size | Quick |
| m8 | CRediT | Software and original drafting are assigned to no person. Many venues want every role held by a responsible human, with AI help disclosed separately | Statements | Your call: assign both to yourself, "with AI assistance (see AI-use statement)" | Quick |
| m9 | §4 | S_gen is defined only in the Table 1 caption | Table 1 | Define S, S_val and S_gen together in §4 | Quick |
| m10 | Header notes | The notes say 45 keys; the draft cites 44 distinct keys | `grep ref:` count | Correct the note | Quick |

#### 5.4 Suggestions

| # | Section | Suggestion | Rationale | Effort |
|---|---|---|---|---|
| S1 | §1, §2, §7 | Rebalance: §1 +17%, §2 +17%, §7 −16%. Shorten the contribution bullets and the related-work list; use the space in §7 for M4 and M5 | Page budget; §7 carries the interpretation | Moderate |
| S2 | Appendix A | A descriptive per-trace table: on how many of the 7 canonical and 18 generalization traces each model's seed-mean cost is above each rule's. It reads existing held-out result files, with no new episodes. **This is a new analysis, so it needs your OK** | Answers "is this one trace?" directly (M4) | Moderate |
| S3 | §1, §2 | Say in the text that Zhang et al. (2026) is a preprint | The positioning rests on it, and it is not peer-reviewed as far as checked | Quick |
| S4 | §5 | Put a one-line pointer to "Designer knowledge" next to Table 1 | Brings the disclosure next to the result it affects | Quick |

### 6. Cross-Section Checks

| Check | Status | Notes |
|---|---|---|
| Title matches content | Fail | "Pre-Registered" conflicts with §4 (M7). "Graph-Based" is fine: the question is about graph policies, and the MLPs are controls |
| Abstract | Fail | Placeholder; written in Phase 5b after revision (expected) |
| Intro and conclusion align | Pass | Same thesis and the same scope sentence. The "cost more" wording is fixed under M1 |
| Research question answered | Pass | "Do rules still win": yes, with evidence. "Why": the cost decomposition plus three hypotheses labelled untested |
| Tables and figures referenced | Pass | Tables 1–2 and Figures 1–4 are each cited in the text |
| Citation format | Pass (draft stage) | Author-year with hidden keys; all 44 keys exist in LITERATURE.md. The reference list comes in Phase 5a. Read-scope issues are under M6 |
| Word count | Pass | 4,349 against about 4,490 (−3%); the imbalance between sections is under S1 |
| Numbers traced to sources | Pass | See the list below. The only numeric problem is the CONST-QUOTA comparison (M2) |

**Numbers checked in this review:**
- Table 2 against STAGE3_PODSECONDS.md, every cell.
- M4's two intervals (GATE2C report, line 99).
- D_msg and D_rec: means, intervals, Holm p, and 9 of 10 seeds (GATE2C report, lines 11–14 and 55–56).
- 5,350 episodes, no rerun (lines 9, 44 and 228).
- The 64 against 48 widths (SPEC_03 line 321).
- 17,664 of 52,933 parameters (SPEC_03 line 215).
- D1: 105 of 105 episodes, medians 7 and 16 (GATE3A report, lines 157–158).
- D2: 57.9 to 4,527.6, a 78-fold spread (GATE3A report, line 185).
- F3's iteration-0 checkpoint scores exactly 0 (GATE3A report, line 356).
- Trace sequences identical across runs for each seed (GATE3B report, line 130).
- Critic fit: 0.18–0.20, 0.28–0.30, 0.445, and F1 unchanged (GATE3B report, lines 25–27 and 310–321).
- Late degradation: 26, 4 and 2 M4 runs (GATE3B report, lines 183 and 362).
- Exit threshold and the arm means (GATE3B report, lines 202–207).
- Power analysis: 0.06, N 15, 0.851 (GATE3B report, line 24).
- The percentages in the text: 42–77%, 82–100%, 66% and 1%, recomputed from the tables.

Table 1 was checked cell by cell during drafting and was not re-checked in full here.

### 7. Revision Instructions

This is a Major Revision. Issues are listed by priority. All of them are edits to the
existing text. **None needs new training or held-out evaluation.**

1. **Rewrite (sentence level), in the order the paper is read:**
   - M7: the title, C3 and §4 last ¶;
   - M1: §1 ¶5, the §5 heading and C1;
   - M8: §1 ¶3 and the §2 Zhang ¶;
   - M2: C2, the two §5 paragraphs and §7 hypothesis 1;
   - M3: the §5 D_msg ¶;
   - M4: §4 statistics and §5 ¶1;
   - M5: the §6 drift ¶ and §7 hypothesis 2.
2. **Citations (M6):** resolve each of the eight keys by option (a), (b) or (c). Then
   record read scopes for the five entries that have none.
3. **Minor items m1–m10.**
4. **Then rebalance length (S1)**, and rerun the word count by section.
5. **Optional, with your OK:** S2, the per-trace table. S3 and S4 are quick.
6. **Unchanged:** every number and table value except the CONST-QUOTA comparison
   sentence.

**Round 2** re-checks only the revised passages, against the same 6a criteria.

### 8. Reviewer Confidence

**Medium.**

What raises it:
- Every quantitative claim was checked against a named result file or spec line.
- The criteria were fixed before the re-read.

What lowers it:
- **A self-review.** The same model drafted the paper and wrote this review, in one
  session, so the review is not independent. It shares the draft's blind spots, and it
  cannot be paper-blind in the protocol's sense.
- **The literature checks rely on LITERATURE.md.** No new reading was done for this review.
- **No outside reader.** No domain expert has read the draft.

**Recommendation:** treat this round as an internal consistency and evidence check. Before
submission, get an independent review from the ARS `academic-paper-reviewer` stage run in
a fresh session, or better, from a human reader in systems or RL.

## Evaluator Decision

request_revision

criteria_binding_unavailable
