# Review round 2: re-review of the revised passages

- **Draft reviewed:** `paper/DRAFT.md`, SHA-256
  `0796edafdb100f52bf5189b831ee76675c8a47dc6b809b2be2e6d26d9111f2e8`.
- **Inputs:**
  - the round 1 report, `REVIEW_ROUND1.md`;
  - the revision log, `REVISION_LOG_R1.md`;
  - a word-level diff against `DRAFT_R0.md` (SHA-256 `084216b6…eb870`).
- **Criteria:** the round 1 pre-commitment, `ROUND1_PRECOMMITMENT.md`, unchanged. The
  block and warn wording below quotes it.
- **Scope:** as the protocol sets it for round 2:
  - Were the Critical and Major items addressed?
  - Did the revision introduce new problems?
  - Do the judgements now support a different verdict?

  Unrevised passages were not re-reviewed.
- **Not revised:** the draft was left unchanged.

## Dimension Scores

| Dimension | Round 1 | Round 2 | Trigger matched (from 6a) | Where |
|---|---|---|---|---|
| D1 originality | warn | **pass** | — | M8 resolved: the five differences from Zhang et al. are real ones |
| D2 methodological_rigor (mandatory) | warn | **pass** | — | M3, M4 and M7 resolved. The protocol's timing is now stated against an outside record (§4) |
| D3 evidence_sufficiency | warn | **warn** | "a claim exceeds its evidence" | New: §7 hypothesis 3 says a decision's cost "arrives several steps after it", which contradicts the cost definition (N1) |
| D4 argument_coherence | warn | **warn** | "a gap or inconsistency between sections" | New: §7 hypothesis 2 says F1 removed "one of the asymmetries", where §6 names two that F1 does not touch (N2) |
| D5 writing_quality | warn | **warn** | "terminology or notation is inconsistent" | New: S is defined generically in §3 and as the canonical score in §4 (N5). Also §5's unnamed trace (N3) and the Figure 3 caption (N4) |

Nothing blocks.

## Failure Condition Checks

| ID | Condition | Triggered? | Reason |
|---|---|---|---|
| F1 | mandatory dimension blocks | no | D2 passes |
| F2 | mandatory dimension warns | no | D2 passes |
| F3 | high-priority dimension blocks | no | D1 passes; D3 and D4 warn |
| F6 | normal-priority dimension blocks | no | D5 warns |
| F4 | high or normal dimension warns, with no mandatory block or warn | **yes** | D3, D4 and D5 warn, and D2 passes → accept_with_dissent_note, severity 50 |
| F5 | round 2 with a mandatory block still present | no | D2 passes |
| F0 | all mandatory dimensions pass and nothing blocks | yes | outranked by F4 (severity 50 against 10) |

The highest-severity condition triggered is F4.

## Review Body

### 1. Reviewer Summary

| Item | Value |
|---|---|
| Title | Do Graph-Based PPO Autoscalers Beat Simple Rules? A Negative Result Under a Protocol Fixed in Advance |
| Round | 2 of 2 |
| Verdict | **Minor Revision** |
| calibration_status | NOT_CALIBRATED |

**Why Minor.** All eight round 1 Major items are genuinely resolved. What remains are four
problems the revision introduced and one notation point. Each is a single sentence or a
caption, outside the core claims, and quick to fix. Only one (N1) is a factual error, and
it sits in a hypothesis the paper labels untested.

### 2. Initial Impression

The revision did what round 1 asked, and did it in substance, not just in wording:
- the headline now says "scored worse";
- the service-quality claims carry their numbers;
- D_msg has both of its required limits;
- §4 now separates what git shows from what GitHub's push record shows.

The new text has four small errors of its own. The most important is in §7: it says a
scaling decision's cost arrives late. In this simulator the cost is paid at once, and the
*effect* on latency and failures arrives late.

### 3. Criterion-Bound Dimension Judgements

| Dimension | Criterion source | Judgement | Evidence | Rationale / uncertainty | Decision bearing? |
|---|---|---|---|---|---|
| Originality | 6a D1 | MEETS | §2 Zhang ¶ (five differences); C1–C5; LITERATURE.md zhang2026rlscale | Each listed difference is delivered by the results. Low uncertainty | No |
| Methodological rigor | 6a D2 | MEETS | §4 statistics and timing ¶; §5 D_msg ¶; SPEC_03 lines 308–315 and 418–420; GitHub push record | Required disclosures are now next to their results. Timing claims checked against the push record (below). Low uncertainty | No |
| Evidence sufficiency | 6a D3 | PARTLY_MEETS | §7 hypothesis 3; SPEC_01 §31.3 and §29 | Every revised number checks out (below). One new sentence misstates when cost is charged (N1). Low uncertainty | Yes (warn) |
| Argument coherence | 6a D4 | PARTLY_MEETS | §6 drift ¶ vs §7 hypothesis 2 | One new inconsistency between sections about what F1 removed (N2) | Yes (warn) |
| Writing quality | 6a D5 | MEETS with minor issues | §3 Score vs §4; §5 ¶2; Figure 3 caption against `make_figures.py` | Notation and a caption need one edit each | Yes (warn), low weight |

### 4. Strengths of the revision

1. **The timing paragraph** (§4) is unusually candid. It cites what the push record shows
   for each stage, including the commit pushed nine minutes after the held-out run and
   the unpushed Stage 3 spec. It makes no claim about the repository's visibility.
2. **The D_msg paragraph** (§5) now reads the result correctly: the model with less
   information and fewer learning parameters did better.
3. **Citation sentences** were narrowed to what was read. Read scopes are now recorded
   (LITERATURE.md, 13 entries). Decima's sentence now concedes that RL beat hand-tuned
   heuristics there, which is honest framing.
4. **The drift paragraph** (§6) names both asymmetries and says the diagnostic did not
   separate them. The F1 bullet now explains why F1 could not stop the drift.

### 5. Round 1 items: resolution check

| Item | Resolved? | Verified against |
|---|---|---|
| M1 | Yes | §1 ¶5 and the §5 heading say "scored worse". C1's "costs more than every rule" holds on raw cost: 1,728.9–1,763.1 against 1,679.1–1,684.8 (Table 1) |
| M2 | Yes | Recomputed from Table 1: learned SLO + failure cost is at most 1.69% below and 0.65% above a rule ("within 2%"); CONST-QUOTA is 0.39% and 0.87% below; for M2 against the threshold rule, resource cost is 75.7 of the 84.0 gap ("most or all") |
| M3 | Yes | SPEC_03 lines 308–315; lines 418–420 (each self-loop actor head sees one node and cannot compute quota headroom); line 215 (35,269 learn) |
| M4 | Yes | §4, §5 ¶1, §7 "Trace coverage", Limitations |
| M5 | Yes in §6 | SPEC_01 §29: cooldown set to 6 after an approved scale-up, scale-down blocked while it is above 0. §7 hypothesis 2 introduced N2 |
| M6 | Yes | Each narrowed sentence matches the arXiv abstract read 2026-12-05, or the title where Crossref has no abstract. Andrychowicz et al. is now cited only for what the abstract states |
| M7 | Yes | See the timing check below |
| M8 | Yes | §1 ¶3 and §2 use the same rule description. "Untuned baselines" is gone |
| m1–m10 | Yes | m4 is partly resolved (N4). m7: the machine records in the Gate 2A, Gate 2B and Gate 2C campaign logs and the Gate 3A report all name an Apple M2. The 2.2 GB is 1.7 GB + 488 MB, measured |
| S1, S3, S4 | Yes | Words: 4,602 (+2%); §7 −4% |

**Timing check (M7).** These points come from GitHub's activity record for the
repository, read 2026-12-05:
- `f1c0f52` (SPEC_03 1.0.0) was pushed 2026-11-27 15:30:43 UTC. It contains the tuning
  grid (line 282), the selection rule (line 742) and the Holm family (line 307).
- The Gate 2B tuning launcher was committed 2026-11-29 19:31 UTC, after that push.
- No push to `stage-2-rl` between 2026-11-29 14:28 UTC and 2026-12-03 11:22:54 UTC.
- `f648251`, `91f5f06` and `4f9aa4f` are first contained in `8404789`, which was pushed
  at 11:22:54 UTC.
- The held-out run ended at 11:14:14 UTC, so the gap is 8 min 40 s.

### 6. New issues introduced by the revision

#### 6.1 Critical

None.

#### 6.2 Major

**N1. §7, hypothesis 3: the cost is not delayed; the effect is.**
- **Issue:** "So the cost of a decision arrives several steps after it." In this simulator
  a scale-up is charged at once. The resource term counts ready, pending and terminating
  pods, and the scaling term counts the approved change in the same step. What arrives
  later is the scale-up's *effect* on latency and failures, 20 s or more later. For a
  scale-down, the risk of SLO and failure penalties also arrives later.
- **Evidence:** SPEC_01 §31.3 (resource term = ready + pending + terminating, over 28);
  §3 "Cost"; §3 "Dynamics" (20 s boot).
- **Suggested fix:** "So a scale-up is paid for at once, while its effect on latency and
  failures arrives four or more steps later." This also sharpens the link to hypothesis 2.
- **Effort:** Quick.

#### 6.3 Minor

| # | Section | Issue | Evidence | Suggested fix | Effort |
|---|---|---|---|---|---|
| N2 | §7 H2 | "F1 removed only one of the asymmetries behind that drift; the floor and the cooldown remained." §6 names exactly two asymmetries, the floor and the cooldown, and F1 touches neither. It removed the +2 bias, which §6 treats separately | §6 drift ¶ and F1 bullet | "…and F1 removed the +2 bias but neither asymmetry, the floor or the cooldown." | Quick |
| N3 | §5 ¶2 | "One trace dominates the gap. On that trace…": the trace is no longer named. The round 0 text said "the constant-load trace" | Diff, §5 ¶2 | "…and one trace, at constant load, dominates the gap." | Quick |
| N4 | Fig. 3 caption | Panel (a) also shows each model's mean and `static`. Panel (b) also shows the two rules and CONST-QUOTA, not only the model means | `make_figures.py` lines 130–195 | "(a) Every seed and each model's mean, the three baselines and CONST-QUOTA; (b) zoom on the model means, the two scaling rules and CONST-QUOTA." | Quick |
| N5 | §3, §4 | S is defined generically in §3 (any set of traces) and as the canonical-suite score in §4. §5 ¶2 and §7 use it generically | §3 "Score"; §4 "We write S for…" | In §4: "Without a subscript, S means the canonical suite; Sections 3 and 7 use it for any set of traces." Or give §3's formula without naming it | Quick |

#### 6.4 Suggestions

| # | Section | Suggestion | Effort |
|---|---|---|---|
| S5 | §4 | "Nine minutes" rounds 8 min 40 s; "about nine minutes" is exact | Quick |
| S6 | Header notes | One note line is over 140 characters; rewrap | Quick |

### 7. Cross-Section Checks (revised passages)

| Check | Status | Notes |
|---|---|---|
| Title matches content | Pass | "Under a Protocol Fixed in Advance" matches §4 |
| Abstract | Fail (expected) | Placeholder; Phase 5b |
| Intro and conclusion align | Pass | "Scored worse" in §1 and §5; "within 2%" in §1, C2 and §8 |
| Research question answered | Pass | Unchanged |
| Tables and figures referenced | Pass | The Figure 3 caption is incomplete (N4) |
| Citation format | Pass (draft stage) | 44 keys, all in LITERATURE.md, with read scopes recorded where needed |
| Word count | Pass | 4,602 against 4,490 (+2%) |
| Numbers traced to sources | Pass | Every new number was recomputed (section 5 above) |

### 8. Revision Instructions

This is a Minor Revision. Fix N1 to N5: five sentence-level edits, about 15 minutes in
all. No result, table or claim changes. Round 2 is the protocol's last review round. Once
the edits are made, check them against this report by diff; no third round is needed.
Then:
- the abstract (Phase 5b);
- the formatted references (Phase 5a).

If you decide not to make an edit, record it under Limitations as an acknowledged issue.

### 9. Reviewer Confidence

**Medium**, for the same reason as round 1. The same model wrote, revised and reviewed the
draft in one session, so the review is not independent.

What raises it this round:
- every revised passage was checked against a word diff;
- the new numbers were recomputed;
- the timing claims were checked against GitHub's push record.

What it does not cover: unrevised passages were not re-reviewed. The recommendation from
round 1 stands: before submission, get an independent review, ideally from a human reader
in systems or RL.

## Evaluator Decision

accept_with_dissent_note

criteria_binding_unavailable

**Dissent note (F4):** D3, D4 and D5 still warn, because of N1 to N5. None touches a main
claim or the mandatory dimension.
