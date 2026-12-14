# Revision log, round 1

Revised 2026-12-05 after `REVIEW_ROUND1.md`, on your instruction "Fix all but S2".

| Version | File | SHA-256 |
|---|---|---|
| Before | `paper/review/DRAFT_R0.md` | `084216b6…eb870` |
| After | `paper/DRAFT.md` | `0796edafdb100f52bf5189b831ee76675c8a47dc6b809b2be2e6d26d9111f2e8` |
| Read-scope records | `paper/LITERATURE.md` | `8880d34b88c63116700efb52dd3597cdb215e723659023722b2f316034fd42bb` |

No result value changed, apart from the CONST-QUOTA comparison sentence. No file under
`rl/`, `rl3/`, `sim/`, `tests/`, `tools/`, `docs/` or `results/` changed.

| Item | Where | Change |
|---|---|---|
| M1 | §1 ¶5; §5 heading | "cost more than every baseline" became "scored worse than every baseline". C1 keeps "costs more than every rule" |
| M2 | C2; §1 ¶5; §5 pods ¶; §5 CONST-QUOTA ¶; §7 H1; §8 | The service-quality claims now give numbers. Learned SLO + failure cost is within 2% of the rules' (at most 1.7% below, 0.7% above), with no test. CONST-QUOTA is 0.4% and 0.9% below the rules. Resource cost "accounts for most or all of the gap" |
| M3 | §5 D_msg ¶ | Both consequences SPEC_03 requires: the actor heads see no other service, and only 35,269 of 52,933 parameters learn |
| M4 | §4 statistics; §5 ¶1; §7 new "Trace coverage" threat; Limitations | The intervals reflect seed variance on fixed traces, not variation across workloads |
| M5 | §6 drift ¶; F1 bullet; §7 H2 | The drift has two asymmetries, the floor and the scale-down cooldown, which the diagnostic did not separate. F1 removes neither |
| M6 | §2; §4; §7 H3; §7 Lessons; LITERATURE.md | See "M6 in detail" below |
| M7 | Title; C3; §4 last ¶; Limitations | See "M7 in detail" below |
| M8 | §1 ¶3; §2 Zhang ¶ | "Untuned baselines" was dropped, leaving five differences. The decomposition is now "per-term, with pod-seconds, on held-out traces". "HPA-style rule at a 70% CPU target" is used in both places; Zhang et al. is noted as a preprint with five seeds (S3) |
| m1 | §6 | Seeds 13001 and 13002 |
| m2 | §6; App. B | "Gate 3B" became "the screening", and "primary pair" became "lead arm". GAMMA-1 is defined |
| m3 | §3 Workloads | Three further families are named as generalization-only |
| m4 | Figure 3 caption | Each point is a mean over the seven canonical episodes |
| m5 | §1 ¶4 | All six models are trained on ten seeds each |
| m6 | §1 ¶5 | "On the validation traces" |
| m7 | Ethics; Data availability | See "m7 in detail" below |
| m8 | CRediT | Software and writing (original draft) are assigned to the author, with AI assistance disclosed |
| m9 | §4 | S, S_gen and S_val are defined together |
| m10 | Header notes | 44 distinct keys |
| S1 | §1, §2, §4, §7 | Trimmed and rebalanced. The total is 4,602 words against 4,490 (+2%). §7 is now −4%; §2–4 remain 13–19% long |
| S3 | §1 ¶3; §2 | Zhang et al. (2026) is described as a preprint |
| S4 | Table 1 caption | Pointer to the designer-knowledge threat |
| S2 | — | Not done, as you chose |

## M6 in detail

**Abstracts read.** The arXiv abstracts read on 2026-12-05 were saved in the scratchpad
only, not in the repository. Each was checked against the sentence that cites it:

| Key | arXiv ID |
|---|---|
| henderson2018matters | 1709.06560 |
| rajeswaran2017simplicity | 1703.02660 |
| mao2019decima | 1810.01963 |
| dulacarnold2021challenges | 2003.11881 |
| andrychowicz2021matters | 2006.05990 |
| huang2022masking | 2006.14171 |
| vanhasselt2016popart | 1602.07714 |
| johannink2019residual | 1812.03201 |
| alshiekh2018shielding | 1708.08611 |

Crossref has no abstract for loridobotran2014review, zhang2021sinan or
katsikopoulos2003delays. Their sentences were narrowed to what each title states.

**Sentences changed:**
- Henderson et al.: "run-to-run variance".
- Rajeswaran et al.: "linear and RBF policies were competitive … on continuous-control
  benchmarks".
- Decima: "RL over job dependency graphs" that "beat hand-tuned heuristics".
- Dulac-Arnold et al.: "formalize challenges that real-world systems pose for RL".
- Katsikopoulos and Engelbrecht: "treat MDPs with delays formally".
- Lorido-Botran et al.: a review of cloud autoscaling; the taxonomy is no longer cited.
- Sinan: "learned models for QoS-aware resource management".
- Andrychowicz et al.: moved from §4 to §2, for "implementation choices strongly affect
  on-policy results".

**LITERATURE.md:** read scopes recorded for those 13 entries, plus albanie2022prereg.

## M7 in detail

- **Title:** now ends "… Under a Protocol Fixed in Advance".
- **C3:** now "a repair attempt with rules fixed in advance".
- **§4:** states what GitHub's push record shows. It makes no claim that the repository
  was public at the time:
  - SPEC_03 1.0.0 was pushed 2026-11-27 15:30 UTC. It already fixed the tuning grid, the
    selection rule and the Holm family (checked at `f1c0f52`).
  - Gate 2B tuning started after that.
  - SPEC_03 1.0.4–1.0.5 and the test-open commit `4f9aa4f` were first pushed 2026-12-03
    11:22 UTC, about nine minutes after the held-out run ended (11:14 UTC).
  - The Stage 3 specification has not yet been pushed.

## m7 in detail

- **Machine:** one Apple M2 computer (8 GB), CPU only, one thread per run, as recorded in
  the Gate 2C campaign log and the Gate 3A report.
- **Storage:** "about 2.2 GB" was measured. `gate2c/` is 1.7 GB and `stage3/` is 488 MB,
  and the text now names what those folders hold.

## Round 2 fixes

Applied 2026-12-05 after `REVIEW_ROUND2.md`, on your instruction "Fix them". Before:
`paper/review/DRAFT_R1.md` (`0796edaf…f2e8`). After: `paper/DRAFT.md` (`751276862b10d9cfa86d52f4a7e4986b15de92b6ecdd2a9b04ceb22e66a9c8bf`).
No result value changed. Prose total 4,602 → 4,630 words (+3% against 4,490).

| Item | Where | Change |
|---|---|---|
| N1 | §7 H3 | A scale-up is paid for at once (resource cost is charged immediately); its effect on latency and failures arrives four or more steps later |
| N2 | §7 H2 | F1 removed the +2 bias but left both asymmetries, matching the §6 F1 bullet |
| N3 | §5 ¶2 | The dominant trace is named as the constant-load trace |
| N4 | Figure 3 caption | Panel contents now match `make_figures.py` |
| N5 | §4 | S without a subscript means the canonical suite, except in §3 and §7, where it means the score in general |
| S5 | §4 | "about nine minutes" |
| S6 | Header notes | Long line rewrapped; round 2 note and word counts updated |

## After the stage-3 push (2026-12-07)

`stage-3` was first pushed 2026-12-07 08:26:37 UTC (GitHub activity record, head
`8dbba42`). §4 now says the Stage 3 specification reached GitHub only with its results, so
only its commit times date it before those runs. The header note was updated to match.
Draft SHA-256: `f2e609f5ad9e195048ae2e0201862bc73f65c502a2b6b75250ff1cb346fc157d`.
