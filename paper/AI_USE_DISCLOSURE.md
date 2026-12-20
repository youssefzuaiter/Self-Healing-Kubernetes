# AI-use disclosure for ICLR 2027 (a workshop)

**Status: confirmed by the author on 2026-12-14** ("Yes, it's accurate"), covering the
paper statement, the CRediT roles and the form version below.

**Addition confirmed by the author on 2026-12-16** ("Yes, it's accurate"). Section 7 of the
paper (the imitation follow-up) is new, so the paper statement gained two claims:

1. Claude Code proposed the follow-up in Section 7 and its judging rules.
2. The follow-up had no specification. The author approved the planner study, the two
   training rounds and the fine-tuning before each one ran. Source: the author's replies in
   the session, "Yes, run it", "Yes, build the pilot", "Yes, fine-tune" and "Yes, retrain",
   15 and 16 December. Claude Code added the comparison with the ten PPO networks while
   drafting, without asking first.

The form version below names the follow-up too.

**EuroMLSys 2027 version, confirmed by the author on 2026-12-16** ("Yes, it's accurate"). The
author chose EuroMLSys 2027 over an ICLR workshop that day. The short paragraph under
"Acknowledgments and AI use" in `euromlsys2027/main.tex` is confirmed as written. Appendix A
there repeats the paper statement; only its section numbers differ. The 2027 call was not out
yet, so check its AI rule, and ACM's, before submitting.

**Addition of 2026-12-17, confirmed by the author on 2026-12-18** ("Yes, it's accurate"). The author
was shown points 1 to 3. Section 8 of the paper (the test on real traffic) is new, so the statement
in `DRAFT.md`, its copy in `euromlsys2027/main.tex` and the form version below changed:

1. Claude Code proposed the test, its plan, its pass rule and its two recordings, and wrote the code
   that turns the recordings into traffic.
2. The paper now uses two external datasets, so the sentence that said it has none is gone. No AI
   tool made them.
3. The author approved the plan, with its training runs and downloads, before any of them ran, and
   merged the plan and the lock before scoring. Source: the author's reply "Approve and publish" and
   pull requests 12 and 13, all on 17 December.
4. The short paragraph in the EuroMLSys version now also names the test on real traffic, which is
   point 1 in fewer words.

**Second addition of 2026-12-18, confirmed by the author the same day** ("Yes, it's accurate"). The
author was shown points 1 and 2. Section 8 now ends with a note on a second planner that was stopped at
its first check. The statement in `DRAFT.md`, its copy in
`euromlsys2027/main.tex`, the short paragraph there and the form version below gained two claims:

1. Claude Code proposed the second planner, its plan and its stopping rule.
2. The author approved and merged that plan before any of it ran. Source: the author's replies
   "Approve and publish" and "I merged it", and pull request 15, all on 18 December.

The short paragraph in the EuroMLSys version now also names the second planner, which is point 1 in
fewer words.

**Addition of 2026-12-20, confirmed by the author the same day** ("Yes, it's accurate"). The author was
shown points 1 and 2 and the changed passages. Section 8 now also reports a second attempt, which
stopped after nine trial networks. The statement in `DRAFT.md`, its copy in `euromlsys2027/main.tex`,
the short paragraph there and the form version below now speak of two attempts at a repair, where they
named only the second planner. This adds two claims:

1. Claude Code proposed the second attempt, its plan and its stopping rule.
2. The author approved and merged that plan before any of it ran. Source: the author's replies
   "Approve and publish" and "I merged it", and pull request 16, all on 19 December.

**Archive of trained networks, confirmed by the author on 2026-12-20** ("Yes, it's accurate"). The
README and the Zenodo description of the archive (`archive/`) carry one line: "The author used
generative AI tools for most of this work. Claude Code (Anthropic) wrote the code and this
description." The paper's own statement did not change.

Written 2026-12-14 with ARS disclosure mode, venue track (`--venue=ICLR`). The paper's own
statement is in `DRAFT.md`, under Statements. This file records where each fact comes
from, gives the shorter form version, and says where each one goes.

## Policy and decision

- **ICLR 2027 AI Policy for Authors**, https://iclr.cc/Conferences/2027/AIPolicyForAuthors,
  read 2026-12-10. Disclosure goes in two places: a section of the paper, which does not
  count toward the page limit, and the submission form. The required tasks include
  developing models or frameworks, proposing hypotheses, designing experiments,
  implementing methods, generating synthetic data and interpreting results. The authors
  are responsible for any falsehood, plagiarism or misrepresentation an LLM produces.
- **ICLR 2027 Workshop Guidance**, https://iclr.cc/Conferences/2027/WorkshopGuidelines.
  Workshops are recommended to follow the ICLR policy but may set their own. **The Tiny
  Papers track does not permit AI-generated content, so this paper cannot go there.**
  Re-check the chosen workshop's own call for papers.
- **Decision: disclosure required.** AI tools did research tasks and wrote the text.

## Where each fact comes from

| Fact | Value | Source |
|---|---|---|
| Tools | Gemini (Google), ChatGPT (OpenAI), Claude Code (Anthropic). No versions are given; ICLR does not require them. | Author, 2026-12-14; session record |
| Gemini and ChatGPT tasks | The research idea and designs behind SPEC_01–03 and the long prompts of 6–28 Nov, plus the "independent audit" critiques | Author: "it was a mix of the best ideas that i got from gemini and chatgpt"; "i just made the ai fight with each other about who got the best idea" |
| Claude Code tasks | Specs, all code and tests, Stage 3 proposals and reports, the imitation follow-up, the test on real traffic, the two attempts at a repair, literature and citations, figures, simulated review, the whole manuscript | Session record and git history (34 of 41 commits on main carry a Claude co-author line) |
| Author's own checking | None by hand | Author, 2026-12-14: "nothing" |
| Full responsibility | Accepted | Author, 2026-12-14: "yes i do but i just supervised" |
| AI listed as an author | No | Author line |

## Use inventory

| Category | Status | Tool and use |
|---|---|---|
| Research design (models, hypotheses, experiments) | USED | Gemini and ChatGPT: idea and designs. Claude Code: specs, Stage 3 design, the follow-up, the test on real traffic, the two attempts at a repair, Section 9 explanations |
| Implementation and synthetic data | USED | Claude Code: simulator, shield, workload generators, training and analysis code |
| Analysis and interpretation | USED | Claude Code: statistics, stage reports, interpretation |
| Research assistance | USED | Claude Code: literature search, summaries, research gap |
| Citation checking and formatting | USED | Claude Code: Crossref, arXiv API, publisher records; APA and BibTeX |
| Drafting, revision and editing | USED | Claude Code: whole manuscript, title, abstract, structure |
| Figures | USED | Claude Code: all four figures, from the result files |
| Simulated peer review | USED | Claude Code (ARS reviewer): two rounds on the draft |
| External datasets | USED, not made by AI | Two public recordings in Section 8. Claude Code chose them, and wrote the code that fetches and scales them |
| Theory or proofs, translation | NOT USED | The paper has none of these |

## Submission-form version

For the OpenReview field (plain text):

> Gemini (Google) and ChatGPT (OpenAI) proposed and critiqued the research idea and the
> designs of the simulator, workloads, baselines and Stage 2 training protocol; the author
> had the tools critique one another and chose among their proposals. Claude Code
> (Anthropic) wrote the specifications and all code and tests, proposed the Stage 3 fixes
> and exit rule, the imitation follow-up with its judging rules, the test on two public
> traffic recordings with its plan and pass rule, and two attempts at a repair with their plans and
> stopping rules, interpreted the results, searched the
> literature and checked every citation, made the figures, ran simulated reviews, and drafted
> the whole paper. The author approved each stage on the basis of automated tests,
> cross-review between the AI tools and a script that recomputes the reported numbers, and did not re-check results
> or text by hand. No AI tool is an author. The author takes full responsibility for the
> content.

## Placement

1. **Paper:** the "AI-use statement" paragraph under Statements, after the main text. ICLR
   says this section does not count toward the page limit.
2. **Submission form:** the version above, if the venue's form has an AI-use field.
3. **Workshop:** if the chosen workshop sets its own policy, follow it and re-check both.

## If you check things yourself

Two passages describe what the author did. If you read the whole paper and check the
★ rows in `NUMBERS_TO_CHECK.md` yourself, they can change:

- AI-use statement: "The author approved stages on the basis of these checks and did not
  re-check results or text by hand." becomes "The author read the full manuscript and
  checked the main results against the result files."
- CRediT: add validation and writing (review and editing) to the author's roles.

Change them only after you have done it.
