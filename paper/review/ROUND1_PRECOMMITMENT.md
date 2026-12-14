# Review round 1, step 6a: criteria fixed before the review

Written 2026-12-05 17:14 +0300, before the draft was re-read as a reviewer. The draft under
review is `paper/DRAFT.md`, SHA-256
`084216b699e119afde3bacfd9e6fa3ebd60867c7c06b4d022c1d46a6bbceb870`. The contract is the
ARS `evaluator_full` contract (D1–D5, F0–F6).

**Independence limit.** The same model wrote the draft and this review, in one session. So
this step cannot be paper-blind in the protocol's sense. It still fixes the criteria and
triggers before the re-read, so the scores can be checked against them. The external
review stage (`academic-paper-reviewer`, or a human reader) is the independent check.

## Contract Paraphrase

### D1: originality
The paper must add something that its nearest prior work, Zhang et al. (2026), does not
already show. It must state that difference precisely. A negative result counts as a
contribution if the setting, the scale or the diagnosis is new. Restating "rules beat RL"
does not count.

### D2: methodological_rigor (mandatory)
The design must be able to answer the question asked. That means a fair comparison, a
protocol fixed before the data, a held-out evaluation, uncertainty reported, and every
confound and limitation disclosed. A reader must be able to reproduce the work.

### D3: evidence_sufficiency (high)
Every number must trace to a result file or report. Every cited claim must stay within
what was read of the source (often metadata or abstract only). No result may be
selectively reported. A search-bounded novelty claim is judged by its stated search, not
by a missing citation.

### D4: argument_coherence (high)
The question, method, findings and conclusion must line up. The thesis in the
introduction must match what the results show. No section may contradict another, and the
discussion must not claim more than the results support.

### D5: writing_quality (normal)
Terms, names and notation must stay consistent: model names, the score, the baselines.
Tables and figures must be referenced and readable. The prose must be precise enough to
check.

## Scoring Plan

### D1: originality
- dimension_id: D1
- what_to_look_for: the contribution list and related work name concrete differences from Zhang et al. (2026) that the results actually deliver.
- what_triggers_block: contribution restates prior work with no new setting, scale or diagnosis.
- what_triggers_warn: contribution overstated relative to nearest prior work, or a difference claimed that the results do not deliver.

### D2: methodological_rigor
- dimension_id: D2
- what_to_look_for: a protocol fixed in advance, held-out evaluation run once, intervals, the baseline asymmetry stated, and confounds disclosed next to the results they affect.
- what_triggers_block: design cannot support the main claim.
- what_triggers_warn: a material confound or reporting gap is undisclosed or disclosed only far from the result it affects.

### D3: evidence_sufficiency
- dimension_id: D3
- what_to_look_for: every number traceable to a result file, and every citation used within what was read of the source.
- what_triggers_block: a main claim lacks evidence.
- what_triggers_warn: a claim exceeds its evidence, or a citation is used beyond what was read.

### D4: argument_coherence
- dimension_id: D4
- what_to_look_for: the thesis, the results and the conclusion state the same scoped finding, and the hypotheses are labelled as untested.
- what_triggers_block: conclusion contradicts results.
- what_triggers_warn: a gap or inconsistency between sections.

### D5: writing_quality
- dimension_id: D5
- what_to_look_for: consistent names for models, baselines, suites and scores, with every table and figure referenced.
- what_triggers_block: text cannot be interpreted.
- what_triggers_warn: terminology or notation is inconsistent.

criteria_binding_unavailable

[PRE-COMMITMENT-ACKNOWLEDGED]
