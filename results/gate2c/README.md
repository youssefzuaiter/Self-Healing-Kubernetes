# Gate 2C results

The findings of Gate 2C: the 105 final runs, the held-out evaluation and its analysis. Every
file here is a byte-identical copy of a file written outside the repository, as the Stage 2
code requires (`require_outside_repo`). The SHA-256 values below are the ones the reports
cite.

**Stage 2 is exploratory** (SPEC_03 Section 5.3). No result here is confirmatory, and no
statement asserts that one model beats another. Start with the
[results report](GATE2C_RESULTS_REPORT.md).

## Files

| File | What it is | SHA-256 |
|---|---|---|
| [`GATE2C_RESULTS_REPORT.md`](GATE2C_RESULTS_REPORT.md) | Held-out evaluation and analysis: primary family, claims 3 and 4, descriptive tables, `CONST-QUOTA`, wall time, incidents | `097b6405d3790d439274a3dd6cfb22b0327676d802aebb908d92ac2c4cb720a9` |
| [`gate2c_results_contrasts.svg`](gate2c_results_contrasts.svg) | Per-seed differences and 95% t-intervals, claims 1 to 3 | `fe2877b091d2258a3eba976a0d4d8c742286b7bfb25e45f7149d46c3ecec69df` |
| [`gate2c_results_claim4.svg`](gate2c_results_claim4.svg) | Per-seed differences and 95% t-intervals, claim 4 | `fb16616580fcd42ec3e29042549350d305535309476ae2f271f800e0e1103412` |
| [`GATE2C_PHASE3_REPORT.md`](GATE2C_PHASE3_REPORT.md) | The 105 final runs: status, selection, validation `CONST-QUOTA`, shutdown reruns, wall time | `c201d13bb09d2f254fac2fab40a1523609100a178805d290b03db1b944f46430` |
| `heldout_results.json` | Output of `python -B -m rl.heldout run`: 5,350 episode rows with their metrics, and the held-out `CONST-QUOTA` entries | `a4973ec5e1de60fcdef594265bbf75c6f6576d9c25849f7e5409fcf89b27b59f` |
| `gate2c_analysis.json` | Output of `python -B -m rl.analysis` on `heldout_results.json` | `c287eed00a15cc766f38b0133274a00a3e0b09c11897f1bbc0f21c65ffc5ef36` |
| `heldout_ledger.jsonl` | Every held-out evaluation of the campaign: one entry, no rerun | `5ef435527a2e0e8304ffa5e0aea44a2df89cf622e2f67abf7969cda3f8b0e500` |
| `gate2c_selection.json` | Each run's selected and last finite checkpoint, with SHA-256 and validation scores | `dc52af54ecf0db97f820f40ee715349bd3a694a7410ff51c8fc74f8421880f4b` |
| `gate2c_const_quota_validation.json` | `CONST-QUOTA` (RL-33) on the validation suite, every final checkpoint | `649a99911c4159f80cf24b124903027e4a1edc8175974a359719b1ba74492ea4` |
| `campaign_log.jsonl` | The final-run launcher's event log, including the two shutdowns | `824097ff2ecda96b902e899b0c85ec36179e8cea756efc7996d10c62bd994b9f` |
| `report_data.json` | Per-run data behind the Phase 3 report | `d0cde5dd78739e9cca49c22a4aba55831b953de41b7dd401b9039f1b5c8057ad` |
| `rerun_determinism.json` | Checkpoints of the 8 interrupted attempts against their reruns | `11c4eb2efc88ccce6b6909db254232f4a1367cb59546359ef0d239d4f9c21f1d` |

## Provenance

- The final runs trained at `f648251`. The test-open manifest `rl/test_open_manifest.json`
  was committed at `4f9aa4f`, which lists every final checkpoint's SHA-256 and the analysis
  code's.
- The held-out evaluation ran once at `4f9aa4f` with a clean tree, on 2026-12-03 from 13:27:54
  to 14:14:14 (+03:00). `heldout_results.json` records that commit with no `-dirty` suffix.
- Paths inside the reports refer to the layout outside the repository:
  `~/rl_autoscaler_artifacts/gate2c/` holds the reports and `gate2c_analysis.json`,
  `campaign/` holds the selection, validation `CONST-QUOTA`, campaign log and ledger, and
  `heldout/` holds `heldout_results.json`.

## Not included

These stay outside the repository because of their size, or because they are working files:

- the 1,995 final-run checkpoints and run directories (1.6 GB);
- the 5,350 held-out episode manifests (`sim/runner.py` JSON, one per episode); their
  metrics are in `heldout_results.json`;
- the validation `CONST-QUOTA` replay manifests;
- the scripts that wrote the two reports, the incident notes and the signed gate
  authorizations.
