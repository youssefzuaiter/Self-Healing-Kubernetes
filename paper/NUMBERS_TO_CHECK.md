# Numbers to check before you sign the AI-use statement

These are the numbers the paper's claims rest on, each with the file it comes from. It takes
about an hour. File paths are from the repository root. "Report" means the Markdown report
in that folder. The IDs match `paper/check_numbers.py`.

## How to check

1. **Run the script (2 minutes).** It recomputes 111 values from the result files and prints
   OK or DIFFERS for each. It needs Python 3.10 or newer. On 2026-12-20 every check matched. The AI assistant wrote it, so
   it shows the paper matches the files. It is not a check you did yourself.
   ```bash
   python3 -I paper/check_numbers.py
   ```
2. **Do the ★ rows by hand (about 40 minutes).** Open the file, find the number, tick the box.
   These carry the main claims.
3. **Do sections D and E (about 15 minutes).** The script cannot check them.

**Record, 2026-12-14.** At the author's request, the AI assistant checked sections D and E
and the 9 ★ rows. Every ★ value matches its report, and every place the paper states it
agrees: abstract, Sections 1, 5, 6 and 8. One limit applies to A2: the report rounds
pod-seconds (4.108e+04, 5.016e+04), so the exact 41,078 and 50,164 are only in
`heldout_results.json`. D and E are recorded in the notes above. The boxes stay unticked:
they are for the author's own check.

## Found while building this list

- **B7.** The paper says "about 75%" twice (Sections 5 and 7). The files give 74.5%. "About
  75%" is fair; "74%" would be exact.
- **B18.** The 33 is in `docs/SPEC_03_RL_TRAINING.md` (item 15). The 9 is only in
  `~/rl_autoscaler_artifacts/gate2b_diagnostic/all33/SUMMARY.md`, which is outside the
  repository. *Fixed 2026-12-14:* the AI-use statement now says this count's record is
  kept outside the repository.
- **D1.** A draft of the Stage 2 spec (1.0.0-rc4, commit `2b1b937`) reached GitHub on 26 Nov.
  The signed-off 1.0.0 (`f1c0f52`) followed on 27 Nov. *Fixed 2026-12-14:* Section 4 now
  says "signed off and pushed on 2026-11-27, a day after a draft of it".

- **E3.** Sections 1 and 2 said the rule "cost less than six deep RL algorithms" and
  "had the lowest cost on every workload". Zhang et al. claim this in their abstract and
  Section 4.1. But their Table 2 shows DDPG cheaper on every workload (0.0011 against
  0.0021–0.0033), with 300–989 SLO violations, and their caption excludes such algorithms
  from "best". So the claim holds only for the algorithms that kept SLO violations low.
  Everything else in E3 matches. *Fixed 2026-12-14:* both sentences now say "met their
  cut-off for SLO violations", and Section 2 names DDPG. Look at their Table 2 yourself.

## A. Headline claims (abstract, Sections 1 and 8)

| ID | Claim | Paper says | Where to look | ✓ |
|---|---|---|---|---|
| A1 ★ | Every model's interval against every baseline lies above zero | 18 of 18 | `results/gate2c` report §5: all 18 lower bounds positive | ☐ |
| A2 ★ | Learned models' pod-seconds per episode | 41,078–50,164 | `results/gate2c` report §7.5, column Pod-s | ☐ |
| A3 | Scaling rules' pod-seconds | 28,278 and 28,970 | Same table | ☐ |
| A4 ★ | Extra pods over the rules | 42–77% | Calculator: 41,078 ÷ 28,970 and 50,164 ÷ 28,278 | ☐ |
| A5 | SLO + failure cost within 2% of the rules | within 2% | §7.5: SLO cost + failure cost, models against rules | ☐ |
| A6 ★ | Stage 3 runs using more pods than the threshold rule | 28 of 30 | `results/stage3/podseconds` report, finding 1 | ☐ |
| A7 ★ | Lead arm misses the exit threshold | −0.3253 vs −0.3775, by 0.052 | `results/stage3/gate3b` report, Summary | ☐ |

## B. Section 5 and Table 1 (held-out test, 7 canonical traces)

| ID | Claim | Paper says | Where to look | ✓ |
|---|---|---|---|---|
| B1 ★ | M4 minus `sim_hpa`, the smallest gap | +0.1626 [+0.1229, +0.2023] | `results/gate2c` report §5, row M4 | ☐ |
| B2 | M4 minus `static` | +0.0883 [+0.0486, +0.1279] | Same row | ☐ |
| B3, B4 | Table 1 columns S and S_gen | Table 1 | Report §6 and §7.1, Mean column; baselines in `gate2c_analysis.json`, `baseline_endpoints_*` | ☐ |
| B5 | Table 1 cost, pod-second and override columns | Table 1 | Report §7.5 (rounded there; the script checks the decimals) | ☐ |
| B6 | Constant trace: `static`, rules, learned | 57.9; 52.5; 129–180 | Report §7.5, per-trace table, row CANON-constant | ☐ |
| B7 | Share of M4's gap to `sim_hpa` from the constant trace and the flash crowd | about 75%, 14% | Script only (74.5%, 14.4%) | ☐ |
| B8–B11 | CONST-QUOTA: score, pods, SLO + failure | +0.1542; 50,125; 1,566.9 | Table 1 row; report §7.5, row CONST-QUOTA | ☐ |
| B12 | Selected scores worse than CONST-QUOTA's | 14 of 60 | Report §6: count values above +0.1542 | ☐ |
| B14 ★ | D_msg (message passing) | +0.0474 [+0.0084, +0.0864], p = 0.023, 9 of 10 seeds | Report §3, both tables | ☐ |
| B15 ★ | D_rec (recurrence) | −0.0489 [−0.0827, −0.0152], p = 0.019, 9 of 10 seeds | Report §3, both tables | ☐ |
| B16 | D_rec under TRUNC-BOOT | −0.0005 [−0.0493, +0.0484] | `gate2c_analysis.json`, `trunc_boot` → `D_rec_trunc_boot` | ☐ |
| B17 | Held-out episodes, none invalid, no rerun | 5,350 | Report, Summary and §2 | ☐ |
| B18 | Tuning checkpoints on the CONST-QUOTA path; of them selected | 33; 9 | See "Found while building this list" | ☐ |

## C. Section 6 and Table 2 (Stage 3, 21 validation traces)

| ID | Claim | Paper says | Where to look | ✓ |
|---|---|---|---|---|
| C1 | Random policies reach the quota | 105 of 105, median step 7; without +2, step 16 | `results/stage3/gate3a` report, D1 table | ☐ |
| C2 | Spread of `static`'s episode cost | 57.9 to 4,527.6, 78-fold | Same report, D2 "Reading" | ☐ |
| C3 ★ | Lead arm's three seed scores | −0.317, −0.342, −0.317 | `results/stage3/gate3b` report §3, "Primary pair" | ☐ |
| C4, C5 | M4 keeps F0 (−0.2998); every arm above both rules | | Same report §3 table, against −0.4275 and −0.3980 | ☐ |
| C6 | Only run below the threshold rule | M4 F12 seed 13001, −0.4029 | Same report §2, "Below the threshold" | ☐ |
| C7 | F0 matches Stage 2 | −0.2998 vs −0.2935; −0.2974 vs −0.3038 | `results/stage3/gate3a` report, D4 table | ☐ |
| C8, C9 | Table 2 | Table 2 | `results/stage3/podseconds` report, Results table | ☐ |
| C10–C13 | 29 of 30 above `sim_hpa`; mean 42,193; median SLO + failure 1,300.9; M4 F123 seed 13002 at 15,019 | | Same report, findings 1, 2 and 4 | ☐ |
| C14 | Runs ending worse than their selected checkpoint | 26 of 30; 4 worse than `static`; 2 at exactly 0 | `results/stage3/gate3b` report §2, "Worse at the end" | ☐ |

## F. Section 7 and Table 3 (imitation follow-up, added 2026-12-16)

The same numbers appear in the abstract and in Sections 1, 9 and 10. `headroom/README.md` is
the report. The result files are in `headroom/results/`.

| ID | Claim | Paper says | Where to look | ✓ |
|---|---|---|---|---|
| F1, F2 | Room above the rules on the validation traces | −0.4870, −0.4275, −0.4494; −0.5734 | Report, "Headroom check" (it lists the 48-step planner, −0.4875) | ☐ |
| F3, F4 | First round, and PPO fine-tuning | −0.4595; −0.0004 ± 0.0009 | Report, the two results | ☐ |
| F7 ★ | Table 3 | Table 3 | `check_replay.json`, `means`; scores also in `check.json`, `scores` | ☐ |
| F8 ★ | The networks beat the tuned rule | −0.0167 [−0.0223, −0.0112], 277 of 420 | `check.json`, `against_tuned_rule`: the interval is the gap ± 1.97 standard errors | ☐ |
| F9 ★ | Size of the gain | 1.7% on average, 0.6% median, 0.3% summed, 4.8% fewer pods, PPO 72% more | Calculator, from `means` | ☐ |
| F10 | All six imitation networks beat the rule; no PPO network beats any rule | 6 of 6; 10 of 10 | `check_replay.json`, `by_run`, first column | ☐ |
| F11–F13 | Gap by traffic type, without constant traffic, and near the limit | Section 7, limits | `check.json`, `by_type`, `without_steady_traffic`; report | ☐ |

*Corrected 2026-12-17.* F8 said 287 of 420. Ten traces are exact ties, which rounding noise of about
1e-17 had counted as wins. F9 called the 1.7% the gain "on a typical trace"; it is the average.

## G. Section 8 and Tables 4 and 5 (test on real traffic, added 2026-12-17)

The same numbers appear in the abstract and in Sections 1, 9 and 10. The result file is
`headroom/results/unfamiliar.json`. The costs per window are in `paper/analysis/real_traffic.json`.

| ID | Claim | Paper says | Where to look | ✓ |
|---|---|---|---|---|
| F14 | Windows | 90 from 33 days, 165 from 165 owners | `headroom/unfamiliar_windows.json`, count `source` and `unit` | ☐ |
| F15 ★ | The win does not hold on real traffic | +0.0370 [+0.0148, +0.0591] | `primary`, `against_tuned_rule` | ☐ |
| F16 ★ | The same as extra cost | 3.8% (1.5% to 6.1%) | Calculator: exp(D) − 1 | ☐ |
| F17, F18 | Each recording alone; each network alone | Section 8, first bullet | `against_tuned_rule`, `by_source`; `by_network` | ☐ |
| F19 ★ | Table 4 | Table 4 | `primary`, `scores` and `totals` (divide by 255) | ☐ |
| F20 | Against the retuned rule | +0.0647 [+0.0341, +0.0954] | `against_retuned_rule` | ☐ |
| F21–F23 | Summed cost; the 36 bad windows | Section 8 | Script only | ☐ |
| F24 | Table 5 | Table 5 | `secondary`, each setting's `against_tuned_rule` | ☐ |

## H. Section 8, the second planner (added 2026-12-18)

The result file is `headroom/results/real_traffic_teacher.json`, with the scores per window.

| ID | Claim | Paper says | Where to look | ✓ |
|---|---|---|---|---|
| F25 | Development windows | 300 from 100 owners, 100 from 10 days | `by_window`, count `source` and `unit` | ☐ |
| F26 ★ | The planner did not pass | lead 0.0129; [−0.0339, +0.0080] | `first_stopping_point`; `against_opponent`, `new_teacher` | ☐ |
| F27 | The first planner; the new futures alone | 0.2157; 0.1663 | `against_opponent`, `steady_planner`; its score minus the `development` score for target 0.9 in `teacher_settings_tried` | ☐ |
| F28 | The planner that knows two minutes | 0.1142 | `against_opponent`, `planner_that_knows` | ☐ |

## I. Section 8, the second attempt (added 2026-12-20)

The result file is `headroom/results/foresight_trials.json`. It names the settings A (the networks of
Section 7's second round), B (recorded traffic), C (teacher with foresight) and F (new goal).

| ID | Claim | Paper says | Where to look | ✓ |
|---|---|---|---|---|
| F29 | The same 400 windows; three networks per setting | Section 8 | `by_window`, `by_network` | ☐ |
| F30 | Table 6 | Table 6 | `stopping_point` for the scores; `means_per_window` for the last two columns | ☐ |
| F31 ★ | No setting passed | 0.0772; [+0.0329, +0.1214]; about 8%; Azure 0.0694 | `comparisons`, `C - opponent` | ☐ |
| F32 | What each change did | 0.0660 worse; 0.0710 better; 0.0642 worse | `comparisons`: `B - A`, `C - B`, `F - C` | ☐ |
| F33 | Windows the best setting wins | 270 of 400 | `by_window`: `C` below `opponent` | ☐ |

## D. Dates and tests (by hand)

This command lists every push to GitHub with its time in UTC:
```bash
gh api "repos/youssefzuaiter/Self-Healing-Kubernetes/activity?per_page=100&direction=asc" --paginate --jq '.[] | [.timestamp, .ref, .activity_type, .after[0:7]] | @tsv'
```

| ID | Claim (Section 4) | Paper says | What to find | ✓ |
|---|---|---|---|---|
| D1 | Stage 2 spec signed off and pushed before tuning, a day after a draft | 2026-11-27 | `f1c0f52` at 2026-11-27 15:30:43 UTC; draft `2b1b937` at 2026-11-26 13:45:18 UTC | ☐ |
| D2 | Amendments and test-open commit pushed after the held-out run | about nine minutes after | Run ended 11:14:14 UTC (`heldout_results.json`, `finished`, which is in UTC+3); push of `8404789` at 11:22:54 UTC | ☐ |
| D3 | Stage 3 spec reached GitHub only with its results | 2026-12-07 | `stage-3` branch created 08:26:37 UTC at `8dbba42` | ☐ |
| D4 | Tests | 1,288 | 1,070 + 110 + 108; `results/stage3/gate3b` report §1, "Gate checks" | ☐ |
| D5 | Section 8's plan and lock were public before its training, downloads and scoring | 2026-12-17 | `main` updated by pull request 12 at 10:20:02 UTC and by pull request 13 at 12:51:34 UTC. First training file at 10:33, first download finished at 11:21, scoring 12:52:52 UTC (file times on the author's computer, which nothing independent confirms) | ☐ |
| D6 | The second planner's plan was merged before any of it ran | 2026-12-18 | `main` updated by pull request 15 at 14:07:42 UTC. First output file at 14:19, the check ran from 14:24 to 14:39 UTC (file times on the author's computer, which nothing independent confirms) | ☐ |
| D7 | The second attempt's plan was merged before any of it ran | 2026-12-19 | `main` updated by pull request 16 at 10:58:25 UTC. First training log at 11:11, scoring finished at 12:07 UTC (file times on the author's computer, which nothing independent confirms) | ☐ |

To count the tests without running them, use the Stage 2 environment:
```bash
~/rl_autoscaler_artifacts/venv-rl/bin/python -m pytest --collect-only -q -p no:cacheprovider | tail -1
```
```bash
~/rl_autoscaler_artifacts/venv-rl/bin/python -m pytest --collect-only -q -p no:cacheprovider -o python_files='check_*.py' rl/tests rl3/tests | tail -1
```

## E. Numbers not in the result files (by hand)

| ID | Claim | Paper says | Where to look | ✓ |
|---|---|---|---|---|
| E1 | M3-self-loop parameters that never learn; parameter range | 17,664 of 52,933; 52,933–54,197 | `docs/SPEC_03_RL_TRAINING.md` lines 215 and 240–242 | ☐ |
| E2 | Drop in critic fit under F2; F123's fit | 0.18–0.20 (M4), 0.28–0.30 (M3-self-loop); 0.445 | `results/stage3/gate3b` report §5, "Mean minus F0" column | ☐ |
| E3 | Zhang et al. (2026): six algorithms, 70% CPU target, five seeds, 50,000 steps. Ours is "about 20 times" theirs | 1,036,800 ÷ 50,000 = 20.7 | The preprint itself, arXiv:2605.26418, §5 Limitations | ☐ |
| E4 | The second planner: settings and windows the rule was tuned on; share of stretches from later in the window | 2,979; 974; almost half (46%) | `headroom/README.md`, "Training on real traffic"; recomputed on 2026-12-18 from `rule_grid`, `windows` and `stretches` in `headroom/real_traffic.py` | ☐ |
| E5 | The second attempt's training: episodes per network; recorded half; where it comes from | 1,008; 42 of 84 per round; 248 Azure owners and 23 World Cup days, none in the development windows | `ROUNDS`, `MIX` and `windows` in `headroom/real_traffic.py`, recomputed on 2026-12-19 | ☐ |
| E6 | The quarter of the windows with the least traffic | 2.1 times the pod-seconds; gap +0.326, and −0.021 to +0.002 elsewhere; 17% to 18% fewer pod-seconds and 25% to 28% more SLO + failure cost with the old teacher | `headroom/README.md`, second attempt. Recomputed on 2026-12-19 from the raw costs in `~/rl_autoscaler_artifacts/headroom/foresight/rows.npz`, which are not in the repository | ☐ |
