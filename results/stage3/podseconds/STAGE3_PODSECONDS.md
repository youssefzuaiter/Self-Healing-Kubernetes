# Stage 3 pod-seconds: descriptive replay of the 30 selected checkpoints

Authorized 2026-12-05 16:55 +0300 ("Authorize it"; recorded in
`~/rl_autoscaler_artifacts/stage3/authorizations/RECORD.txt`). This is descriptive only. It
changes no Gate 3B decision, uses no sealed trace and trains nothing. `rl/`, `rl3/`, `sim/`
and the frozen files were not modified. The script refuses to run if any tracked file under
them differs from HEAD.

## What ran

`paper/analysis/stage3_podseconds.py` replays every selected checkpoint in
`results/stage3/gate3b/gate3b_selection.json` on the 21 validation traces. It uses the frozen
`run_episode` with the validation reset seeds. It also runs static, sim_hpa,
tuned_reactive_threshold and the CONST-QUOTA reference on the same traces. That makes 714
episodes, which took 241 s in one process.

| Item | Value |
|---|---|
| Commit | `8dbba42` (tree clean under the guarded paths) |
| Selection file SHA-256 | `a00943e9dd89c57a550e40afd021ccbf8df1f3855f088343380bf10298265b89` |
| Episode rows | `~/rl_autoscaler_artifacts/stage3/podseconds/episodes.json`, SHA-256 `248203826985225918d5b4fe84a893c8c827c020560331ae8eb43181ddb48f38` |
| Summary | `paper/analysis/stage3_podseconds.json`, SHA-256 `3c3accd2a468619e3d5c4056bb59d6282293c60ba2adc2cfa79155285ebe6544` |
| Runtime | Python 3.13.0, torch 2.15.0, macOS arm64, CPU, one thread |

## Checks (all passed; each one stops the script on failure)

- All 30 checkpoint files match the SHA-256 recorded at selection.
- All 630 per-trace costs and static costs equal the values in the checkpoint sidecars
  exactly. Scaling events and override counts match too.
- All 30 recomputed S_val values equal `selected.validation_score` exactly.
- The sim_hpa and tuned S_val values equal `exit_rule.baseline_scores` exactly.
- The 10 arm means equal `per_model.*.means` to within 1e−12.
- No episode had a shield fallback.

So these metrics come from the same episodes that Gate 3B scored.

## Results

Means over the 21 validation traces, and then over the 3 seeds for an arm. Costs are the
weighted episode sums.

| Controller | S_val | Total cost | SLO + failure | Resource | Scaling | Pod-s | Scale events | Overrides |
|---|---|---|---|---|---|---|---|---|
| static | +0.0000 | 2,097 | 2,039.2 | 57.9 | 0.00 | 16,200 | 0.0 | 0.0 |
| sim_hpa | −0.4275 | 1,415 | 1,314.9 | 96.8 | 2.99 | 27,102 | 119.5 | 76.7 |
| tuned_reactive_threshold | −0.3980 | 1,431 | 1,318.8 | 110.0 | 2.52 | 30,793 | 100.8 | 173.2 |
| CONST-QUOTA (reference) | −0.2631 | 1,477 | 1,297.9 | 179.0 | 0.48 | 50,125 | 19.0 | 355.0 |
| M3-self-loop F0 | −0.2974 | 1,461 | 1,298.2 | 158.5 | 3.87 | 44,381 | 154.9 | 218.8 |
| M3-self-loop F1 | −0.3155 | 1,450 | 1,296.1 | 153.1 | 0.55 | 42,859 | 21.9 | 38.9 |
| M3-self-loop F2 | −0.2985 | 1,463 | 1,297.4 | 163.6 | 1.94 | 45,817 | 77.7 | 188.4 |
| M3-self-loop F12 | −0.3072 | 1,500 | 1,364.7 | 134.6 | 0.55 | 37,697 | 21.8 | 44.6 |
| M3-self-loop F123 | −0.3253 | 1,456 | 1,302.4 | 152.8 | 0.46 | 42,791 | 18.5 | 85.2 |
| M4 F0 | −0.2998 | 1,481 | 1,330.6 | 148.8 | 1.75 | 41,656 | 70.0 | 253.7 |
| M4 F1 | −0.2886 | 1,469 | 1,304.6 | 162.8 | 1.21 | 45,589 | 48.5 | 321.4 |
| M4 F2 | −0.2787 | 1,471 | 1,297.2 | 173.5 | 0.48 | 48,571 | 19.1 | 286.7 |
| M4 F12 | −0.2666 | 1,558 | 1,415.7 | 141.3 | 0.63 | 39,568 | 25.4 | 223.9 |
| M4 F123 | −0.2095 | 1,672 | 1,554.2 | 117.9 | 0.27 | 33,002 | 10.9 | 23.8 |

Per-run values are in `stage3_podseconds.json` under `runs`.

## What it shows

1. **The fixes did not remove over-provisioning.** 28 of the 30 selected checkpoints use
   more pod-seconds than tuned_reactive_threshold (30,793). 29 of 30 use more than sim_hpa
   (27,102). Every arm mean, from 33,002 to 48,571, is above both rules. The mean run
   uses 42,193 pod-seconds. That is 66% of the way from sim_hpa to the CONST-QUOTA
   ceiling (50,125).
2. **The extra pods buy little.** The median run's SLO + failure cost is 1,300.9, about
   1% below sim_hpa's 1,314.9. Resource cost is 118 to 174 per arm, against 96.8 for
   sim_hpa and 110.0 for tuned. This is the Stage 2 pattern again.
3. **F1 changed how often policies scale, not how much they provision.** Against F0, the
   symmetric mask cut M3-self-loop's scaling events from 154.9 to 21.9 and its overrides
   from 218.8 to 38.9. Its pod-seconds barely moved, from 44,381 to 42,859. For M4,
   pod-seconds rose from 41,656 to 45,589.
4. **Three runs are outliers.**
   - M4 F12 seed 13001 uses 28,395 pod-seconds and scores S_val −0.4029. It is the only
     run that beats tuned's S_val (−0.3980). It still loses to sim_hpa (−0.4275).
   - M4 F123 seed 13002 collapsed toward holding. It scales once (a scale-down) on 14
     traces and never on the other 7. Its 15,019 pod-seconds are below static's 16,200. Its SLO +
     failure cost of 2,039.2 matches static's to one decimal, and it scores S_val −0.0101.
   - M4 F2 seed 13001 reproduces CONST-QUOTA exactly on all 21 traces: every cost term,
     latency, scaling event and override is identical, so its S_val equals CONST-QUOTA's
     −0.2631. (Corrected 2026-12-09: the first version said its cost differed on 14 traces.)

## Caveats

- These are validation traces, the same ones used to select each checkpoint. Selection
  on them favours the learned policies, so these numbers are optimistic for PPO. That
  bias runs against the over-provisioning reading, not for it.
- They are not comparable digit-for-digit with the Gate 2C table (results report §7.5).
  That table is on the 7 canonical held-out traces. For example, sim_hpa uses 28,278
  pod-seconds there and 27,102 here.
- No test is run. Three seeds per arm cannot support one. The statements above are counts
  and means.

## Register entry (accepted 2026-12-09; goes into SPEC_04 1.0.2, not yet applied)

| ID | Entry |
|---|---|
| S3-44 | **Descriptive pod-seconds replay after the close of Stage 3.** Authorized 2026-12-05 to fill an evidence gap: Gate 3B recorded only S_val. A script outside `rl3/` replayed the 30 selected checkpoints on the 21 validation traces at commit `8dbba42` through the frozen `run_episode`. It also ran `static`, `sim_hpa`, `tuned_reactive_threshold` and the CONST-QUOTA reference on the same traces. The authorization did not name these four, but they had already run on these traces in D4 and the selection. It reproduced every S_val, per-trace cost and baseline score exactly before reporting pod-seconds and the cost terms. The script, its summary and its note are copied byte-identical to `results/stage3/podseconds/`; the episode rows stay outside the repository. Descriptive only: it changes no Gate 3B decision, uses no sealed trace, runs no test and does not modify `rl3/`. |
