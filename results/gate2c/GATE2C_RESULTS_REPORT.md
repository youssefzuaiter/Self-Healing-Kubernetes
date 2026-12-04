# Gate 2C results report: held-out evaluation and analysis

Generated 2026-12-03 14:16 +0300 from `~/rl_autoscaler_artifacts/gate2c/`. **Stage 2 is exploratory** (SPEC_03 Section 5.3): no formal power calculation exists, so no result here is confirmatory, and a non-rejection is not evidence of no effect. Section 1.2: no test in this project asserts that one model beats another. Results are organized by the four claim groups and never merged.

Sign convention: S is the mean over the suite's traces of ln(C / C_static), so lower S means lower cost relative to `static`. A contrast `a − b` below zero means model a's S was lower than model b's.

## Summary

- **The held-out evaluation ran once**, 2026-12-03T13:27:54+0300 to 2026-12-03T14:14:14+0300, in one process at commit `4f9aa4f`: 5,350 episodes (214 controllers × 25 traces), 5,350 episode manifests. The ledger has 1 entry; rerun authorization: `None`.
- **Invalid episodes (shield fallback ≠ 0): 0.**
- **D_msg** = S(M3) − S(M3-self-loop), n = 10: mean +0.0474, 95% CI [+0.0084, +0.0864], t = 2.747 (df 9), p = 0.02257, Holm-adjusted p = 0.02257: Holm **rejects** mean D = 0 at family-wise α = 0.05.
- **D_rec** = S(M4) − S(M3), n = 10: mean -0.0489, 95% CI [-0.0827, -0.0152], t = -3.282 (df 9), p = 0.009505, Holm-adjusted p = 0.01901: Holm **rejects** mean D = 0 at family-wise α = 0.05.
  - Direction, descriptive: M3's canonical S was higher than M3-self-loop's on average (higher cost relative to `static`), on 9 of 10 seeds.
  - Direction, descriptive: M4's canonical S was lower than M3's on average (lower cost relative to `static`), on 9 of 10 seeds.
- **Claim 4, descriptive:** of the 18 intervals S(model) − S(baseline) on the canonical suite, 18 lie entirely above 0 and 0 entirely below 0. Above 0 means the learned model's S was higher (higher cost relative to `static`) than the baseline's. The frozen baselines were not tuned on the RL training distribution.
- **CONST-QUOTA on the held-out suite:** 0 of 210 learned entries match the reference on every episode; 202 match on none. The reference itself: 25/25 matching, 25 valid.
- **Wall time:** 0 h 46 min for the evaluation against the ~1.5 h estimate; the analysis took 2 s.
- **Incidents:** none. No shutdown, sleep, wake or power-source change during the run (`pmset -g log`, 13:20 to 14:20); on AC power throughout; last reboot 12:17, before the start. The machine was in interactive use, not idle.

## 1. Provenance

| Item | Value |
|---|---|
| Commit (results `git_commit`) | `4f9aa4f69baff3a1541d544eadedffa112f1c27c` |
| SPEC_03 | 1.0.5 (analysis reports 1.0.5) |
| Test-open manifest, as recorded in the results | `4f933da9e7413ffbc36b582f0b2df2979bb5a79bfe3baa48c68a1833d64ddf0f` |
| `rl/test_open_manifest.json` at HEAD now | `4f933da9e7413ffbc36b582f0b2df2979bb5a79bfe3baa48c68a1833d64ddf0f` (equal) |
| Results file | `heldout/heldout_results.json`, SHA-256 `a4973ec5e1de60fcdef594265bbf75c6f6576d9c25849f7e5409fcf89b27b59f` |
| Ledger | `campaign/heldout_ledger.jsonl`, SHA-256 `5ef435527a2e0e8304ffa5e0aea44a2df89cf622e2f67abf7969cda3f8b0e500` |
| Analysis file | `gate2c_analysis.json`, SHA-256 `c287eed00a15cc766f38b0133274a00a3e0b09c11897f1bbc0f21c65ffc5ef36` |
| Reset seed | 0 |
| Evaluation command | `python -B -m rl.heldout run --campaign-dir ~/rl_autoscaler_artifacts/gate2c/campaign --output-dir ~/rl_autoscaler_artifacts/gate2c/heldout`, under `caffeinate -i -m -s` |
| Analysis command | `python -B -m rl.analysis --heldout-dir ~/rl_autoscaler_artifacts/gate2c/heldout --out ~/rl_autoscaler_artifacts/gate2c/gate2c_analysis.json` |
| Environment | Apple M2, macOS 27.2.1 (build 26B131); Python 3.13.0 (`~/rl_autoscaler_artifacts/venv-rl`); torch 2.15.0 (CPU, 1 thread, deterministic), numpy 2.5.5, gymnasium 1.4.0 |

Ledger, verbatim:

```
{"started": "2026-12-03T13:27:54+0300", "output_dir": "/Users/youssefzuaiter/rl_autoscaler_artifacts/gate2c/heldout", "rerun_authorization": null}
```

## 2. Validity (Section 5.4)

- Episodes: 5,350 = 5,250 learned (210 controllers: each run's `_sel` and `_last`) + 75 frozen-baseline + 25 CONST-QUOTA reference. Every controller ran all 25 traces: yes.
- Manifests on disk: 5,350; one per episode: yes.
- Invalid episodes in the results file: 0; in the analysis: 0.
- Shield arbitration overrides (allowed, descriptive): 5,125 of 5,350 episodes have at least one; 1,542,593 in all.

## 3. Claims 1 and 2: the primary family, exactly as computed

Two-sided paired t-tests over training seeds (n = 10), Holm over exactly these two p-values, family-wise α = 0.05 (Section 5.3). The sign-flip test and the bootstrap interval are secondary checks, not a second family. Values are copied from `gate2c_analysis.json` without rounding beyond display.

| Contrast | a − b | n | Mean | SD | 95% t-interval | t | df | p | Holm-adjusted p | Holm rejects | Sign-flip p | Bootstrap 95% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D_msg | M3 − M3-self-loop | 10 | +0.0474 | 0.0546 | [+0.0084, +0.0864] | 2.747 | 9 | 0.02257 | 0.02257 | yes | 0.005859 | [+0.0180, +0.0821] |
| D_rec | M4 − M3 | 10 | -0.0489 | 0.0472 | [-0.0827, -0.0152] | -3.282 | 9 | 0.009505 | 0.01901 | yes | 0.003906 | [-0.0785, -0.0235] |

Per-seed differences:

| Contrast | 10000 | 10001 | 10002 | 10003 | 10004 | 10005 | 10006 | 10007 | 10008 | 10009 |
|---|---|---|---|---|---|---|---|---|---|---|
| D_msg | +0.0183 | +0.0126 | +0.0255 | +0.0096 | +0.1150 | +0.1599 | -0.0046 | +0.0023 | +0.0718 | +0.0636 |
| D_rec | -0.0395 | -0.0285 | -0.0670 | +0.0034 | -0.0815 | -0.1497 | -0.0061 | -0.0085 | -0.0271 | -0.0849 |

![Per-seed differences and intervals](gate2c_results_contrasts.svg)

Reading limits (Sections 1.2 and 1.10): `D_msg` tests inter-node message passing under identical per-node weights, heads, window and parameters; it says nothing about whether the call topology is optimal. `D_rec` is not a pure test of recurrence: fusion order and hidden width (64 against 48) also differ, and elapsed-time inference is a known potential confound.

## 4. Claim 3: secondary contrasts, intervals only (RL-39)

Descriptive. No p-value is computed for display and no significance language applies.

| Contrast | a − b | n | Mean | SD | 95% t-interval | Bootstrap 95% |
|---|---|---|---|---|---|---|
| M3 vs M3-complete | M3 − M3-complete | 10 | +0.0298 | 0.0461 | [-0.0031, +0.0628] | [+0.0050, +0.0590] |
| M3-self-loop vs M2 | M3-self-loop − M2 | 10 | -0.0743 | 0.0609 | [-0.1179, -0.0308] | [-0.1125, -0.0411] |
| M2 vs M3 | M2 − M3 | 10 | +0.0269 | 0.0301 | [+0.0054, +0.0485] | [+0.0107, +0.0454] |
| M1 vs M2 | M1 − M2 | 10 | -0.0113 | 0.0245 | [-0.0288, +0.0063] | [-0.0271, +0.0012] |

| Contrast | 10000 | 10001 | 10002 | 10003 | 10004 | 10005 | 10006 | 10007 | 10008 | 10009 |
|---|---|---|---|---|---|---|---|---|---|---|
| M3 vs M3-complete | -0.0146 | -0.0187 | +0.0388 | +0.0020 | +0.0121 | +0.0507 | +0.0029 | +0.0122 | +0.1204 | +0.0925 |
| M3-self-loop vs M2 | -0.0865 | -0.0990 | -0.0349 | -0.0297 | -0.1278 | -0.2044 | -0.0104 | -0.0066 | -0.0897 | -0.0542 |
| M2 vs M3 | +0.0683 | +0.0864 | +0.0094 | +0.0202 | +0.0128 | +0.0445 | +0.0150 | +0.0043 | +0.0179 | -0.0094 |
| M1 vs M2 | -0.0726 | +0.0156 | -0.0026 | -0.0142 | -0.0142 | -0.0206 | -0.0031 | +0.0082 | -0.0147 | +0.0058 |

## 5. Claim 4: baseline comparison (RL-40), descriptive

**The three frozen baselines were not tuned on the RL training distribution.** Budget parity holds only among learned models, and nothing here implies equal tuning effort between RL and the baselines. The baselines are deterministic, so each row is a one-sample 95% t-interval of the per-seed differences S(model) − S(baseline) on the canonical suite.

Baseline endpoints, canonical suite: `sim_hpa` -0.0744, `static` +0.0000, `tuned_reactive_threshold` -0.0766 (`static` is 0 by construction).

| Model | − static | − sim_hpa | − tuned_reactive_threshold |
|---|---|---|---|
| M1 | +0.1529 [+0.1479, +0.1578] | +0.2272 [+0.2223, +0.2322] | +0.2295 [+0.2245, +0.2344] |
| M2 | +0.1641 [+0.1502, +0.1780] | +0.2385 [+0.2246, +0.2524] | +0.2407 [+0.2268, +0.2547] |
| M3 | +0.1372 [+0.1159, +0.1585] | +0.2116 [+0.1902, +0.2329] | +0.2138 [+0.1925, +0.2351] |
| M3-self-loop | +0.0898 [+0.0462, +0.1333] | +0.1642 [+0.1206, +0.2077] | +0.1664 [+0.1229, +0.2100] |
| M4 | +0.0883 [+0.0486, +0.1279] | +0.1626 [+0.1229, +0.2023] | +0.1649 [+0.1252, +0.2045] |
| M3-complete | +0.1074 [+0.0750, +0.1397] | +0.1817 [+0.1494, +0.2141] | +0.1840 [+0.1516, +0.2163] |

![Claim 4 intervals](gate2c_results_claim4.svg)

## 6. Canonical endpoints per model and seed (primary runs, selected checkpoints)

| Model | 10000 | 10001 | 10002 | 10003 | 10004 | 10005 | 10006 | 10007 | 10008 | 10009 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | +0.1415 | +0.1576 | +0.1595 | +0.1512 | +0.1474 | +0.1490 | +0.1584 | +0.1641 | +0.1472 | +0.1528 | **+0.1529** |
| M2 | +0.2142 | +0.1420 | +0.1620 | +0.1654 | +0.1616 | +0.1697 | +0.1615 | +0.1558 | +0.1620 | +0.1470 | **+0.1641** |
| M3 | +0.1459 | +0.0557 | +0.1527 | +0.1452 | +0.1488 | +0.1252 | +0.1465 | +0.1516 | +0.1441 | +0.1563 | **+0.1372** |
| M3-self-loop | +0.1276 | +0.0431 | +0.1271 | +0.1357 | +0.0338 | -0.0347 | +0.1511 | +0.1492 | +0.0723 | +0.0927 | **+0.0898** |
| M4 | +0.1064 | +0.0272 | +0.0856 | +0.1487 | +0.0674 | -0.0245 | +0.1404 | +0.1430 | +0.1170 | +0.0714 | **+0.0883** |
| M3-complete | +0.1605 | +0.0744 | +0.1138 | +0.1432 | +0.1367 | +0.0745 | +0.1436 | +0.1394 | +0.0237 | +0.0638 | **+0.1074** |

## 7. Descriptive tables, each separate from the primary results

### 7.1 Generalization suite, GEN-01..GEN-18 (RL-38): endpoints only, no contrast

| Model | 10000 | 10001 | 10002 | 10003 | 10004 | 10005 | 10006 | 10007 | 10008 | 10009 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | -0.0145 | +0.0085 | +0.0161 | -0.0083 | -0.0070 | +0.0041 | +0.0004 | +0.0137 | -0.0114 | +0.0057 | **+0.0007** |
| M2 | +0.0535 | -0.0220 | +0.0192 | +0.0053 | -0.0046 | -0.0020 | +0.0088 | -0.0010 | -0.0010 | -0.0101 | **+0.0046** |
| M3 | -0.0116 | -0.0132 | +0.0088 | -0.0126 | +0.0122 | -0.0095 | -0.0032 | -0.0078 | -0.0205 | -0.0029 | **-0.0060** |
| M3-self-loop | +0.1740 | -0.0074 | -0.0118 | -0.0153 | -0.0446 | -0.0649 | -0.0098 | -0.0011 | -0.0260 | -0.0189 | **-0.0026** |
| M4 | -0.0242 | +0.0029 | -0.0022 | -0.0086 | -0.0289 | -0.0903 | -0.0087 | -0.0080 | -0.0088 | -0.0313 | **-0.0208** |
| M3-complete | +0.0365 | -0.0131 | -0.0134 | -0.0124 | -0.0203 | -0.0157 | -0.0089 | +0.0093 | -0.0007 | +0.0102 | **-0.0029** |

Baselines: `sim_hpa` -0.0450, `static` +0.0000, `tuned_reactive_threshold` -0.0493.

### 7.2 Last finite checkpoints, canonical suite (Section 4.2 secondary result)

| Model | 10000 | 10001 | 10002 | 10003 | 10004 | 10005 | 10006 | 10007 | 10008 | 10009 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | +0.1451 | +0.1821 | +0.1985 | +0.1554 | +0.1475 | +0.1631 | +0.1625 | +0.1572 | +0.1462 | +0.1834 | **+0.1641** |
| M2 | +0.1704 | +0.1378 | +0.1932 | +0.1654 | +0.1388 | +0.2183 | +0.1615 | +0.1754 | +0.1828 | +0.1612 | **+0.1705** |
| M3 | +0.1525 | +0.1556 | +0.1677 | +0.1863 | +0.1558 | +0.1511 | +0.1503 | +0.1569 | +0.1483 | +0.1518 | **+0.1576** |
| M3-self-loop | +0.1439 | +0.1600 | +0.1271 | +0.1590 | +0.1550 | +0.1567 | +0.1578 | +0.1704 | +0.1018 | +0.1977 | **+0.1530** |
| M4 | +0.1064 | +0.1525 | +0.1503 | +0.1497 | +0.0988 | -0.0245 | +0.1579 | +0.0000 | +0.0000 | +0.1112 | **+0.0902** |
| M3-complete | +0.1522 | +0.7769 | +0.1633 | +0.1446 | +0.1686 | +0.1508 | +0.1594 | +0.1609 | +0.1546 | +0.0638 | **+0.2095** |

### 7.3 TRUNC-BOOT (RL-39), never mixed into primary results

| Model | 10000 | 10001 | 10002 | 10003 | 10004 | 10005 | 10006 | 10007 | 10008 | 10009 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 | +0.0106 | +0.0494 | +0.1550 | +0.1963 | +0.1089 | +0.1462 | +0.1903 | +0.1340 | +0.0944 | +0.0974 | **+0.1183** |
| M4 | +0.1052 | +0.1209 | +0.0864 | +0.1429 | +0.1469 | +0.0230 | +0.1512 | +0.1548 | +0.1115 | +0.1352 | **+0.1178** |

`D_rec` under TRUNC-BOOT, n = 10: mean -0.0005, 95% t-interval [-0.0493, +0.0484], bootstrap [-0.0414, +0.0378].

| Model | TRUNC-BOOT − primary, mean | 95% t-interval | Bootstrap 95% |
|---|---|---|---|
| M4 | +0.0296 | [+0.0023, +0.0568] | [+0.0084, +0.0535] |
| M3 | -0.0189 | [-0.0585, +0.0207] | [-0.0519, +0.0119] |

### 7.4 GAMMA-1 (RL-39), seeds 10000..10004, never mixed into primary results

| Model | 10000 | 10001 | 10002 | 10003 | 10004 | Mean |
|---|---|---|---|---|---|---|
| M1 | +0.1458 | +0.1930 | +0.1788 | +0.1558 | +0.1437 | **+0.1634** |
| M2 | +0.1981 | +0.1606 | +0.1528 | +0.8689 | +0.1645 | **+0.3090** |
| M3 | +0.1336 | +0.0601 | +0.1589 | +0.1492 | +0.1453 | **+0.1294** |
| M3-self-loop | +0.1547 | +0.1210 | +0.1241 | +0.1460 | +0.1444 | **+0.1381** |
| M4 | +0.1506 | +0.0500 | +0.1248 | +0.1566 | +0.0913 | **+0.1147** |

| Model | GAMMA-1 − primary, mean | 95% t-interval | Bootstrap 95% |
|---|---|---|---|
| M1 | +0.0120 | [-0.0073, +0.0312] | [+0.0011, +0.0257] |
| M2 | +0.1399 | [-0.2516, +0.5314] | [-0.0096, +0.4232] |
| M3 | -0.0002 | [-0.0098, +0.0094] | [-0.0070, +0.0051] |
| M3-self-loop | +0.0446 | [-0.0150, +0.1042] | [+0.0084, +0.0840] |
| M4 | +0.0276 | [+0.0097, +0.0456] | [+0.0171, +0.0389] |

### 7.5 Mandatory metrics (Section 5.4), canonical suite

Means over the 7 canonical traces (and, for learned models, over the 10 seeds) of the primary runs' selected checkpoints. Every per-model, per-seed, per-trace value is in `gate2c_analysis.json` under `metrics` and in each episode manifest.

| Controller | Total cost | SLO cost | Failure cost | Resource | Scaling | p95 ms | p99 ms | SLO substeps | Failure proxy | Pod-s | Scale events | Overrides | Fallbacks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static | 1,885 | 1,400 | 427.4 | 57.86 | 0 | 4,325 | 4,325 | 707.4 | 0.2374 | 1.62e+04 | 0 | 0 | 0 |
| sim_hpa | 1,685 | 1,263 | 318 | 101 | 3.154 | 7,210 | 8,554 | 637.6 | 0.1767 | 2.828e+04 | 126.1 | 107.4 | 0 |
| tuned_reactive_threshold | 1,679 | 1,268 | 304.9 | 103.5 | 2.679 | 7,349 | 8,418 | 641 | 0.1694 | 2.897e+04 | 107.1 | 119.3 | 0 |
| CONST-QUOTA | 1,746 | 1,259 | 308.3 | 179 | 0.475 | 7,397 | 7,569 | 636.4 | 0.1713 | 5.012e+04 | 19 | 355 | 0 |
| M1 | 1,740 | 1,260 | 300.7 | 177.8 | 2.009 | 7,186 | 7,702 | 640.7 | 0.1671 | 4.979e+04 | 80.37 | 353.3 | 0 |
| M2 | 1,763 | 1,273 | 310.3 | 179.2 | 0.6796 | 7,058 | 7,329 | 650.6 | 0.1724 | 5.016e+04 | 27.19 | 355.9 | 0 |
| M3 | 1,730 | 1,260 | 294.1 | 174.8 | 1.351 | 6,862 | 7,393 | 639.2 | 0.1634 | 4.894e+04 | 54.06 | 238.8 | 0 |
| M3-self-loop | 1,730 | 1,271 | 309.3 | 146.7 | 2.782 | 6,882 | 8,070 | 644.3 | 0.1718 | 4.108e+04 | 111.3 | 163 | 0 |
| M4 | 1,729 | 1,267 | 304.6 | 155.6 | 1.331 | 6,612 | 7,427 | 643.8 | 0.1692 | 4.357e+04 | 53.26 | 232.9 | 0 |
| M3-complete | 1,734 | 1,265 | 302.4 | 164.2 | 1.82 | 6,989 | 8,105 | 640.6 | 0.168 | 4.597e+04 | 72.81 | 205.4 | 0 |

Total cost per canonical trace (learned: mean over 10 seeds, selected checkpoints, primary runs):

| Trace | static | sim_hpa | tuned | CONST-QUOTA | M1 | M2 | M3 | M3-self-loop | M4 | M3-complete |
|---|---|---|---|---|---|---|---|---|---|---|
| CANON-burst_and_drop | 700.7 | 715.8 | 711.0 | 776.1 | 776.6 | 789.9 | 768.8 | 766.5 | 764.5 | 772.2 |
| CANON-constant | 57.9 | 52.5 | 52.5 | 179.5 | 179.6 | 179.7 | 169.7 | 129.3 | 129.4 | 140.2 |
| CANON-db_bottleneck | 1,653.4 | 1,543.4 | 1,542.7 | 1,611.6 | 1,609.8 | 1,608.2 | 1,608.0 | 1,593.0 | 1,610.7 | 1,606.7 |
| CANON-flash_crowd | 415.1 | 433.9 | 431.7 | 536.1 | 538.0 | 549.8 | 533.4 | 511.6 | 511.9 | 527.6 |
| CANON-gradual_ramp | 3,861.3 | 2,702.7 | 2,720.8 | 2,762.8 | 2,758.6 | 2,836.2 | 2,741.1 | 2,737.3 | 2,789.4 | 2,762.6 |
| CANON-seeded_bursty_poisson | 2,407.5 | 2,275.3 | 2,287.6 | 2,330.5 | 2,321.2 | 2,333.0 | 2,300.2 | 2,341.2 | 2,279.3 | 2,314.4 |
| CANON-step_jump | 4,099.9 | 4,069.9 | 4,007.4 | 4,028.1 | 3,998.5 | 4,044.9 | 3,988.8 | 4,033.0 | 4,017.3 | 4,011.5 |

## 8. CONST-QUOTA on the held-out suite (RL-33, RL-37), descriptive

- Reference `const_quota_reference`: 25 episodes, 25 valid, 25 matching, matches on every episode: True.
- Learned entries: 210 (203 distinct checkpoints). Match on every episode: 0. Match on no episode: 202. Partial: 8.
- Reference endpoint, computed by the report script with the Section 5.3 formula (not by the analysis code): canonical S = +0.1542, generalization S = -0.0030.
- Of the 60 primary selected canonical endpoints (6 models × 10 seeds), 46 are below the reference's canonical S and 0 equal it.

| Entry | Matching episodes | Every episode |
|---|---|---|
| `rl_m4_gatv2_gru_s10004_H1_g1_last` | 13/25 | False |
| `rl_m4_gatv2_gru_s10002_H1_tb_last` | 5/25 | False |
| `rl_m3_gatv2_w8_s10002_H8_tb_last` | 3/25 | False |
| `rl_m4_gatv2_gru_s10003_H1_tb_sel` | 3/25 | False |
| `rl_m4_gatv2_gru_s10006_H1_tb_sel` | 3/25 | False |
| `rl_m3_gatv2_w8_complete_s10004_H8_sel` | 2/25 | False |
| `rl_m4_gatv2_gru_s10000_H1_g1_sel` | 2/25 | False |
| `rl_m4_gatv2_gru_s10004_H1_tb_last` | 1/25 | False |

## 9. Wall time

- Evaluation: 2026-12-03T13:27:54+0300 to 2026-12-03T14:14:14+0300, **0 h 46 min**, against the authorization's estimate of about 1.5 hours (one checkpoint's 21-episode validation check took 29 s, about 0.4 s per episode run; about 10,650 episode runs). Ratio 0.51.
- Episode runs: 5,350 frozen `run_episode` calls plus 5,275 CONST-QUOTA replays = 10,625; 0.262 s each on average, checkpoint loading included.
- Analysis: 2 s.

## 10. Incidents

- No infrastructure failure. The process ran once, from 13:27:54 to 14:14:14, and exited with code 0; `heldout.out` shows its header and the final line `{"episodes": 5350, "invalid": []}`.
- Power: AC throughout. `pmset -g log` from 13:20 to 14:20 records no sleep, wake, shutdown or power-source change, only routine assertions. The last reboot (12:17) was before the start.
- The machine was in interactive use (a browser, audio) rather than idle, as the authorization allowed ("idle if possible"). This affects wall time only. Docker Desktop was not running; only its privileged network helper was.
- The rerun clause was not used: `heldout_rerun1` does not exist, and the ledger has exactly one entry, with no rerun authorization.
- The repository was not touched during the run: the results record `git_commit` `4f9aa4f69baff3a1541d544eadedffa112f1c27c` with no `-dirty` suffix.

## 11. State at the end of Part B

- HEAD `4f9aa4f` (the test-open commit), working tree clean; frozen diff against `stage-1b-frozen` exit 0 after the run (`verification/frozen_diff_after_heldout.txt`).
- No frozen file, analysis-code file, held-out trace or checkpoint was changed. No retraining, no reselection.
- Episode manifests: `heldout/manifests/`, 5,350 files, kept outside the repository.

Part B ends with this report, as authorized. Afterwards, on 2026-12-03, the principal engineer asked in chat for the new findings to be added to the GitHub repository; that later instruction, not Part B, covers committing and pushing them.

