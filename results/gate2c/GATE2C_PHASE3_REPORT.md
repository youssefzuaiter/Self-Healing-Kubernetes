# Gate 2C Phase 3 report: final runs

Generated 2026-12-03 12:36 +0300 from `~/rl_autoscaler_artifacts/gate2c/`. Training and validation traces only. No held-out trace was run by any policy, baseline or the CONST-QUOTA reference. The test-open commit and the held-out evaluation were not started.

## Summary

- **105 of 105 runs finished**, all exit code 0, no numerical failure, 360 iterations and 19 validation scores each. Status: 104 `completed`, 1 `collapsed` (`rl_m4_gatv2_gru_s10000_H1_g1`).
- **One commit, one torch setting:** every run trained at `f648251`, CPU, 1 thread, 1 interop thread, deterministic algorithms, at start and end.
- **Identical trace sequences** for all 10 training seeds, across every model and variant.
- **8 runs were restarted** after two machine shutdowns (Section 5.5 infrastructure failures). Every checkpoint the interrupted attempts saved (114 in all) is byte-identical to the rerun's, with the same validation score.
- **CONST-QUOTA (RL-33) on the validation suite:** no final checkpoint matches the reference on every episode (0 of 210 selected and last-finite entries, 203 distinct checkpoints). 200 entries match on no episode at all. Every replay passed the frozen total-reward guard. In Gate 2B all 33 tuning checkpoints produced the reference trajectory (RL-32).
- **Wall time:** 31 h 20 min of run time against 30 h 34 min corrected (×1.29) projection; detail in Section 4.

## 1. Provenance

| Item | Value |
|---|---|
| Commit (every run's `train_git_commit`, and the selection) | `f648251287fcfded899cea9182e88e90c170414f` |
| SPEC_03 | 1.0.4, SHA-256 `15824814d965252bc50df81936fc38c382f28ea20ea2845f41e045297c0f7811` |
| Python | 3.13.0 (`~/rl_autoscaler_artifacts/venv-rl`) |
| Pins (`requirements-rl.txt`), installed | numpy 2.5.5, gymnasium 1.4.0, pytest 9.2.0, torch 2.15.0 |
| Machine | Apple M2, macOS 27.2.1 (build 26B131), installed 2026-11-30 00:18, before the launch; unchanged during the campaign |
| torch runtime, start and end, every run | identical in all 105 runs: `{"default_device": "cpu", "deterministic": true, "interop_threads": 1, "threads": 1}` |
| Launcher | `python -B -m rl.final run --output-dir ~/rl_autoscaler_artifacts/gate2c/campaign --processes 4`, under `caffeinate -i -m -s` |
| Selection file | `campaign/gate2c_selection.json`, SHA-256 `dc52af54ecf0db97f820f40ee715349bd3a694a7410ff51c8fc74f8421880f4b` |
| CONST-QUOTA file | `campaign/gate2c_const_quota_validation.json`, SHA-256 `649a99911c4159f80cf24b124903027e4a1edc8175974a359719b1ba74492ea4` |
| Campaign log | `campaign/campaign_log.jsonl`, SHA-256 `824097ff2ecda96b902e899b0c85ec36179e8cea756efc7996d10c62bd994b9f` |
| Phase 1 gate checks | frozen diff exit 0; frozen suite 1070 passed; Stage 2 suite 110 passed; mutation check 54/54 killed (`gate2c/verification/`) |

Every launch and relaunch re-checked `HEAD = f648251`, a clean tree and a frozen diff of exit 0. The repository is unchanged and clean now.

## 2. Every run

S_val is lower-is-better. *Selected* is the lowest S_val, ties to the earliest (Section 4.2, RL-26). *Last finite* is iteration 360 in every run. Full 19-value S_val rows are in Appendix A; full SHA-256 values are in `gate2c_selection.json` (prefixes here).

| Run | Status | Selected it | Selected S_val | Selected SHA-256 | Last S_val | Last SHA-256 | Wall |
|---|---|---|---|---|---|---|---|
| `rl_m4_gatv2_gru_s10000_H1` | completed | 360 | -0.2842 | `bcb65ab1d55d` | -0.2842 | same | 24.3 min |
| `rl_m4_gatv2_gru_s10001_H1` | completed | 40 | -0.3164 | `583f069bcc88` | -0.2506 | `d462a2d7ef1b` | 24.2 min |
| `rl_m4_gatv2_gru_s10002_H1` | completed | 280 | -0.2897 | `dbd3ffce4796` | -0.2621 | `b4d147701caf` | 24.2 min |
| `rl_m4_gatv2_gru_s10003_H1` | completed | 260 | -0.2663 | `6c8cb0a9e659` | -0.2571 | `ab30281e8b73` | 24.2 min |
| `rl_m4_gatv2_gru_s10004_H1` | completed | 260 | -0.3074 | `1925108ea699` | -0.2956 | `984c8ab3c309` | 25.4 min |
| `rl_m4_gatv2_gru_s10005_H1` | completed | 360 | -0.3288 | `c389523d4544` | -0.3288 | same | 25.4 min |
| `rl_m4_gatv2_gru_s10006_H1` | completed | 280 | -0.2748 | `6cceaa516277` | -0.2520 | `1d6daca2f2d2` | 25.7 min |
| `rl_m4_gatv2_gru_s10007_H1` | completed | 240 | -0.2707 | `82321d2c9f8b` | +0.0000 | `c166a5a06834` | 25.3 min |
| `rl_m4_gatv2_gru_s10008_H1` | completed | 300 | -0.2759 | `f3f6633287d2` | -0.0074 | `5275be00e9ca` | 24.9 min |
| `rl_m4_gatv2_gru_s10009_H1` | completed | 160 | -0.3213 | `0ffd1269deca` | -0.2743 | `219eb47ce7c7` | 24.9 min |
| `rl_m3_gatv2_w8_s10000_H8` | completed | 80 | -0.2714 | `da62bf8f4918` | -0.2639 | `035b74c0b7a0` | 23.4 min |
| `rl_m3_gatv2_w8_s10001_H8` | completed | 20 | -0.3246 | `bb0e4de424e9` | -0.2620 | `9b09edf188c9` | 23.1 min |
| `rl_m3_gatv2_w8_s10002_H8` | completed | 340 | -0.2673 | `68529fe369f6` | -0.2635 | `2e09062c2374` | 20.4 min |
| `rl_m3_gatv2_w8_s10003_H8` | completed | 40 | -0.2679 | `999f69d5bf9f` | -0.2105 | `c9f734738017` | 20.5 min |
| `rl_m3_gatv2_w8_s10004_H8` | completed | 80 | -0.2657 | `ef583a2b596a` | -0.2596 | `6d056461454f` | 20.3 min |
| `rl_m3_gatv2_w8_s10005_H8` | completed | 40 | -0.2797 | `f62fde469c9d` | -0.2548 | `a7067c01deb9` | 20.2 min |
| `rl_m3_gatv2_w8_s10006_H8` | completed | 280 | -0.2652 | `b556969658ac` | -0.2636 | `f70a8d63d5d7` | 18.1 min |
| `rl_m3_gatv2_w8_s10007_H8` | completed | 80 | -0.2661 | `afa93cd3d462` | -0.1442 | `210381269807` | 18.0 min |
| `rl_m3_gatv2_w8_s10008_H8` | completed | 160 | -0.2785 | `0a5e6a00dca2` | -0.2666 | `e297f0909f66` | 17.9 min |
| `rl_m3_gatv2_w8_s10009_H8` | completed | 340 | -0.2703 | `42662196187c` | -0.2618 | `9e7a30f17590` | 17.9 min |
| `rl_m3_gatv2_w8_complete_s10000_H8` | completed | 240 | -0.2742 | `c2e0e1dac1ff` | -0.2632 | `8bbd9cb1e8fe` | 18.4 min |
| `rl_m3_gatv2_w8_complete_s10001_H8` | completed | 20 | -0.2940 | `2a2b930117d8` | -0.0750 | `cadd43ad7153` | 18.2 min |
| `rl_m3_gatv2_w8_complete_s10002_H8` | completed | 20 | -0.2849 | `b1096c969670` | -0.2554 | `b6d3480c9946` | 18.2 min |
| `rl_m3_gatv2_w8_complete_s10003_H8` | completed | 280 | -0.2672 | `b156ecc0d799` | -0.2423 | `aaffa43a1daf` | 18.3 min |
| `rl_m3_gatv2_w8_complete_s10004_H8` | completed | 220 | -0.2794 | `76557396b171` | -0.2512 | `7719b08a443a` | 18.1 min |
| `rl_m3_gatv2_w8_complete_s10005_H8` | completed | 40 | -0.3099 | `6c2b8c6eb0bd` | -0.2627 | `f58d8c21c458` | 18.0 min |
| `rl_m3_gatv2_w8_complete_s10006_H8` | completed | 180 | -0.2701 | `2412286d18a2` | -0.2524 | `0b08c42daf94` | 18.0 min |
| `rl_m3_gatv2_w8_complete_s10007_H8` | completed | 260 | -0.2722 | `4e81109d3ef7` | -0.2413 | `0351585aabbd` | 18.1 min |
| `rl_m3_gatv2_w8_complete_s10008_H8` | completed | 20 | -0.3100 | `2ce32bfda1b1` | -0.2716 | `bbfaaad833a3` | 18.1 min |
| `rl_m3_gatv2_w8_complete_s10009_H8` | completed | 360 | -0.2857 | `7d898a82244b` | -0.2857 | same | 18.1 min |
| `rl_m3_gatv2_w8_selfloop_s10000_H4` | completed | 120 | -0.3454 | `58e89a414bdc` | -0.2597 | `2f4e029fa74b` | 18.4 min |
| `rl_m3_gatv2_w8_selfloop_s10001_H4` | completed | 200 | -0.3203 | `db916b4f4fff` | -0.2454 | `9579a37cd7ae` | 18.1 min |
| `rl_m3_gatv2_w8_selfloop_s10002_H4` | completed | 360 | -0.2684 | `978b8f6b102b` | -0.2684 | same | 18.2 min |
| `rl_m3_gatv2_w8_selfloop_s10003_H4` | completed | 140 | -0.2735 | `8a79ccc034fa` | -0.2579 | `8bd496f26ed7` | 18.2 min |
| `rl_m3_gatv2_w8_selfloop_s10004_H4` | completed | 40 | -0.3181 | `7df05ec6180e` | -0.2629 | `268089f71272` | 18.2 min |
| `rl_m3_gatv2_w8_selfloop_s10005_H4` | completed | 40 | -0.3333 | `657f964b7566` | -0.2057 | `f7d9506d917b` | 18.3 min |
| `rl_m3_gatv2_w8_selfloop_s10006_H4` | completed | 340 | -0.2641 | `ec27fb2cfd40` | -0.2612 | `95488e09458d` | 18.4 min |
| `rl_m3_gatv2_w8_selfloop_s10007_H4` | completed | 80 | -0.2697 | `49ce4c23f1ee` | -0.2487 | `bb191ad207e4` | 18.4 min |
| `rl_m3_gatv2_w8_selfloop_s10008_H4` | completed | 260 | -0.3313 | `e38ea77a653d` | -0.2884 | `2a8555754f60` | 18.3 min |
| `rl_m3_gatv2_w8_selfloop_s10009_H4` | completed | 40 | -0.3137 | `f35e703753f6` | +0.0036 | `4c46e18c4d76` | 18.4 min |
| `rl_m1_mlp_w1_s10000_H7` | completed | 180 | -0.2676 | `523f95b4f1e0` | -0.2598 | `38435eac5114` | 11.3 min |
| `rl_m1_mlp_w1_s10001_H7` | completed | 200 | -0.2607 | `5d8d28000ac0` | -0.2551 | `2391c4d20da9` | 11.3 min |
| `rl_m1_mlp_w1_s10002_H7` | completed | 320 | -0.2730 | `4c2c97c3c335` | -0.2468 | `4c8cc2df46d3` | 11.3 min |
| `rl_m1_mlp_w1_s10003_H7` | completed | 320 | -0.2760 | `6ebca191bfdd` | -0.2588 | `7bf52f85d7e3` | 11.4 min |
| `rl_m1_mlp_w1_s10004_H7` | completed | 320 | -0.2667 | `9f4688ebf44a` | -0.2656 | `699acc6e8768` | 11.9 min |
| `rl_m1_mlp_w1_s10005_H7` | completed | 320 | -0.2697 | `b69ba1b6dfdb` | -0.2325 | `8a4fcdf1990a` | 11.9 min |
| `rl_m1_mlp_w1_s10006_H7` | completed | 160 | -0.2572 | `540e151b589e` | -0.1898 | `51fe5743e83f` | 11.9 min |
| `rl_m1_mlp_w1_s10007_H7` | completed | 300 | -0.2636 | `0d39653d2b42` | -0.2584 | `c669eeb087b4` | 11.9 min |
| `rl_m1_mlp_w1_s10008_H7` | completed | 100 | -0.2658 | `beeb1c9729ae` | -0.2623 | `66d420d44677` | 11.6 min |
| `rl_m1_mlp_w1_s10009_H7` | completed | 320 | -0.2601 | `bc732d178690` | -0.2453 | `a8adb0847ad4` | 11.6 min |
| `rl_m2_mlp_w8_s10000_H6` | completed | 20 | -0.2504 | `8641736602b0` | -0.0656 | `c4f3469a729f` | 11.5 min |
| `rl_m2_mlp_w8_s10001_H6` | completed | 160 | -0.2596 | `5374e2f998e3` | -0.2310 | `269f6f468e1e` | 11.4 min |
| `rl_m2_mlp_w8_s10002_H6` | completed | 220 | -0.2595 | `6deb0b7dc083` | -0.2455 | `9eed3d93ef74` | 11.5 min |
| `rl_m2_mlp_w8_s10003_H6` | completed | 220 | -0.1620 | `4ad651a123ba` | -0.1618 | `6a2528612d29` | 11.5 min |
| `rl_m2_mlp_w8_s10004_H6` | completed | 160 | -0.2646 | `548e65bc9367` | -0.2554 | `928bbcc1f068` | 11.4 min |
| `rl_m2_mlp_w8_s10005_H6` | completed | 340 | -0.2557 | `d810499b9365` | -0.2244 | `af7a71cd48b0` | 11.5 min |
| `rl_m2_mlp_w8_s10006_H6` | completed | 360 | -0.1712 | `6cf49e7f469e` | -0.1712 | same | 11.4 min |
| `rl_m2_mlp_w8_s10007_H6` | completed | 80 | -0.2664 | `2b84466e8aac` | -0.2573 | `2e10f84dc02c` | 11.5 min |
| `rl_m2_mlp_w8_s10008_H6` | completed | 180 | -0.2532 | `9f585e081fdd` | -0.1020 | `77a7a85435c2` | 11.5 min |
| `rl_m2_mlp_w8_s10009_H6` | completed | 100 | -0.2644 | `13c4280d20e3` | -0.2423 | `c1494e4e10a3` | 11.5 min |
| `rl_m4_gatv2_gru_s10000_H1_tb` | completed | 120 | -0.2871 | `7ed3e95fdb0e` | -0.2545 | `49d079fbe2d6` | 20.7 min |
| `rl_m4_gatv2_gru_s10001_H1_tb` | completed | 220 | -0.2833 | `5c5918dac650` | -0.2706 | `c90acc31769b` | 20.7 min |
| `rl_m4_gatv2_gru_s10002_H1_tb` | completed | 80 | -0.2926 | `539010bd2182` | -0.2619 | `3d6283feacc8` | 20.7 min |
| `rl_m4_gatv2_gru_s10003_H1_tb` | completed | 280 | -0.2708 | `5503e275366b` | -0.1658 | `2b4383a6faca` | 20.7 min |
| `rl_m4_gatv2_gru_s10004_H1_tb` | completed | 120 | -0.2664 | `bd23fdaa7b54` | -0.2441 | `b184e87e5bf4` | 21.8 min |
| `rl_m4_gatv2_gru_s10005_H1_tb` | completed | 200 | -0.3349 | `aea6479a1e10` | -0.2420 | `08be1c2d1426` | 21.9 min |
| `rl_m4_gatv2_gru_s10006_H1_tb` | completed | 20 | -0.2648 | `1ca3b84f3078` | -0.2606 | `8d42f9e29637` | 21.8 min |
| `rl_m4_gatv2_gru_s10007_H1_tb` | completed | 60 | -0.2635 | `a6f9e9c84926` | -0.2628 | `55892ee81c41` | 21.6 min |
| `rl_m4_gatv2_gru_s10008_H1_tb` | completed | 280 | -0.2946 | `d2fedf3d2697` | -0.0002 | `ccc839b5105b` | 21.1 min |
| `rl_m4_gatv2_gru_s10009_H1_tb` | completed | 180 | -0.2645 | `131687e2e6fe` | -0.2606 | `7eb7cbf830d5` | 21.1 min |
| `rl_m3_gatv2_w8_s10000_H8_tb` | completed | 360 | -0.3215 | `8e7942d7acd1` | -0.3215 | same | 19.6 min |
| `rl_m3_gatv2_w8_s10001_H8_tb` | completed | 20 | -0.3267 | `7d3ec871daa2` | -0.2640 | `cdae306a4de9` | 19.3 min |
| `rl_m3_gatv2_w8_s10002_H8_tb` | completed | 240 | -0.2654 | `af443607de3e` | -0.2584 | `e2be2da99687` | 18.8 min |
| `rl_m3_gatv2_w8_s10003_H8_tb` | completed | 240 | -0.2709 | `8184e9643e3f` | -0.2653 | `991e106ef469` | 18.6 min |
| `rl_m3_gatv2_w8_s10004_H8_tb` | completed | 220 | -0.2865 | `56189e0ecef1` | -0.2668 | `b7a23649f3b4` | 18.5 min |
| `rl_m3_gatv2_w8_s10005_H8_tb` | completed | 200 | -0.2685 | `98af426d00e9` | -0.2476 | `85bdf88992dd` | 18.5 min |
| `rl_m3_gatv2_w8_s10006_H8_tb` | completed | 260 | -0.2708 | `250090912056` | -0.2376 | `d0c1856224f4` | 18.9 min |
| `rl_m3_gatv2_w8_s10007_H8_tb` | completed | 100 | -0.2817 | `6c25c9bf8ddb` | -0.2452 | `fa5454fb79f9` | 18.9 min |
| `rl_m3_gatv2_w8_s10008_H8_tb` | completed | 20 | -0.2957 | `13a3ea13a76b` | -0.1667 | `5be36367ca44` | 18.8 min |
| `rl_m3_gatv2_w8_s10009_H8_tb` | completed | 100 | -0.2898 | `490ed5533d35` | -0.2597 | `a547a673595b` | 18.8 min |
| `rl_m4_gatv2_gru_s10000_H1_g1` | collapsed | 100 | -0.2648 | `5bec4d736ff1` | +0.4058 | `05a4f63d05db` | 20.7 min |
| `rl_m4_gatv2_gru_s10001_H1_g1` | completed | 60 | -0.3026 | `ec79f45f8e5c` | -0.1653 | `88246fe06357` | 20.7 min |
| `rl_m4_gatv2_gru_s10002_H1_g1` | completed | 260 | -0.2776 | `c66d2309026b` | -0.1114 | `430b7c80b78b` | 20.9 min |
| `rl_m4_gatv2_gru_s10003_H1_g1` | completed | 240 | -0.2694 | `7b759affa4c7` | -0.2582 | `6c07cdfe40fe` | 21.0 min |
| `rl_m4_gatv2_gru_s10004_H1_g1` | completed | 40 | -0.3006 | `9341ff9c59d9` | -0.2632 | `04211e9d6289` | 21.6 min |
| `rl_m3_gatv2_w8_s10000_H8_g1` | completed | 40 | -0.2675 | `e8966e3febad` | -0.1638 | `e8fbc3d70ce0` | 19.7 min |
| `rl_m3_gatv2_w8_s10001_H8_g1` | completed | 20 | -0.3170 | `d2ae0bdb51da` | -0.1088 | `ab61bcbae1f9` | 19.9 min |
| `rl_m3_gatv2_w8_s10002_H8_g1` | completed | 100 | -0.2625 | `395be491c639` | -0.1630 | `8523e641a508` | 19.6 min |
| `rl_m3_gatv2_w8_s10003_H8_g1` | completed | 240 | -0.2574 | `ef939db1148a` | -0.1643 | `8cb33e8adab6` | 20.3 min |
| `rl_m3_gatv2_w8_s10004_H8_g1` | completed | 320 | -0.2644 | `cb6fef9beab6` | -0.1465 | `2a2cf98d34c6` | 20.3 min |
| `rl_m3_gatv2_w8_selfloop_s10000_H4_g1` | completed | 260 | -0.2662 | `706876ed1953` | -0.2503 | `2bdc0d655b68` | 20.2 min |
| `rl_m3_gatv2_w8_selfloop_s10001_H4_g1` | completed | 100 | -0.2854 | `884df1f6ef31` | -0.1453 | `b6cdff2299c4` | 20.2 min |
| `rl_m3_gatv2_w8_selfloop_s10002_H4_g1` | completed | 240 | -0.2772 | `6e755d1103d8` | -0.1658 | `bca09679cbdd` | 18.9 min |
| `rl_m3_gatv2_w8_selfloop_s10003_H4_g1` | completed | 200 | -0.2691 | `50bdaf14c82a` | -0.1637 | `764a8b9b9882` | 18.8 min |
| `rl_m3_gatv2_w8_selfloop_s10004_H4_g1` | completed | 220 | -0.2673 | `a81627d32270` | -0.2589 | `17720063b707` | 18.7 min |
| `rl_m1_mlp_w1_s10000_H7_g1` | completed | 0 | -0.1776 | `d75e5303e79c` | -0.1630 | `95ffcbe85028` | 13.0 min |
| `rl_m1_mlp_w1_s10001_H7_g1` | completed | 320 | -0.2523 | `9427262728e2` | -0.2245 | `d1534af6e4cd` | 14.1 min |
| `rl_m1_mlp_w1_s10002_H7_g1` | completed | 80 | -0.2060 | `6b315da3370a` | -0.0239 | `fe96d53884d5` | 14.4 min |
| `rl_m1_mlp_w1_s10003_H7_g1` | completed | 360 | -0.2424 | `44c277265d87` | -0.2424 | same | 14.4 min |
| `rl_m1_mlp_w1_s10004_H7_g1` | completed | 300 | -0.2685 | `0b64afad0a63` | -0.2661 | `27a6e6748b84` | 14.4 min |
| `rl_m2_mlp_w8_s10000_H6_g1` | completed | 0 | -0.1692 | `36afa4249187` | -0.1576 | `1b606dbc8bc8` | 13.0 min |
| `rl_m2_mlp_w8_s10001_H6_g1` | completed | 300 | -0.1646 | `0489914e906e` | -0.1301 | `109461107fd5` | 12.5 min |
| `rl_m2_mlp_w8_s10002_H6_g1` | completed | 60 | -0.2591 | `ccc72950316a` | -0.2083 | `b09dacef173f` | 12.7 min |
| `rl_m2_mlp_w8_s10003_H6_g1` | completed | 40 | +0.2304 | `01f298123ffa` | +0.2600 | `4b6a9041dbaa` | 12.7 min |
| `rl_m2_mlp_w8_s10004_H6_g1` | completed | 120 | -0.2468 | `d6497c622ba0` | -0.1190 | `5e88c93e137c` | 12.2 min |

- Selected checkpoint is the last one (iteration 360) in 7 runs and iteration 0 in 2 runs.
- 84 of 105 selected scores are below the CONST-QUOTA reference score -0.2631164871082077; none equals it. 14 of the 1,995 checkpoints, in 11 runs, score exactly that value.
- `rl_m4_gatv2_gru_s10000_H1_g1` is `collapsed` because its final S_val 0.40580028128799883 is above ln 1.5 = 0.4054651081081644 (Section 5.5). Labels never exclude a run; its selected checkpoint is iteration 100 (-0.2648).

Validation-only description per model and variant (not a result; no test is run on validation scores):

| Model | Variant | Runs | Mean selected S_val | Mean last S_val | Selected at it 360 |
|---|---|---|---|---|---|
| M4 | primary | 10 | -0.2935 | -0.2212 | 2 |
| M3 | primary | 10 | -0.2757 | -0.2451 | 0 |
| M3c | primary | 10 | -0.2848 | -0.2401 | 1 |
| M3-sl | primary | 10 | -0.3038 | -0.2295 | 1 |
| M1 | primary | 10 | -0.2661 | -0.2474 | 0 |
| M2 | primary | 10 | -0.2407 | -0.1957 | 1 |
| M4 | TRUNC-BOOT | 10 | -0.2822 | -0.2223 | 0 |
| M3 | TRUNC-BOOT | 10 | -0.2877 | -0.2533 | 1 |
| M4 | GAMMA-1 | 5 | -0.2830 | -0.0785 | 0 |
| M3 | GAMMA-1 | 5 | -0.2738 | -0.1493 | 0 |
| M3-sl | GAMMA-1 | 5 | -0.2730 | -0.1968 | 0 |
| M1 | GAMMA-1 | 5 | -0.2294 | -0.1840 | 1 |
| M2 | GAMMA-1 | 5 | -0.1219 | -0.0710 | 0 |

## 3. CONST-QUOTA on the validation suite (RL-33, RL-41)

Reference controller: S_val -0.2631164871082077, 21/21 valid episodes, 21/21 matching itself. A checkpoint *matches* when its approved trajectory equals the reference's on every validation episode; each replay is guarded by an exact total-reward check against frozen `run_episode`.

| Model | Variant | Role | Seeds | Seeds matching on every episode |
|---|---|---|---|---|
| M4 | primary | selected | 10 | 0 |
| M4 | primary | last finite | 10 | 0 |
| M3 | primary | selected | 10 | 0 |
| M3 | primary | last finite | 10 | 0 |
| M3c | primary | selected | 10 | 0 |
| M3c | primary | last finite | 10 | 0 |
| M3-sl | primary | selected | 10 | 0 |
| M3-sl | primary | last finite | 10 | 0 |
| M1 | primary | selected | 10 | 0 |
| M1 | primary | last finite | 10 | 0 |
| M2 | primary | selected | 10 | 0 |
| M2 | primary | last finite | 10 | 0 |
| M4 | TRUNC-BOOT | selected | 10 | 0 |
| M4 | TRUNC-BOOT | last finite | 10 | 0 |
| M3 | TRUNC-BOOT | selected | 10 | 0 |
| M3 | TRUNC-BOOT | last finite | 10 | 0 |
| M4 | GAMMA-1 | selected | 5 | 0 |
| M4 | GAMMA-1 | last finite | 5 | 0 |
| M3 | GAMMA-1 | selected | 5 | 0 |
| M3 | GAMMA-1 | last finite | 5 | 0 |
| M3-sl | GAMMA-1 | selected | 5 | 0 |
| M3-sl | GAMMA-1 | last finite | 5 | 0 |
| M1 | GAMMA-1 | selected | 5 | 0 |
| M1 | GAMMA-1 | last finite | 5 | 0 |
| M2 | GAMMA-1 | selected | 5 | 0 |
| M2 | GAMMA-1 | last finite | 5 | 0 |

- Replay guard: every checked episode is valid.
- Checkpoints matching CONST-QUOTA on every episode: 0.

- Partial matches (some episodes, not all): 10 entries: `rl_m4_gatv2_gru_s10004_H1` last finite 5/21, `rl_m3_gatv2_w8_complete_s10004_H8` selected 7/21, `rl_m1_mlp_w1_s10000_H7` last finite 1/21, `rl_m4_gatv2_gru_s10002_H1_tb` last finite 11/21, `rl_m4_gatv2_gru_s10003_H1_tb` selected 14/21, `rl_m4_gatv2_gru_s10004_H1_tb` last finite 2/21, `rl_m4_gatv2_gru_s10006_H1_tb` selected 9/21, `rl_m3_gatv2_w8_s10002_H8_tb` last finite 9/21, `rl_m4_gatv2_gru_s10000_H1_g1` selected 8/21, `rl_m4_gatv2_gru_s10004_H1_g1` last finite 14/21.

Per run and seed (matching episodes out of 21):

| Run | Selected | Last finite |
|---|---|---|
| `rl_m4_gatv2_gru_s10000_H1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10001_H1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10002_H1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10003_H1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10004_H1` | 0/21 | 5/21 |
| `rl_m4_gatv2_gru_s10005_H1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10006_H1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10007_H1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10008_H1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10009_H1` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10000_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10001_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10002_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10003_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10004_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10005_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10006_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10007_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10008_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10009_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_complete_s10000_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_complete_s10001_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_complete_s10002_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_complete_s10003_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_complete_s10004_H8` | 7/21 | 0/21 |
| `rl_m3_gatv2_w8_complete_s10005_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_complete_s10006_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_complete_s10007_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_complete_s10008_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_complete_s10009_H8` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10000_H4` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10001_H4` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10002_H4` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10003_H4` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10004_H4` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10005_H4` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10006_H4` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10007_H4` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10008_H4` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10009_H4` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10000_H7` | 0/21 | 1/21 |
| `rl_m1_mlp_w1_s10001_H7` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10002_H7` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10003_H7` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10004_H7` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10005_H7` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10006_H7` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10007_H7` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10008_H7` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10009_H7` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10000_H6` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10001_H6` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10002_H6` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10003_H6` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10004_H6` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10005_H6` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10006_H6` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10007_H6` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10008_H6` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10009_H6` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10000_H1_tb` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10001_H1_tb` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10002_H1_tb` | 0/21 | 11/21 |
| `rl_m4_gatv2_gru_s10003_H1_tb` | 14/21 | 0/21 |
| `rl_m4_gatv2_gru_s10004_H1_tb` | 0/21 | 2/21 |
| `rl_m4_gatv2_gru_s10005_H1_tb` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10006_H1_tb` | 9/21 | 0/21 |
| `rl_m4_gatv2_gru_s10007_H1_tb` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10008_H1_tb` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10009_H1_tb` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10000_H8_tb` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10001_H8_tb` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10002_H8_tb` | 0/21 | 9/21 |
| `rl_m3_gatv2_w8_s10003_H8_tb` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10004_H8_tb` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10005_H8_tb` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10006_H8_tb` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10007_H8_tb` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10008_H8_tb` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10009_H8_tb` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10000_H1_g1` | 8/21 | 0/21 |
| `rl_m4_gatv2_gru_s10001_H1_g1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10002_H1_g1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10003_H1_g1` | 0/21 | 0/21 |
| `rl_m4_gatv2_gru_s10004_H1_g1` | 0/21 | 14/21 |
| `rl_m3_gatv2_w8_s10000_H8_g1` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10001_H8_g1` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10002_H8_g1` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10003_H8_g1` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_s10004_H8_g1` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10000_H4_g1` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10001_H4_g1` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10002_H4_g1` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10003_H4_g1` | 0/21 | 0/21 |
| `rl_m3_gatv2_w8_selfloop_s10004_H4_g1` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10000_H7_g1` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10001_H7_g1` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10002_H7_g1` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10003_H7_g1` | 0/21 | 0/21 |
| `rl_m1_mlp_w1_s10004_H7_g1` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10000_H6_g1` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10001_H6_g1` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10002_H6_g1` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10003_H6_g1` | 0/21 | 0/21 |
| `rl_m2_mlp_w8_s10004_H6_g1` | 0/21 | 0/21 |

## 4. Wall time against the corrected projection

Projection: AT-E2E-5 Gate 2C per-run hours (SHA `7e19e04e…aa0d`) × 1.29, as approved. Run wall time is each run's own `wall_seconds` with 4 runs in parallel.

| Model | Variant | Runs | Mean | Min–max | Corrected projection | Ratio |
|---|---|---|---|---|---|---|
| M4 | primary | 10 | 24.9 min | 24.2–25.7 | 20.4 min | 1.22 |
| M3 | primary | 10 | 20.0 min | 17.9–23.4 | 18.7 min | 1.07 |
| M3c | primary | 10 | 18.2 min | 18.0–18.4 | 18.7 min | 0.97 |
| M3-sl | primary | 10 | 18.3 min | 18.1–18.4 | 18.7 min | 0.98 |
| M1 | primary | 10 | 11.6 min | 11.3–11.9 | 13.3 min | 0.87 |
| M2 | primary | 10 | 11.5 min | 11.4–11.5 | 12.6 min | 0.91 |
| M4 | TRUNC-BOOT | 10 | 21.2 min | 20.7–21.9 | 20.4 min | 1.04 |
| M3 | TRUNC-BOOT | 10 | 18.9 min | 18.5–19.6 | 18.7 min | 1.01 |
| M4 | GAMMA-1 | 5 | 21.0 min | 20.7–21.6 | 20.4 min | 1.03 |
| M3 | GAMMA-1 | 5 | 19.9 min | 19.6–20.3 | 18.7 min | 1.06 |
| M3-sl | GAMMA-1 | 5 | 19.4 min | 18.7–20.2 | 18.7 min | 1.04 |
| M1 | GAMMA-1 | 5 | 14.1 min | 13.0–14.4 | 13.3 min | 1.06 |
| M2 | GAMMA-1 | 5 | 12.6 min | 12.2–13.0 | 12.6 min | 1.00 |

- Sum of run wall times: 31 h 20 min (corrected projection 30 h 34 min, ratio 1.02).
- Campaign time with the launcher running: launch → shutdown 2 h 59 min; relaunch 1 → shutdown 1 h 33 min; relaunch 2 → end 3 h 47 min; total **8 h 19 min** against **7 h 38 min** expected (23.70 h × 1.29 / 4).
- Primary M4 was slowest (ratio 1.22), followed by primary M3 (1.07). Both ran first, between 17:16 and 19:10 on 2026-11-30, while Docker Desktop's VM ran and swap was in use. Every other group was between 0.87 and 1.07.
- The 8 interrupted attempts used about 1.5 h of run time in total: 4 M3-self-loop runs reached iteration 220–240 in about 12.5 min each, and 4 M2 runs reached iteration 300 in about 9.7 min each.

## 5. Incidents and reruns

| When | Incident | Effect |
|---|---|---|
| 2026-11-30 ~17:18 | Docker Desktop reopened after the launch (it had been quit for the launch); you chose to keep it running (`note_docker_running.txt`) | "Idle machine" not met until 20:15; wall time only |
| 2026-11-30 17:22–20:15 | Memory pressure: 1.29 GiB free at 17:22; swap grew from 4 to 6 GB | Wall time only |
| 2026-11-30 19:13 | JetsamEvent: macOS killed `knowledgeconstructiond` (an Apple daemon); largest process Docker's VM | No run affected |
| 2026-11-30 20:15 | Orderly macOS shutdown (`shutdown_stall_2026-11-30-201528`); reboots 21:41 and 2026-12-01 12:00 | 4 runs interrupted: M3-self-loop s10002–s10005 (`incident_2026-11-30_shutdown.txt`) |
| 2026-12-01 12:58 | Relaunch on AC power, same commit; 32 complete runs verified and skipped | 4 runs moved to `incomplete/*.attempt1`, restarted from scratch |
| 2026-12-01 14:31 | Charger unplugged at 14:31:12, then orderly shutdown (`shutdown_stall_2026-12-01-143119`); reboot 2026-12-02 10:23 | 4 runs interrupted: M2 s10006–s10009 (`incident_2026-12-01_shutdown.txt`) |
| 2026-12-02 11:25 | Relaunch on AC power, same commit; 56 complete runs verified and skipped | 4 runs moved to `incomplete/*.attempt1`, restarted from scratch |
| 2026-12-02 15:12–15:13 | CONST-QUOTA started, then stopped at your request before any checkpoint result; Mac shut down 15:15; resumed 16:10 (`note_const_quota_paused.txt`) | Only `reference.json` existed; nothing lost |

Reruns (Section 5.5 permits a rerun only after an infrastructure failure; both were shutdowns). Each interrupted attempt was moved aside, never deleted, and logged as `infrastructure_incident`:

| Interrupted attempt | Checkpoints compared | Up to iteration | Byte-identical to rerun | Same S_val |
|---|---|---|---|---|
| `rl_m2_mlp_w8_s10006_H6.attempt1` | 16 | 300 | yes | yes |
| `rl_m2_mlp_w8_s10007_H6.attempt1` | 16 | 300 | yes | yes |
| `rl_m2_mlp_w8_s10008_H6.attempt1` | 16 | 300 | yes | yes |
| `rl_m2_mlp_w8_s10009_H6.attempt1` | 16 | 300 | yes | yes |
| `rl_m3_gatv2_w8_selfloop_s10002_H4.attempt1` | 13 | 240 | yes | yes |
| `rl_m3_gatv2_w8_selfloop_s10003_H4.attempt1` | 13 | 240 | yes | yes |
| `rl_m3_gatv2_w8_selfloop_s10004_H4.attempt1` | 12 | 220 | yes | yes |
| `rl_m3_gatv2_w8_selfloop_s10005_H4.attempt1` | 12 | 220 | yes | yes |

No run failed, no run was rerun for any other reason, and no setting or test changed.

## 6. Identical trace sequences per seed

`rl.final select` compares, per training seed, every run's trace log (episode, reset seed, workload seed, attempt, trace SHA-256) across all models and variants:

| Seed | 10000 | 10001 | 10002 | 10003 | 10004 | 10005 | 10006 | 10007 | 10008 | 10009 |
|---|---|---|---|---|---|---|---|---|---|---|
| Identical | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |

## 7. Known limitations

1. N = 10 seeds, fixed; the gate is exploratory (RL-34). Validation scores here are descriptive only; the confirmatory comparisons need the held-out evaluation, which is not authorized yet.
2. The validation suite has 21 episodes. Selection on it can overfit; the held-out suite is the guard.
3. GAMMA-1 has 5 seeds per model, and TRUNC-BOOT covers M4 and M3 only, as scoped.
4. The machine was not idle for part of the first segment (Docker, swap). Results are unaffected (deterministic, and the reruns reproduced byte for byte), but those wall times are inflated.
5. CONST-QUOTA is a descriptive check of one specific degenerate policy (RL-33). A checkpoint that does not match it may still be a different near-constant policy; this check does not detect that.
6. Determinism is shown on this machine and build only (Apple M2, macOS 27.2.1, torch 2.15.0 CPU).
7. The SPEC_03 header still shows its earlier version text, as decided earlier; the version line reads 1.0.4.

## Appendix A. All 19 validation scores per run

Iterations 0, 20, …, 360. The selected one is in bold.

| Run | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 | 220 | 240 | 260 | 280 | 300 | 320 | 340 | 360 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `rl_m4_gatv2_gru_s10000_H1` | +0.2117 | -0.2631 | -0.2626 | +0.4547 | +0.6629 | +0.6377 | +0.6138 | +0.2455 | -0.1378 | +0.0953 | -0.0286 | -0.2331 | -0.2299 | -0.2160 | -0.2511 | -0.2648 | -0.2655 | -0.2777 | **-0.2842** |
| `rl_m4_gatv2_gru_s10001_H1` | +0.6315 | -0.2990 | **-0.3164** | -0.2842 | -0.2809 | -0.2757 | -0.2621 | -0.2613 | -0.2629 | -0.2638 | -0.2610 | -0.2182 | -0.2278 | -0.2724 | -0.2611 | -0.1945 | -0.1723 | -0.2482 | -0.2506 |
| `rl_m4_gatv2_gru_s10002_H1` | -0.1294 | -0.2026 | -0.1674 | -0.2554 | -0.2787 | -0.2578 | -0.2622 | -0.2676 | -0.2837 | -0.2811 | -0.2829 | -0.2825 | -0.2014 | -0.2449 | **-0.2897** | -0.2823 | -0.2703 | -0.2689 | -0.2621 |
| `rl_m4_gatv2_gru_s10003_H1` | +0.5997 | -0.2631 | -0.2631 | +0.2552 | +0.3690 | +0.7087 | -0.2631 | -0.0838 | +0.1722 | +0.2486 | -0.1040 | -0.1113 | -0.2604 | **-0.2663** | -0.0012 | -0.1926 | -0.2596 | -0.2587 | -0.2571 |
| `rl_m4_gatv2_gru_s10004_H1` | +0.5771 | -0.1931 | -0.2368 | -0.1202 | -0.2291 | -0.2310 | -0.2194 | -0.1464 | -0.1946 | -0.2129 | -0.2874 | -0.2986 | -0.3062 | **-0.3074** | -0.2948 | -0.2946 | -0.2964 | -0.2814 | -0.2956 |
| `rl_m4_gatv2_gru_s10005_H1` | +0.6888 | -0.2631 | +0.0187 | +0.0000 | +0.1161 | -0.0529 | +0.0000 | +0.0106 | +0.0095 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | **-0.3288** |
| `rl_m4_gatv2_gru_s10006_H1` | -0.2104 | +0.7159 | -0.0398 | +0.0015 | -0.1966 | -0.2501 | -0.2420 | -0.2662 | -0.2629 | -0.2700 | -0.1402 | -0.2630 | -0.2580 | -0.2644 | **-0.2748** | -0.2653 | -0.2553 | -0.2165 | -0.2520 |
| `rl_m4_gatv2_gru_s10007_H1` | -0.1412 | -0.2635 | -0.2618 | -0.2639 | +0.0000 | +0.0000 | -0.2618 | -0.1123 | -0.0707 | -0.2633 | -0.2633 | -0.2667 | **-0.2707** | -0.2677 | -0.0944 | +0.0125 | +0.0000 | +0.0058 | +0.0000 |
| `rl_m4_gatv2_gru_s10008_H1` | +0.4599 | -0.2635 | -0.2635 | -0.2635 | -0.2635 | -0.2635 | -0.2635 | -0.2635 | -0.2635 | -0.2646 | -0.2635 | -0.2638 | -0.2635 | -0.2427 | -0.2690 | **-0.2759** | -0.2731 | -0.2744 | -0.0074 |
| `rl_m4_gatv2_gru_s10009_H1` | +0.6365 | -0.2631 | -0.2636 | +0.3640 | -0.2070 | +0.2236 | +0.3152 | +0.1620 | **-0.3213** | -0.2733 | -0.2678 | -0.2728 | +0.3069 | -0.2537 | -0.1808 | -0.1081 | -0.1157 | -0.1640 | -0.2743 |
| `rl_m3_gatv2_w8_s10000_H8` | +0.5747 | -0.2635 | -0.1656 | -0.1407 | **-0.2714** | -0.2077 | -0.1288 | -0.2416 | -0.2615 | -0.0281 | -0.0227 | +0.1239 | +0.0442 | -0.0721 | -0.0164 | -0.2520 | -0.2543 | -0.2699 | -0.2639 |
| `rl_m3_gatv2_w8_s10001_H8` | +0.5748 | **-0.3246** | -0.3074 | -0.2795 | -0.2794 | -0.2488 | -0.1676 | -0.2736 | -0.2606 | -0.2619 | -0.2646 | -0.1638 | -0.2604 | -0.1781 | -0.1672 | -0.2626 | -0.2641 | -0.2622 | -0.2620 |
| `rl_m3_gatv2_w8_s10002_H8` | +0.4689 | -0.2153 | -0.2621 | -0.2620 | -0.1727 | -0.2441 | -0.1691 | -0.2616 | -0.1639 | -0.2574 | -0.1773 | -0.2579 | -0.2585 | -0.2618 | -0.2640 | -0.2575 | -0.2534 | **-0.2673** | -0.2635 |
| `rl_m3_gatv2_w8_s10003_H8` | -0.2096 | -0.1553 | **-0.2679** | -0.2556 | -0.0008 | -0.0930 | -0.0821 | -0.2614 | -0.1511 | -0.2551 | -0.2563 | -0.2562 | -0.2594 | -0.2569 | -0.2596 | -0.2626 | -0.2510 | -0.2486 | -0.2105 |
| `rl_m3_gatv2_w8_s10004_H8` | +0.6837 | +0.2458 | -0.2628 | -0.2646 | **-0.2657** | -0.0841 | -0.2275 | -0.0690 | -0.2613 | -0.2601 | -0.2631 | -0.2638 | -0.1849 | -0.2520 | -0.2613 | -0.2470 | -0.2592 | -0.2621 | -0.2596 |
| `rl_m3_gatv2_w8_s10005_H8` | -0.2631 | -0.2554 | **-0.2797** | -0.2602 | -0.2539 | -0.2496 | -0.2615 | -0.2498 | -0.1638 | -0.2448 | -0.2598 | -0.2595 | -0.2587 | -0.2612 | -0.2254 | -0.1501 | -0.1591 | -0.2701 | -0.2548 |
| `rl_m3_gatv2_w8_s10006_H8` | -0.2411 | -0.2496 | +0.0890 | +0.0468 | -0.2617 | -0.2481 | -0.2565 | -0.2602 | -0.1276 | -0.2309 | -0.2568 | -0.2651 | -0.2617 | -0.2517 | **-0.2652** | -0.2483 | -0.2541 | -0.2571 | -0.2636 |
| `rl_m3_gatv2_w8_s10007_H8` | +0.3666 | -0.2390 | -0.2657 | -0.2630 | **-0.2661** | -0.2623 | -0.2613 | -0.2625 | -0.2644 | -0.2647 | -0.2556 | -0.2583 | -0.2537 | -0.0912 | -0.2564 | +0.1049 | +0.0000 | -0.1399 | -0.1442 |
| `rl_m3_gatv2_w8_s10008_H8` | -0.2368 | -0.2779 | -0.2617 | -0.1754 | -0.2190 | -0.2657 | -0.2626 | -0.2631 | **-0.2785** | -0.2689 | -0.2738 | -0.2656 | -0.2641 | -0.2564 | -0.2646 | -0.2673 | -0.2701 | -0.2683 | -0.2666 |
| `rl_m3_gatv2_w8_s10009_H8` | -0.2016 | -0.2567 | -0.2564 | -0.2606 | -0.2599 | -0.2631 | -0.1770 | -0.2220 | -0.2591 | -0.2533 | -0.2566 | -0.2566 | -0.2534 | -0.2486 | -0.2522 | -0.2703 | -0.2591 | **-0.2703** | -0.2618 |
| `rl_m3_gatv2_w8_complete_s10000_H8` | +0.5753 | -0.2621 | -0.2557 | -0.2346 | -0.0968 | -0.0677 | -0.2562 | -0.2699 | -0.2663 | -0.2569 | -0.1949 | -0.2453 | **-0.2742** | -0.2662 | -0.2637 | -0.2687 | -0.2667 | -0.2671 | -0.2632 |
| `rl_m3_gatv2_w8_complete_s10001_H8` | +0.5747 | **-0.2940** | -0.2632 | -0.2590 | -0.2542 | -0.2627 | -0.2609 | -0.2561 | -0.2643 | -0.2596 | -0.2615 | -0.2696 | -0.1866 | +0.0627 | -0.1634 | -0.0758 | -0.0982 | +0.0789 | -0.0750 |
| `rl_m3_gatv2_w8_complete_s10002_H8` | +0.5810 | **-0.2849** | -0.2576 | -0.2617 | -0.2589 | -0.2445 | -0.2471 | -0.2485 | -0.2545 | -0.2528 | -0.2638 | -0.2637 | -0.2646 | -0.2610 | -0.1746 | -0.2645 | -0.2750 | -0.2635 | -0.2554 |
| `rl_m3_gatv2_w8_complete_s10003_H8` | -0.2258 | -0.0879 | -0.0627 | -0.0327 | +0.1503 | -0.1257 | -0.2136 | -0.1023 | -0.0532 | -0.1782 | -0.1338 | -0.1330 | -0.2209 | -0.2624 | **-0.2672** | -0.2643 | -0.2637 | -0.2625 | -0.2423 |
| `rl_m3_gatv2_w8_complete_s10004_H8` | +0.6745 | -0.1934 | -0.2643 | -0.2611 | -0.2633 | -0.2044 | -0.2506 | -0.2624 | -0.2636 | -0.2536 | -0.2621 | **-0.2794** | -0.2729 | +0.0074 | +0.0745 | +0.1067 | -0.1495 | -0.0203 | -0.2512 |
| `rl_m3_gatv2_w8_complete_s10005_H8` | -0.2631 | -0.2617 | **-0.3099** | -0.2656 | -0.2635 | -0.2547 | -0.2331 | -0.2589 | -0.2589 | -0.2627 | -0.2641 | -0.2660 | -0.2637 | -0.2656 | -0.2663 | -0.2572 | -0.2616 | -0.2644 | -0.2627 |
| `rl_m3_gatv2_w8_complete_s10006_H8` | -0.2274 | -0.1750 | +0.1790 | +0.1089 | +0.0842 | -0.1220 | -0.2637 | -0.2655 | -0.2640 | **-0.2701** | -0.2635 | -0.2691 | -0.2605 | -0.1663 | -0.1673 | -0.1656 | -0.2542 | -0.2453 | -0.2524 |
| `rl_m3_gatv2_w8_complete_s10007_H8` | +0.2744 | -0.2563 | -0.2658 | -0.2631 | -0.2611 | -0.2633 | -0.2594 | -0.2558 | -0.2623 | -0.2635 | -0.2634 | -0.2613 | -0.2407 | **-0.2722** | -0.2598 | -0.2579 | -0.2598 | -0.2600 | -0.2413 |
| `rl_m3_gatv2_w8_complete_s10008_H8` | -0.2581 | **-0.3100** | -0.0353 | -0.2114 | -0.2409 | -0.2631 | -0.2664 | -0.2642 | -0.1814 | -0.2602 | -0.2664 | -0.2684 | -0.2664 | -0.2592 | -0.2613 | -0.2639 | -0.2688 | -0.2612 | -0.2716 |
| `rl_m3_gatv2_w8_complete_s10009_H8` | -0.2023 | -0.2687 | -0.2635 | -0.2199 | -0.1609 | -0.1855 | -0.2466 | -0.2654 | -0.2040 | -0.2640 | -0.2627 | -0.2595 | -0.2528 | -0.2653 | -0.2666 | -0.2472 | -0.2509 | -0.2674 | **-0.2857** |
| `rl_m3_gatv2_w8_selfloop_s10000_H4` | +0.5754 | -0.2577 | -0.1947 | -0.0770 | +0.4323 | -0.2846 | **-0.3454** | -0.2750 | -0.2804 | -0.2963 | -0.2660 | -0.2554 | -0.2695 | -0.2469 | -0.2523 | -0.2898 | -0.3168 | -0.1591 | -0.2597 |
| `rl_m3_gatv2_w8_selfloop_s10001_H4` | +0.6449 | -0.2653 | -0.3078 | -0.2817 | -0.2691 | -0.2843 | -0.2691 | -0.2673 | -0.2642 | -0.2647 | **-0.3203** | -0.3114 | -0.2686 | -0.2313 | -0.1660 | -0.2620 | -0.1711 | -0.1720 | -0.2454 |
| `rl_m3_gatv2_w8_selfloop_s10002_H4` | +0.2254 | -0.2039 | +0.0455 | -0.2071 | -0.2582 | -0.2576 | -0.2592 | -0.2566 | -0.2626 | -0.2614 | -0.2482 | -0.2576 | -0.2610 | -0.2610 | -0.2561 | -0.2666 | -0.2590 | -0.2579 | **-0.2684** |
| `rl_m3_gatv2_w8_selfloop_s10003_H4` | +0.2855 | -0.2632 | -0.2625 | -0.2578 | -0.1228 | -0.2636 | -0.2628 | **-0.2735** | -0.2616 | -0.2624 | -0.2635 | -0.2585 | -0.2590 | -0.2553 | -0.2617 | -0.2677 | -0.2583 | -0.2579 | -0.2579 |
| `rl_m3_gatv2_w8_selfloop_s10004_H4` | +0.7068 | +0.1696 | **-0.3181** | +0.1017 | +0.0055 | -0.2560 | -0.2594 | -0.2629 | -0.2630 | -0.2600 | -0.2671 | -0.2746 | -0.2635 | -0.2663 | -0.2614 | -0.2601 | -0.2639 | -0.2621 | -0.2629 |
| `rl_m3_gatv2_w8_selfloop_s10005_H4` | -0.2628 | -0.2600 | **-0.3333** | -0.2477 | +0.0329 | -0.2504 | -0.3003 | -0.2717 | -0.2676 | -0.2664 | -0.2661 | -0.2512 | -0.3133 | -0.2637 | -0.2562 | -0.2568 | -0.2977 | -0.2768 | -0.2057 |
| `rl_m3_gatv2_w8_selfloop_s10006_H4` | -0.1130 | -0.2520 | +0.2223 | -0.1679 | -0.2265 | -0.2241 | -0.2209 | -0.2613 | -0.2345 | -0.2623 | -0.2611 | -0.2633 | -0.2508 | -0.1645 | -0.2048 | -0.2062 | -0.1649 | **-0.2641** | -0.2612 |
| `rl_m3_gatv2_w8_selfloop_s10007_H4` | +0.4911 | -0.2642 | -0.2642 | -0.2619 | **-0.2697** | -0.2680 | -0.2554 | -0.2563 | -0.2628 | -0.2547 | -0.2538 | -0.2470 | -0.0487 | +0.1041 | -0.2626 | -0.2571 | -0.2596 | -0.2302 | -0.2487 |
| `rl_m3_gatv2_w8_selfloop_s10008_H4` | -0.2591 | -0.2814 | -0.2700 | -0.2656 | -0.2642 | -0.2655 | -0.2741 | -0.2708 | -0.0968 | -0.1087 | -0.2528 | -0.2593 | -0.2559 | **-0.3313** | -0.3221 | -0.2888 | -0.3184 | -0.2800 | -0.2884 |
| `rl_m3_gatv2_w8_selfloop_s10009_H4` | -0.1929 | -0.2629 | **-0.3137** | -0.2570 | -0.2504 | -0.2723 | -0.2452 | -0.1755 | -0.1596 | +0.1324 | -0.2503 | -0.2529 | -0.2590 | -0.2584 | -0.2638 | -0.2668 | -0.2678 | -0.2605 | +0.0036 |
| `rl_m1_mlp_w1_s10000_H7` | -0.1776 | -0.1486 | -0.1125 | -0.1483 | -0.1760 | -0.2485 | -0.2601 | -0.2612 | -0.2675 | **-0.2676** | -0.2623 | -0.2578 | -0.1150 | -0.2534 | -0.2603 | -0.2534 | -0.2670 | -0.2603 | -0.2598 |
| `rl_m1_mlp_w1_s10001_H7` | +0.2893 | -0.1038 | +0.1438 | -0.1960 | -0.2456 | -0.2472 | -0.1695 | -0.1853 | -0.2332 | -0.1564 | **-0.2607** | -0.2551 | -0.2343 | -0.2323 | -0.1415 | -0.2456 | -0.2382 | -0.2308 | -0.2551 |
| `rl_m1_mlp_w1_s10002_H7` | +0.1574 | -0.0225 | -0.1022 | -0.2554 | -0.1590 | -0.2592 | -0.2481 | -0.2687 | -0.2475 | -0.2524 | -0.2575 | -0.2628 | -0.2616 | -0.2436 | -0.2474 | -0.2652 | **-0.2730** | -0.2646 | -0.2468 |
| `rl_m1_mlp_w1_s10003_H7` | +0.4852 | -0.2505 | -0.0960 | -0.1360 | -0.1172 | -0.2695 | -0.2616 | -0.2675 | -0.2506 | -0.2566 | -0.2656 | -0.2737 | -0.1524 | -0.2642 | -0.2625 | -0.2607 | **-0.2760** | -0.2747 | -0.2588 |
| `rl_m1_mlp_w1_s10004_H7` | +0.6519 | -0.0727 | -0.0225 | -0.0918 | -0.2481 | -0.2540 | -0.2580 | -0.2615 | -0.2594 | -0.2597 | -0.2578 | -0.2484 | -0.2479 | -0.2497 | -0.2621 | -0.2612 | **-0.2667** | -0.2612 | -0.2656 |
| `rl_m1_mlp_w1_s10005_H7` | +0.2978 | +0.0116 | -0.2400 | -0.2489 | -0.2550 | -0.2489 | -0.2624 | -0.1548 | -0.1756 | -0.2154 | -0.1265 | -0.0671 | -0.1083 | -0.2239 | -0.2519 | -0.2577 | **-0.2697** | -0.2547 | -0.2325 |
| `rl_m1_mlp_w1_s10006_H7` | +0.6762 | +0.7049 | -0.2122 | -0.1135 | -0.1439 | +0.2072 | -0.2532 | -0.2416 | **-0.2572** | -0.2313 | -0.2418 | -0.2403 | -0.2517 | -0.2467 | -0.2403 | -0.2495 | -0.2481 | -0.2460 | -0.1898 |
| `rl_m1_mlp_w1_s10007_H7` | +0.6628 | -0.2097 | -0.2576 | -0.2556 | -0.2573 | -0.2526 | -0.2583 | -0.2538 | -0.2568 | -0.2579 | -0.2547 | -0.2514 | -0.2576 | -0.2528 | -0.2603 | **-0.2636** | -0.2606 | -0.1715 | -0.2584 |
| `rl_m1_mlp_w1_s10008_H7` | +0.5995 | -0.1496 | -0.1137 | -0.2458 | -0.2447 | **-0.2658** | -0.2596 | -0.2624 | -0.1776 | -0.2580 | -0.1625 | -0.1810 | -0.1694 | -0.1461 | -0.2375 | -0.2606 | -0.2627 | -0.2586 | -0.2623 |
| `rl_m1_mlp_w1_s10009_H7` | +0.6718 | -0.1219 | -0.1073 | -0.1335 | -0.1275 | -0.1249 | -0.1551 | -0.2025 | -0.1951 | -0.2523 | -0.2551 | -0.2522 | -0.2391 | -0.2522 | -0.2573 | -0.2592 | **-0.2601** | -0.2600 | -0.2453 |
| `rl_m2_mlp_w8_s10000_H6` | -0.1692 | **-0.2504** | -0.1948 | +0.1570 | +0.0039 | -0.0672 | -0.1370 | -0.1314 | +0.1338 | -0.0786 | +0.0265 | -0.1599 | -0.1752 | -0.1901 | -0.1664 | -0.1657 | +0.0089 | +0.0706 | -0.0656 |
| `rl_m2_mlp_w8_s10001_H6` | +0.6238 | +0.1244 | -0.1318 | -0.0913 | -0.1349 | +0.3140 | -0.1053 | +0.1489 | **-0.2596** | -0.2507 | -0.2489 | -0.2443 | -0.2468 | -0.2513 | -0.2459 | -0.2182 | -0.1984 | -0.2154 | -0.2310 |
| `rl_m2_mlp_w8_s10002_H6` | +0.6687 | -0.0377 | +0.0785 | +0.1417 | -0.2343 | -0.1580 | -0.2576 | -0.2433 | -0.2474 | -0.2559 | -0.2542 | **-0.2595** | -0.2563 | -0.1538 | -0.2463 | -0.2567 | -0.2537 | -0.2524 | -0.2455 |
| `rl_m2_mlp_w8_s10003_H6` | +0.7011 | -0.1524 | +0.1159 | +0.1045 | +0.4023 | -0.0355 | -0.1071 | -0.0994 | -0.0356 | +0.0983 | -0.1576 | **-0.1620** | -0.1618 | -0.1618 | -0.1618 | -0.1618 | -0.1618 | -0.1618 | -0.1618 |
| `rl_m2_mlp_w8_s10004_H6` | +0.6691 | +0.5655 | -0.0345 | -0.2559 | -0.1684 | -0.2623 | -0.2570 | -0.2637 | **-0.2646** | -0.2642 | -0.2540 | -0.2350 | -0.2449 | +0.1347 | -0.2598 | -0.2599 | -0.2448 | -0.2596 | -0.2554 |
| `rl_m2_mlp_w8_s10005_H6` | +0.6387 | -0.1641 | +0.0126 | -0.1790 | -0.1741 | -0.1465 | -0.2535 | -0.2174 | -0.2073 | -0.1981 | -0.2129 | -0.1832 | -0.2374 | -0.2192 | -0.2403 | -0.2423 | -0.2487 | **-0.2557** | -0.2244 |
| `rl_m2_mlp_w8_s10006_H6` | -0.0915 | +0.6239 | +0.0801 | +0.5183 | +0.0196 | -0.0299 | -0.0130 | -0.0248 | -0.0162 | -0.0393 | -0.1471 | -0.1093 | -0.1051 | -0.1162 | -0.1231 | -0.1447 | -0.1530 | -0.1687 | **-0.1712** |
| `rl_m2_mlp_w8_s10007_H6` | +0.3695 | +0.1705 | -0.0185 | -0.1592 | **-0.2664** | -0.2412 | -0.1664 | -0.1647 | -0.1414 | -0.2488 | -0.2350 | -0.2493 | -0.2597 | -0.1563 | -0.2595 | -0.2554 | -0.2577 | -0.2605 | -0.2573 |
| `rl_m2_mlp_w8_s10008_H6` | +0.4460 | -0.1284 | -0.0433 | -0.1673 | -0.1554 | -0.2329 | -0.2432 | -0.2261 | -0.2271 | **-0.2532** | -0.2489 | -0.1422 | -0.1348 | -0.0746 | -0.0890 | -0.2369 | -0.1949 | -0.0520 | -0.1020 |
| `rl_m2_mlp_w8_s10009_H6` | +0.5562 | +0.2772 | +0.0388 | -0.1233 | -0.1196 | **-0.2644** | -0.1141 | -0.2205 | +0.1341 | +0.1500 | +0.1491 | +0.1502 | +0.1309 | +0.1495 | -0.2442 | -0.2488 | -0.2347 | -0.2234 | -0.2423 |
| `rl_m4_gatv2_gru_s10000_H1_tb` | +0.2117 | -0.2642 | -0.2663 | -0.2631 | -0.2635 | +0.2442 | **-0.2871** | -0.2642 | -0.2668 | -0.2650 | -0.2642 | -0.2641 | -0.2655 | -0.2663 | -0.2657 | -0.2676 | -0.2685 | -0.2439 | -0.2545 |
| `rl_m4_gatv2_gru_s10001_H1_tb` | +0.6315 | -0.2581 | -0.2408 | -0.2791 | -0.2705 | -0.2413 | -0.2640 | -0.2529 | -0.2524 | -0.2559 | -0.2642 | **-0.2833** | -0.2732 | -0.2549 | -0.2546 | -0.2628 | -0.2426 | -0.2572 | -0.2706 |
| `rl_m4_gatv2_gru_s10002_H1_tb` | -0.1294 | -0.2519 | -0.1127 | +0.0408 | **-0.2926** | -0.2628 | -0.2752 | -0.2573 | -0.2855 | -0.2495 | -0.2572 | -0.2585 | -0.2615 | -0.2649 | -0.2585 | -0.2580 | -0.2571 | -0.2581 | -0.2619 |
| `rl_m4_gatv2_gru_s10003_H1_tb` | +0.5997 | -0.2618 | -0.2674 | -0.2631 | -0.2621 | +0.2312 | -0.2624 | -0.2631 | -0.2600 | -0.2638 | -0.2627 | -0.2627 | -0.2632 | -0.2631 | **-0.2708** | -0.2666 | -0.2628 | -0.2654 | -0.1658 |
| `rl_m4_gatv2_gru_s10004_H1_tb` | +0.5771 | +0.0737 | -0.2626 | -0.2654 | -0.2453 | -0.2643 | **-0.2664** | -0.2012 | -0.2270 | -0.2486 | -0.2212 | -0.2611 | -0.2637 | -0.2520 | -0.2600 | -0.2603 | -0.2584 | -0.2640 | -0.2441 |
| `rl_m4_gatv2_gru_s10005_H1_tb` | +0.6888 | -0.2583 | -0.2928 | -0.2634 | -0.2659 | -0.2509 | -0.2636 | -0.2827 | -0.3102 | -0.1585 | **-0.3349** | -0.3238 | -0.2962 | -0.2980 | -0.2823 | -0.2866 | -0.2833 | -0.3130 | -0.2420 |
| `rl_m4_gatv2_gru_s10006_H1_tb` | -0.2104 | **-0.2648** | -0.2561 | -0.2635 | -0.2635 | -0.2635 | -0.2635 | -0.2635 | -0.2635 | -0.2635 | -0.2635 | -0.2606 | -0.2639 | -0.2461 | -0.2533 | -0.2586 | -0.2578 | -0.2595 | -0.2606 |
| `rl_m4_gatv2_gru_s10007_H1_tb` | -0.1412 | -0.2453 | -0.2628 | **-0.2635** | -0.2635 | -0.2635 | -0.2616 | -0.2612 | -0.2626 | -0.2624 | -0.2635 | -0.2635 | -0.2635 | -0.2630 | -0.2632 | -0.2625 | -0.2605 | -0.2628 | -0.2628 |
| `rl_m4_gatv2_gru_s10008_H1_tb` | +0.4599 | -0.2635 | -0.2635 | -0.2642 | -0.2046 | -0.2635 | -0.2635 | -0.2638 | -0.2678 | -0.2615 | -0.2695 | -0.2667 | -0.2675 | -0.2682 | **-0.2946** | -0.2557 | -0.2501 | -0.0002 | -0.0002 |
| `rl_m4_gatv2_gru_s10009_H1_tb` | +0.6365 | -0.2638 | -0.2635 | +0.5312 | +0.0603 | -0.2578 | +0.2829 | +0.2068 | +0.3185 | **-0.2645** | -0.2594 | -0.2374 | -0.1133 | -0.2502 | -0.2621 | -0.2608 | -0.2624 | -0.2605 | -0.2606 |
| `rl_m3_gatv2_w8_s10000_H8_tb` | +0.5747 | -0.2562 | -0.1384 | -0.1754 | -0.1228 | -0.2287 | -0.2521 | -0.2590 | -0.2618 | -0.2624 | -0.2635 | -0.2631 | -0.2955 | -0.2760 | -0.2803 | -0.2828 | -0.3048 | -0.3006 | **-0.3215** |
| `rl_m3_gatv2_w8_s10001_H8_tb` | +0.5748 | **-0.3267** | -0.3153 | -0.1834 | -0.2428 | -0.2413 | -0.2267 | -0.2610 | -0.2492 | -0.2576 | -0.2662 | -0.2671 | -0.2632 | -0.2597 | -0.2677 | -0.2639 | -0.2613 | -0.2606 | -0.2640 |
| `rl_m3_gatv2_w8_s10002_H8_tb` | +0.4689 | +0.1256 | -0.2530 | -0.2423 | -0.2534 | -0.2547 | -0.2553 | -0.2208 | -0.2423 | -0.2489 | -0.2565 | -0.2614 | **-0.2654** | -0.2621 | -0.2651 | -0.2652 | -0.2588 | -0.2611 | -0.2584 |
| `rl_m3_gatv2_w8_s10003_H8_tb` | -0.2096 | -0.1796 | -0.2639 | -0.2600 | -0.2620 | -0.2631 | -0.2519 | -0.2639 | -0.2621 | -0.2641 | -0.2657 | -0.0910 | **-0.2709** | -0.2636 | -0.2635 | -0.2508 | -0.2636 | -0.2624 | -0.2653 |
| `rl_m3_gatv2_w8_s10004_H8_tb` | +0.6837 | +0.1891 | -0.2431 | -0.2529 | -0.2639 | -0.2176 | -0.2553 | -0.2288 | -0.2638 | -0.2612 | -0.2544 | **-0.2865** | -0.2659 | -0.2475 | -0.2426 | -0.1836 | -0.0014 | +0.0298 | -0.2668 |
| `rl_m3_gatv2_w8_s10005_H8_tb` | -0.2631 | -0.2553 | -0.2652 | -0.2562 | -0.2150 | -0.2414 | -0.2601 | -0.2527 | -0.2620 | -0.2611 | **-0.2685** | -0.2671 | -0.2647 | -0.2631 | -0.2587 | -0.2463 | -0.2448 | -0.2257 | -0.2476 |
| `rl_m3_gatv2_w8_s10006_H8_tb` | -0.2411 | -0.1612 | +0.2141 | -0.2171 | -0.2679 | -0.2667 | -0.2437 | -0.1714 | -0.1755 | -0.2577 | -0.1296 | -0.1731 | -0.1336 | **-0.2708** | -0.1963 | -0.2568 | -0.2524 | -0.2542 | -0.2376 |
| `rl_m3_gatv2_w8_s10007_H8_tb` | +0.3666 | -0.2621 | -0.2629 | -0.2626 | -0.2635 | **-0.2817** | -0.2495 | -0.2424 | -0.2570 | -0.2592 | -0.2429 | -0.2390 | -0.1519 | -0.1431 | -0.2026 | -0.2181 | -0.2220 | -0.1786 | -0.2452 |
| `rl_m3_gatv2_w8_s10008_H8_tb` | -0.2368 | **-0.2957** | -0.2650 | -0.2646 | -0.1981 | -0.2624 | -0.1509 | -0.2703 | -0.0639 | +0.0139 | -0.1065 | -0.1005 | -0.1377 | -0.2681 | -0.2601 | -0.2697 | -0.2674 | -0.2062 | -0.1667 |
| `rl_m3_gatv2_w8_s10009_H8_tb` | -0.2016 | -0.2446 | -0.2626 | -0.2615 | -0.2559 | **-0.2898** | -0.2587 | -0.2587 | -0.2572 | -0.2605 | -0.2577 | -0.2552 | -0.2482 | -0.2578 | -0.2529 | -0.2572 | -0.2573 | -0.2676 | -0.2597 |
| `rl_m4_gatv2_gru_s10000_H1_g1` | +0.2117 | -0.2635 | -0.2629 | -0.2639 | -0.2374 | **-0.2648** | -0.2074 | -0.0145 | -0.1752 | +0.6611 | +0.1924 | +0.6921 | +0.6491 | +0.5884 | +0.6050 | +0.5550 | +0.5576 | +0.5046 | +0.4058 |
| `rl_m4_gatv2_gru_s10001_H1_g1` | +0.6315 | +0.0000 | -0.0636 | **-0.3026** | -0.2892 | -0.2193 | +0.1141 | -0.1780 | -0.0635 | -0.1943 | +0.1313 | +0.1172 | +0.1274 | -0.0620 | -0.0393 | +0.2600 | +0.2483 | -0.0090 | -0.1653 |
| `rl_m4_gatv2_gru_s10002_H1_g1` | -0.1294 | -0.1330 | +0.1410 | +0.1156 | +0.0321 | -0.2635 | -0.2544 | -0.2185 | -0.2685 | -0.2561 | +0.2930 | +0.0607 | +0.3618 | **-0.2776** | -0.2550 | -0.2612 | -0.2549 | -0.2506 | -0.1114 |
| `rl_m4_gatv2_gru_s10003_H1_g1` | +0.5997 | -0.2631 | -0.2631 | -0.2631 | +0.5995 | +0.1868 | +0.7123 | +0.7125 | +0.7173 | +0.5311 | +0.3611 | +0.0708 | **-0.2694** | -0.2620 | -0.2583 | -0.2657 | -0.2594 | -0.2609 | -0.2582 |
| `rl_m4_gatv2_gru_s10004_H1_g1` | +0.5771 | -0.2234 | **-0.3006** | +0.1466 | +0.0910 | -0.2483 | -0.2658 | -0.2631 | -0.2634 | -0.2634 | -0.2642 | -0.2672 | -0.2650 | -0.2634 | -0.2639 | -0.2643 | -0.2635 | -0.2632 | -0.2632 |
| `rl_m3_gatv2_w8_s10000_H8_g1` | +0.5747 | -0.0637 | **-0.2675** | -0.2482 | -0.2590 | -0.2463 | -0.1946 | -0.2028 | -0.2638 | -0.1649 | -0.1635 | +0.1086 | -0.1954 | -0.1640 | -0.2566 | -0.2498 | -0.2630 | -0.2005 | -0.1638 |
| `rl_m3_gatv2_w8_s10001_H8_g1` | +0.5748 | **-0.3170** | -0.2968 | -0.2651 | -0.1743 | +0.2563 | +0.3534 | -0.1628 | -0.1772 | -0.1567 | -0.1433 | -0.1639 | -0.1684 | -0.1316 | -0.1728 | -0.1554 | -0.1597 | -0.1103 | -0.1088 |
| `rl_m3_gatv2_w8_s10002_H8_g1` | +0.4689 | -0.2535 | -0.2511 | -0.2616 | -0.2600 | **-0.2625** | -0.2534 | -0.1759 | -0.1666 | -0.2619 | -0.1635 | -0.1621 | -0.1610 | -0.1670 | -0.1048 | -0.1534 | -0.1537 | -0.1587 | -0.1630 |
| `rl_m3_gatv2_w8_s10003_H8_g1` | -0.2096 | -0.2522 | -0.1827 | -0.1433 | -0.1769 | -0.2538 | -0.1634 | -0.1672 | -0.1647 | -0.1769 | -0.1854 | -0.1783 | **-0.2574** | -0.2467 | -0.1645 | -0.1663 | -0.1638 | -0.1636 | -0.1643 |
| `rl_m3_gatv2_w8_s10004_H8_g1` | +0.6837 | +0.2506 | -0.1623 | -0.1245 | -0.2558 | -0.1380 | -0.0972 | -0.1378 | -0.1732 | -0.1723 | -0.2615 | -0.2583 | -0.1607 | -0.1940 | -0.1599 | -0.2635 | **-0.2644** | -0.2532 | -0.1465 |
| `rl_m3_gatv2_w8_selfloop_s10000_H4_g1` | +0.5754 | -0.2437 | -0.2420 | +0.1912 | +0.6432 | +0.6008 | +0.5973 | -0.2460 | +0.1011 | -0.0292 | -0.1046 | -0.2263 | -0.2498 | **-0.2662** | +0.1270 | -0.1375 | +0.1244 | -0.2540 | -0.2503 |
| `rl_m3_gatv2_w8_selfloop_s10001_H4_g1` | +0.6449 | -0.2671 | -0.2692 | -0.2652 | -0.2616 | **-0.2854** | +0.1202 | -0.2628 | -0.2622 | -0.2569 | -0.2253 | -0.1670 | -0.1697 | +0.0618 | -0.1669 | -0.1823 | -0.1680 | -0.1691 | -0.1453 |
| `rl_m3_gatv2_w8_selfloop_s10002_H4_g1` | +0.2254 | -0.2707 | +0.4914 | +0.0122 | -0.2597 | -0.2631 | -0.2633 | -0.0360 | -0.2639 | -0.2580 | -0.2510 | -0.2621 | **-0.2772** | -0.2660 | -0.2571 | -0.2660 | -0.1667 | -0.1654 | -0.1658 |
| `rl_m3_gatv2_w8_selfloop_s10003_H4_g1` | +0.2855 | -0.2617 | -0.2570 | -0.2591 | +0.1234 | -0.2596 | +0.2013 | +0.1299 | -0.2676 | -0.2688 | **-0.2691** | -0.2668 | -0.2647 | -0.2609 | -0.2647 | -0.2447 | -0.1618 | -0.1618 | -0.1637 |
| `rl_m3_gatv2_w8_selfloop_s10004_H4_g1` | +0.7068 | -0.2081 | -0.1383 | -0.2103 | -0.2356 | -0.2436 | -0.2268 | -0.2422 | -0.2616 | -0.2577 | -0.2298 | **-0.2673** | -0.2382 | -0.1659 | -0.1691 | -0.2474 | -0.2477 | -0.2638 | -0.2589 |
| `rl_m1_mlp_w1_s10000_H7_g1` | **-0.1776** | -0.0662 | +0.0783 | -0.1602 | -0.1636 | -0.1628 | -0.1029 | -0.0865 | -0.1483 | -0.1572 | -0.1615 | -0.1479 | -0.1490 | -0.1384 | +0.0087 | -0.1488 | +0.0098 | -0.1429 | -0.1630 |
| `rl_m1_mlp_w1_s10001_H7_g1` | +0.2893 | +0.1246 | -0.1792 | -0.1633 | -0.1365 | -0.0116 | +0.5366 | +0.2174 | -0.0280 | +0.1694 | +0.0261 | -0.1164 | -0.2277 | -0.0858 | -0.2254 | -0.2361 | **-0.2523** | -0.2431 | -0.2245 |
| `rl_m1_mlp_w1_s10002_H7_g1` | +0.1574 | +0.6852 | -0.1608 | -0.1542 | **-0.2060** | -0.1798 | +0.2938 | -0.0786 | +0.4462 | -0.0130 | +0.3842 | -0.1610 | -0.1978 | -0.1816 | +0.0562 | -0.1140 | -0.1120 | +0.0523 | -0.0239 |
| `rl_m1_mlp_w1_s10003_H7_g1` | +0.4852 | +0.6661 | -0.0438 | -0.1534 | +0.6825 | -0.1234 | -0.1869 | -0.1848 | -0.1555 | -0.1703 | -0.1668 | -0.1644 | -0.1717 | -0.1452 | -0.1622 | -0.1088 | -0.1380 | -0.1489 | **-0.2424** |
| `rl_m1_mlp_w1_s10004_H7_g1` | +0.6519 | +0.2118 | -0.2487 | -0.2584 | -0.2346 | -0.1012 | -0.1388 | -0.2603 | -0.2576 | -0.2325 | -0.1829 | -0.1188 | -0.2315 | -0.2477 | -0.2598 | **-0.2685** | -0.2399 | -0.2615 | -0.2661 |
| `rl_m2_mlp_w8_s10000_H6_g1` | **-0.1692** | -0.1675 | +0.0416 | -0.0306 | -0.0265 | -0.1477 | +0.6954 | +0.3671 | -0.1045 | -0.1392 | -0.0469 | +0.6393 | +0.6654 | +0.1323 | +0.1158 | +0.0605 | -0.1593 | +0.0397 | -0.1576 |
| `rl_m2_mlp_w8_s10001_H6_g1` | +0.6238 | +0.1181 | +0.1507 | +0.1440 | +0.1571 | +0.3249 | +0.1883 | -0.0683 | -0.0842 | -0.1547 | -0.1547 | -0.0940 | -0.0987 | -0.1377 | -0.1635 | **-0.1646** | -0.1642 | -0.1620 | -0.1301 |
| `rl_m2_mlp_w8_s10002_H6_g1` | +0.6687 | +0.0982 | -0.2481 | **-0.2591** | -0.1594 | -0.1524 | -0.2240 | -0.2137 | -0.2328 | -0.1571 | -0.1414 | -0.0122 | +0.1029 | -0.1475 | -0.1408 | -0.2251 | -0.1393 | -0.2216 | -0.2083 |
| `rl_m2_mlp_w8_s10003_H6_g1` | +0.7011 | +0.6763 | **+0.2304** | +0.6782 | +0.6208 | +0.3619 | +0.2752 | +0.2714 | +0.3808 | +0.3808 | +0.3756 | +0.2642 | +0.2650 | +0.2731 | +0.2729 | +0.3137 | +0.4996 | +0.4796 | +0.2600 |
| `rl_m2_mlp_w8_s10004_H6_g1` | +0.6691 | +0.6113 | -0.2206 | +0.6242 | -0.0548 | -0.1039 | **-0.2468** | -0.1240 | -0.1289 | -0.1035 | -0.0731 | -0.2018 | -0.2011 | -0.2064 | -0.0667 | -0.1325 | -0.1330 | -0.2313 | -0.1190 |

Full-precision values are in `gate2c_selection.json` and each run's `summary.json`.
