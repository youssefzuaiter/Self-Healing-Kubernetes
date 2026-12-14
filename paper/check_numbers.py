"""Recompute the paper's key numbers from the result files and compare them.

Run from the repository root:

    python3 -I paper/check_numbers.py

Each line prints a check ID (matching paper/NUMBERS_TO_CHECK.md), the value the paper
states, the value recomputed from the files, and OK or DIFFERS. It reads JSON files only;
it trains, evaluates and writes nothing. Standard library only.

This script was written by the AI assistant. It shows that the paper matches the result
files. It does not show that the result files are right; the tests and gate audits cover
that.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path.cwd()
G2C = ROOT / "results/gate2c"
G3A = ROOT / "results/stage3/gate3a"
G3B = ROOT / "results/stage3/gate3b"
POD = ROOT / "results/stage3/podseconds"
ALL33 = Path.home() / "rl_autoscaler_artifacts/gate2b_diagnostic/all33/all33_results.json"

MODELS = {
    "m1_mlp_w1": "M1",
    "m2_mlp_w8": "M2",
    "m3_gatv2_w8": "M3",
    "m3_gatv2_w8_selfloop": "M3-self-loop",
    "m4_gatv2_gru": "M4",
    "m3_gatv2_w8_complete": "M3-complete",
}
RULES = {"sim_hpa": "sim_hpa", "tuned_reactive_threshold": "threshold rule"}

failures = 0


def load(path: Path):
    with path.open() as f:
        return json.load(f)


def check(cid: str, label: str, paper: str, actual: str) -> None:
    global failures
    ok = paper == actual
    failures += 0 if ok else 1
    status = "OK" if ok else "DIFFERS"
    print(f"{cid:<5} {status:<8} {label}")
    print(f"      paper: {paper}")
    if not ok:
        print(f"      files: {actual}")


def section(title: str) -> None:
    print(f"\n=== {title}")


def signed(x: float, nd: int = 4) -> str:
    s = f"{x:+.{nd}f}"
    return s.replace("-", "−")


def interval(mean: float, ci: list[float], nd: int = 4) -> str:
    return f"{signed(mean, nd)} [{signed(ci[0], nd)}, {signed(ci[1], nd)}]"


def comma(x: float, nd: int = 0) -> str:
    return f"{x:,.{nd}f}"


T975_DF9 = 2.2621571627982  # Student t, 97.5th percentile, 9 degrees of freedom (n = 10)


def t_interval(values: list[float]) -> tuple[float, list[float]]:
    """Mean and 95% t-interval, recomputed here rather than read from the analysis file."""
    assert len(values) == 10
    m = statistics.fmean(values)
    h = T975_DF9 * statistics.stdev(values) / math.sqrt(len(values))
    return m, [m - h, m + h]


# ---------------------------------------------------------------- Stage 2 held-out
analysis = load(G2C / "gate2c_analysis.json")
heldout = load(G2C / "heldout_results.json")
rows = heldout["rows"]
canon = [r for r in rows if r["trace_id"].startswith("CANON-")]

static_cost = {r["trace_id"]: r["cost"] for r in canon if r["controller"] == "static"}


def per_controller_means(selector) -> dict:
    """Mean over the 7 canonical traces of each metric, for rows chosen by selector."""
    out = {}
    groups = defaultdict(list)
    for r in canon:
        key = selector(r)
        if key is not None:
            groups[key].append(r)
    for key, rs in groups.items():
        w = [r["metrics"]["weighted_cost_sums"] for r in rs]
        out[key] = {
            "n": len(rs),
            "S": statistics.fmean(math.log(r["cost"] / static_cost[r["trace_id"]]) for r in rs),
            "total": statistics.fmean(x["total_cost"] for x in w),
            "slo_fail": statistics.fmean(x["slo_violation"] + x["failure_cost"] for x in w),
            "resource": statistics.fmean(x["resource_cost"] for x in w),
            "pods": statistics.fmean(r["metrics"]["total_pod_seconds"] for r in rs),
            "overrides": statistics.fmean(
                r["metrics"]["shield_arbitration_override_count"] for r in rs
            ),
        }
    return out


baselines = per_controller_means(
    lambda r: r["controller"] if not r["controller"].startswith("rl_") else None
)
by_seed = per_controller_means(
    lambda r: (r["model_id"], r["training_seed"])
    if r["controller"].startswith("rl_") and r["role"] == "selected" and r["variant"] == "primary"
    else None
)
learned = {}
for m in MODELS:
    seeds = [v for (mid, _), v in by_seed.items() if mid == m]
    learned[m] = {k: statistics.fmean(s[k] for s in seeds) for k in seeds[0] if k != "n"}
    learned[m]["seeds"] = len(seeds)

section("A. Headline claims (abstract, Sections 1 and 8)")

bc = analysis["baseline_comparison"]
ends = analysis["endpoints_canonical"]
base_ends = analysis["baseline_endpoints_canonical"]
recomputed = {}
for m in MODELS:
    for b, b_score in base_ends.items():
        seeds = sorted(ends[m]["per_seed"])
        recomputed[(m, b)] = t_interval([ends[m]["per_seed"][s] - b_score for s in seeds])
above = sum(1 for _, ci in recomputed.values() if ci[0] > 0)
check("A1", "Baseline intervals above zero (recomputed from per-seed scores)", "18 of 18",
      f"{above} of {len(recomputed)}")

lo_pods = min(v["pods"] for v in learned.values())
hi_pods = max(v["pods"] for v in learned.values())
check("A2", "Learned models' pod-seconds per episode (range)", "41,078–50,164",
      f"{comma(lo_pods)}–{comma(hi_pods)}")
check("A3", "Scaling rules' pod-seconds (sim_hpa, threshold rule)", "28,278, 28,970",
      f"{comma(baselines['sim_hpa']['pods'])}, {comma(baselines['tuned_reactive_threshold']['pods'])}")
rule_pods = [baselines[k]["pods"] for k in RULES]
check("A4", "Extra pod-seconds over the rules (range)", "42–77%",
      f"{100 * (lo_pods / max(rule_pods) - 1):.0f}–{100 * (hi_pods / min(rule_pods) - 1):.0f}%")
worst = max(
    abs(v["slo_fail"] - baselines[k]["slo_fail"]) / baselines[k]["slo_fail"]
    for v in learned.values()
    for k in RULES
)
check("A5", "Largest SLO + failure gap, any model vs any rule", "within 2%",
      "within 2%" if worst < 0.02 else f"{100 * worst:.2f}%")

pod = load(POD / "stage3_podseconds.json")
thr_pods = pod["references"]["tuned_reactive_threshold"]["means"]["pod_seconds"]
hpa_pods = pod["references"]["sim_hpa"]["means"]["pod_seconds"]
run_pods = [r["means"]["pod_seconds"] for r in pod["runs"]]
check("A6", "Stage 3 runs using more pods than the threshold rule", "28 of 30",
      f"{sum(p > thr_pods for p in run_pods)} of {len(run_pods)}")

sel = load(G3B / "gate3b_selection.json")
ex = sel["exit_rule"]
check("A7", "Lead arm mean, threshold, and miss", "−0.3253, −0.3775, 0.052",
      f"{signed(ex['primary_mean'])}, {signed(ex['threshold'])}, "
      f"{ex['primary_mean'] - ex['threshold']:.3f}".replace("+", ""))

section("B. Section 5 and Table 1 (held-out, canonical suite)")

check("B1", "M4 − sim_hpa, 95% interval (recomputed)", "+0.1626 [+0.1229, +0.2023]",
      interval(*recomputed[("m4_gatv2_gru", "sim_hpa")]))
check("B2", "M4 − static, 95% interval (recomputed)", "+0.0883 [+0.0486, +0.1279]",
      interval(*recomputed[("m4_gatv2_gru", "static")]))

paper_S = {"static": "0.0000", "sim_hpa": "−0.0744", "tuned_reactive_threshold": "−0.0766",
           "m1_mlp_w1": "+0.1529", "m2_mlp_w8": "+0.1641", "m3_gatv2_w8": "+0.1372",
           "m3_gatv2_w8_selfloop": "+0.0898", "m4_gatv2_gru": "+0.0883",
           "m3_gatv2_w8_complete": "+0.1074"}
got_S = dict(analysis["baseline_endpoints_canonical"])
got_S.update({m: analysis["endpoints_canonical"][m]["mean"] for m in MODELS})
fmt_S = {k: ("0.0000" if k == "static" else signed(v)) for k, v in got_S.items()}
check("B3", "Table 1, column S (9 controllers)", " ".join(paper_S[k] for k in paper_S),
      " ".join(fmt_S[k] for k in paper_S))

paper_gen = {"sim_hpa": "−0.0450", "tuned_reactive_threshold": "−0.0493",
             "m1_mlp_w1": "+0.0007", "m2_mlp_w8": "+0.0046", "m3_gatv2_w8": "−0.0060",
             "m3_gatv2_w8_selfloop": "−0.0026", "m4_gatv2_gru": "−0.0208",
             "m3_gatv2_w8_complete": "−0.0029"}
got_gen = dict(analysis["baseline_endpoints_generalization"])
got_gen.update({m: analysis["endpoints_generalization"][m]["mean"] for m in MODELS})
check("B4", "Table 1, column S_gen (8 controllers)", " ".join(paper_gen.values()),
      " ".join(signed(got_gen[k]) for k in paper_gen))

table1 = {  # paper's Table 1: total, SLO+failure, resource, pod-s, overrides
    "static": "1,885.1 1,827.3 57.9 16,200 0.0",
    "sim_hpa": "1,684.8 1,580.6 101.0 28,278 107.4",
    "tuned_reactive_threshold": "1,679.1 1,573.0 103.5 28,970 119.3",
    "m1_mlp_w1": "1,740.3 1,560.5 177.8 49,788 353.3",
    "m2_mlp_w8": "1,763.1 1,583.3 179.2 50,164 355.9",
    "m3_gatv2_w8": "1,730.0 1,553.9 174.8 48,942 238.8",
    "m3_gatv2_w8_selfloop": "1,730.3 1,580.8 146.7 41,078 163.0",
    "m4_gatv2_gru": "1,728.9 1,572.0 155.6 43,573 232.9",
    "m3_gatv2_w8_complete": "1,733.6 1,567.6 164.2 45,971 205.4",
    "const_quota_reference": "1,746.4 1,566.9 179.0 50,125 355.0",
}
for i, (k, paper_row) in enumerate(table1.items(), start=1):
    v = baselines.get(k) or learned[k]
    got = (f"{comma(v['total'], 1)} {comma(v['slo_fail'], 1)} {v['resource']:.1f} "
           f"{comma(v['pods'])} {v['overrides']:.1f}")
    name = MODELS.get(k) or RULES.get(k) or k
    check(f"B5.{i}", f"Table 1 row {name}: total, SLO+fail, resource, pod-s, overrides",
          paper_row, got)

const_trace = "CANON-constant"
hpa_c = next(r["cost"] for r in canon if r["controller"] == "sim_hpa" and r["trace_id"] == const_trace)
thr_c = next(r["cost"] for r in canon
             if r["controller"] == "tuned_reactive_threshold" and r["trace_id"] == const_trace)
learned_const = []
for m in MODELS:
    learned_const.append(statistics.fmean(
        r["cost"] for r in canon
        if r["trace_id"] == const_trace and r.get("model_id") == m
        and r["role"] == "selected" and r["variant"] == "primary"))
check("B6", "Constant trace cost: static; rules; learned (range)", "57.9; 52.5, 52.5; 129–180",
      f"{static_cost[const_trace]:.1f}; {hpa_c:.1f}, {thr_c:.1f}; "
      f"{min(learned_const):.0f}–{max(learned_const):.0f}")

contrib = {}
for t in static_cost:
    m4 = [math.log(r["cost"]) for r in canon
          if r["trace_id"] == t and r.get("model_id") == "m4_gatv2_gru"
          and r["role"] == "selected" and r["variant"] == "primary"]
    hpa = next(r["cost"] for r in canon if r["controller"] == "sim_hpa" and r["trace_id"] == t)
    contrib[t] = statistics.fmean(m4) - math.log(hpa)
total_gap = sum(contrib.values())
share_const = 100 * contrib["CANON-constant"] / total_gap
share_flash = 100 * contrib["CANON-flash_crowd"] / total_gap
# The paper says "about 75%", so this one is judged within one point, not to the digit.
check("B7", "Share of S(M4) − S(sim_hpa): constant trace (about), flash crowd",
      "about 75%, 14%",
      ("about 75%" if abs(share_const - 75) < 1 else f"{share_const:.1f}%")
      + f", {share_flash:.0f}%")
print(f"      (files, unrounded: constant {share_const:.1f}%, flash crowd {share_flash:.1f}%)")

cq = baselines["const_quota_reference"]
check("B8", "CONST-QUOTA canonical score", "+0.1542", signed(cq["S"]))
gaps = sorted(100 * (1 - cq["slo_fail"] / baselines[k]["slo_fail"]) for k in RULES)
check("B9", "CONST-QUOTA SLO + failure below the rules by", "0.4% and 0.9%",
      f"{gaps[0]:.1f}% and {gaps[1]:.1f}%")
check("B10", "CONST-QUOTA pod-seconds over sim_hpa", "77%",
      f"{100 * (cq['pods'] / baselines['sim_hpa']['pods'] - 1):.0f}%")
share = [learned[m]["pods"] / cq["pods"] for m in MODELS]
check("B11", "Learned pod-seconds as a share of CONST-QUOTA's", "82% and 100%",
      f"{100 * min(share):.0f}% and {100 * max(share):.0f}%")
all60 = [v for m in MODELS for v in analysis["endpoints_canonical"][m]["per_seed"].values()]
check("B12", "Selected canonical scores worse than CONST-QUOTA's", "14 of 60",
      f"{sum(v > cq['S'] for v in all60)} of {len(all60)}")
finals = [e for e in analysis["const_quota"] if "reference" not in e]  # drop the reference itself
n_match = sum(e["matches_on_every_episode"] for e in finals)
check("B13", "Final checkpoints matching CONST-QUOTA on every held-out episode", "none",
      "none" if n_match == 0 else f"{n_match} of {len(finals)}")

pf = {x["contrast"]: x for x in analysis["primary_family"]}
for cid, name, a, b, paper, sign in (
    ("B14", "D_msg", "m3_gatv2_w8", "m3_gatv2_w8_selfloop",
     "+0.0474 [+0.0084, +0.0864], Holm p = 0.023, 9 of 10 seeds", 1),
    ("B15", "D_rec", "m4_gatv2_gru", "m3_gatv2_w8",
     "−0.0489 [−0.0827, −0.0152], Holm p = 0.019, 9 of 10 seeds", -1),
):
    seeds = sorted(ends[a]["per_seed"])
    diffs = [ends[a]["per_seed"][s] - ends[b]["per_seed"][s] for s in seeds]
    agree = sum(1 for v in diffs if sign * v > 0)
    # The Holm-adjusted p is read from the analysis file; the rest is recomputed here.
    check(cid, f"{name}: mean, interval, Holm-adjusted p, seeds in that direction", paper,
          f"{interval(*t_interval(diffs))}, Holm p = {pf[name]['holm_adjusted_p']:.3f}, "
          f"{agree} of {len(diffs)} seeds")
x = analysis["trunc_boot"]["D_rec_trunc_boot"]
check("B16", "D_rec under TRUNC-BOOT", "−0.0005 [−0.0493, +0.0484]", interval(x["mean"], x["ci95"]))
check("B17", "Held-out episodes; invalid episodes", "5,350; none",
      f"{len(rows):,}; {'none' if not heldout['invalid_episodes'] else 'some'}")

if ALL33.exists():
    c = load(ALL33)["counts"]
    check("B18", "Tuning checkpoints on the CONST-QUOTA trajectory; of them selected",
          "33; 9", f"{c['checked']}; {c['rl31_selected']}")
else:
    print(f"B18   SKIPPED  {ALL33} not found (it is outside the repository)")

section("C. Section 6 and Table 2 (Stage 3, validation traces)")

d1 = load(G3A / "d1.json")
check("C1", "Random policy: episodes at quota, median first step (4 choices; 3 choices)",
      "105 of 105, step 7; 105 of 105, step 16",
      f"{d1['uniform4']['episodes_reaching_quota']} of {d1['uniform4']['episodes']}, "
      f"step {d1['uniform4']['first_step_at_quota_median']}; "
      f"{d1['uniform3']['episodes_reaching_quota']} of {d1['uniform3']['episodes']}, "
      f"step {d1['uniform3']['first_step_at_quota_median']}")
d2 = load(G3A / "d2.json")
sc = [r["static_cost"] for r in d2["rows"] if r["controller"] == "static"]
check("C2", "static's episode cost across the 21 diagnostic traces", "57.9 to 4,527.6, 78-fold",
      f"{min(sc):.1f} to {comma(max(sc), 1)}, {max(sc) / min(sc):.0f}-fold")

pp = sel["primary_pair"]
check("C3", "Lead arm and its seed scores", "m3_gatv2_w8_selfloop F123: −0.317, −0.342, −0.317",
      f"{pp['model_id']} {pp['arm']}: " + ", ".join(signed(s, 3).replace("+", "") for s in pp["scores"]))
pm = sel["per_model"]["m4_gatv2_gru"]
check("C4", "M4's chosen arm", "F0 at −0.2998", f"{pm['arm']} at {signed(pm['mean'])}")
arm_means = [v for m in sel["per_model"].values() for v in m["means"].values()]
best_rule = max(ex["baseline_scores"].values())
check("C5", "Arm means above both rules' scores (−0.4275, −0.3980)", "10 of 10",
      f"{sum(a > best_rule for a in arm_means)} of {len(arm_means)}")

runs = sel["runs"]


def sel_score(r):
    return r["selected"]["validation_score"]


below_thr = [r for r in runs if sel_score(r) < ex["baseline_scores"]["tuned_reactive_threshold"]]
below_hpa = [r for r in runs if sel_score(r) < ex["baseline_scores"]["sim_hpa"]]
check("C6", "Runs below the threshold rule; below sim_hpa",
      "1 (rl3_m4_gatv2_gru_F12_s13001, −0.4029); 0",
      f"{len(below_thr)} (" + ", ".join(f"{r['run']}, {signed(sel_score(r))}" for r in below_thr)
      + f"); {len(below_hpa)}")

d4 = load(G3A / "d4.json")["d4_checkpoint"]
f0 = sel["per_model"]
check("C7", "F0 vs Stage 2 level: M4; M3-self-loop", "−0.2998 vs −0.2935; −0.2974 vs −0.3038",
      f"{signed(f0['m4_gatv2_gru']['means']['F0'])} vs {signed(d4['m4_gatv2_gru']['mean'])}; "
      f"{signed(f0['m3_gatv2_w8_selfloop']['means']['F0'])} vs "
      f"{signed(d4['m3_gatv2_w8_selfloop']['mean'])}")

table2 = {  # S_val, pod-s, SLO+failure, scaling events
    "m3_gatv2_w8_selfloop/F0": "−0.2974 44,381 1,298.2 154.9",
    "m3_gatv2_w8_selfloop/F1": "−0.3155 42,859 1,296.1 21.9",
    "m3_gatv2_w8_selfloop/F2": "−0.2985 45,817 1,297.4 77.7",
    "m3_gatv2_w8_selfloop/F12": "−0.3072 37,697 1,364.7 21.8",
    "m3_gatv2_w8_selfloop/F123": "−0.3253 42,791 1,302.4 18.5",
    "m4_gatv2_gru/F0": "−0.2998 41,656 1,330.6 70.0",
    "m4_gatv2_gru/F1": "−0.2886 45,589 1,304.6 48.5",
    "m4_gatv2_gru/F2": "−0.2787 48,571 1,297.2 19.1",
    "m4_gatv2_gru/F12": "−0.2666 39,568 1,415.7 25.4",
    "m4_gatv2_gru/F123": "−0.2095 33,002 1,554.2 10.9",
}
for i, (k, paper_row) in enumerate(table2.items(), start=1):
    a = pod["arms"][k]
    mm = a["means"]
    got = (f"{signed(a['s_val_mean'])} {comma(mm['pod_seconds'])} "
           f"{comma(mm['slo_cost'] + mm['failure_cost'], 1)} {mm['scaling_events']:.1f}")
    check(f"C8.{i}", f"Table 2 row {k}: S_val, pod-s, SLO+fail, scaling events", paper_row, got)
for i, (k, paper_row) in enumerate({
    "sim_hpa": "−0.4275 27,102 1,314.9 119.5",
    "tuned_reactive_threshold": "−0.3980 30,793 1,318.8 100.8",
    "const_quota_reference": "−0.2631 50,125 1,297.9 19.0",
}.items(), start=1):
    ref = pod["references"][k]
    mm = ref["means"]
    got = (f"{signed(ref['s_val'])} {comma(mm['pod_seconds'])} "
           f"{comma(mm['slo_cost'] + mm['failure_cost'], 1)} {mm['scaling_events']:.1f}")
    check(f"C9.{i}", f"Table 2 row {k}", paper_row, got)

check("C10", "Stage 3 runs using more pods than sim_hpa", "29 of 30",
      f"{sum(p > hpa_pods for p in run_pods)} of {len(run_pods)}")
check("C11", "Mean run's pod-seconds", "42,193", comma(statistics.fmean(run_pods)))
sf = statistics.median(r["means"]["slo_cost"] + r["means"]["failure_cost"] for r in pod["runs"])
hpa_sf = pod["references"]["sim_hpa"]["means"]
hpa_sf = hpa_sf["slo_cost"] + hpa_sf["failure_cost"]
check("C12", "Median run's SLO + failure, and gap below sim_hpa", "1,300.9, about 1%",
      f"{comma(sf, 1)}, about {100 * (1 - sf / hpa_sf):.0f}%")
r13002 = next(r for r in pod["runs"] if r["run"] == "rl3_m4_gatv2_gru_F123_s13002")
check("C13", "M4 F123 seed 13002: pod-seconds, S_val", "15,019, −0.0101",
      f"{comma(r13002['means']['pod_seconds'])}, {signed(r13002['s_val'])}")

worse = [r for r in runs if r["last_finite"]["validation_score"] > sel_score(r)]
over_static = sorted(r["last_finite"]["validation_score"] for r in worse
                     if r["last_finite"]["validation_score"] > 0)
at_static = [r for r in runs if r["last_finite"]["validation_score"] == 0.0]
check("C14", "Runs ending worse than selected; worse than static (range); ending at exactly 0",
      "26 of 30; 4 (+0.018 to +0.131); 2",
      f"{len(worse)} of {len(runs)}; {len(over_static)} ({signed(over_static[0], 3)} to "
      f"{signed(over_static[-1], 3)}); {len(at_static)}")

print(f"\n{failures} check(s) differ." if failures else "\nEvery check matches.")
print("Not covered here, check by hand: D1–D4 and E1–E3 in paper/NUMBERS_TO_CHECK.md.")
sys.exit(1 if failures else 0)
