"""Build the paper's figures 1, 3 and 4 from committed result files.

Run from anywhere with a Python that has matplotlib (not the project venv, which
must stay free of plotting dependencies):

    python3 paper/figures/make_figures.py

Inputs (read only):
    results/gate2c/gate2c_analysis.json         figure 3
    results/stage3/gate3b/gate3b_selection.json figure 4
Figure 1 is a diagram; its numbers come from docs/SPEC_01_SIMULATOR.md and are
written out below with the section they come from.

Outputs: fig1_system, fig3_pods_vs_quality, fig4_stage3_screening, each as
.pdf and .svg (for the paper) and .png (for a quick look), next to this file.
"""

from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# Palette: reference categorical slots 1 and 2 (validated all-pairs, light mode),
# plus neutral text and grid inks. Orange is below 3:1 on white, so every orange
# mark carries a visible direct label.
PPO = "#257de0"
RULE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e5e5e5"
SURFACE = "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

MODEL_LABEL = {
    "m1_mlp_w1": "M1",
    "m2_mlp_w8": "M2",
    "m3_gatv2_w8": "M3",
    "m3_gatv2_w8_selfloop": "M3-self-loop",
    "m4_gatv2_gru": "M4",
    "m3_gatv2_w8_complete": "M3-complete",
}


def num(v: float) -> str:
    """Three decimals with a true minus sign, as on the axes."""
    return f"{v:.3f}".replace("-", "\u2212")


def save(fig, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=200 if ext == "png" else None,
                    bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def style_axes(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# --------------------------------------------------------------------------- #
# Figure 3: pod-seconds against SLO + failure cost, canonical suite            #
# --------------------------------------------------------------------------- #

def figure3_data():
    d = json.loads((ROOT / "results/gate2c/gate2c_analysis.json").read_text())
    canon = set(d["canonical_trace_ids"])
    rows = collections.defaultdict(list)
    for m in d["metrics"]:
        if m["trace_id"] in canon:
            rows[m["controller"]].append(m)

    def point(rs):
        n = len(rs)
        assert n == len(canon), n
        pods = sum(r["total_pod_seconds"] for r in rs) / n
        quality = sum(r["weighted_cost_sums.slo_violation"]
                      + r["weighted_cost_sums.failure_cost"] for r in rs) / n
        return pods, quality

    rules = {name: point(rows[name])
             for name in ("static", "sim_hpa", "tuned_reactive_threshold")}
    const_quota = point(rows["const_quota_reference"])
    seeds = collections.defaultdict(list)
    for name, rs in rows.items():
        # Primary runs, selected checkpoints only: no TRUNC-BOOT (_tb_) or GAMMA-1 (_g1_).
        if name.startswith("rl_") and name.endswith("_sel") and "_tb_" not in name and "_g1_" not in name:
            model = name[3:].split("_s1")[0]
            seeds[model].append(point(rs))
    assert sorted(seeds) == sorted(MODEL_LABEL), sorted(seeds)
    assert all(len(v) == 10 for v in seeds.values())
    means = {m: (statistics.mean(p for p, _ in v), statistics.mean(q for _, q in v))
             for m, v in seeds.items()}
    return rules, const_quota, seeds, means


def figure3() -> dict:
    rules, const_quota, seeds, means = figure3_data()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.75, 2.75),
                                     gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.32})
    rule_label = {"static": "static", "sim_hpa": "sim_hpa",
                  "tuned_reactive_threshold": "tuned"}

    # (a) Overview: every seed, plus model means.
    ax = ax_a
    for pts in seeds.values():
        ax.scatter([p for p, _ in pts], [q for _, q in pts], s=10, color=PPO, alpha=0.35,
                   linewidths=0, zorder=2)
    ax.scatter([p for p, _ in means.values()], [q for _, q in means.values()], s=34,
               color=PPO, edgecolors=SURFACE, linewidths=1.2, zorder=3)
    for name, (p, q) in rules.items():
        ax.scatter([p], [q], s=36, marker="s", color=RULE, edgecolors=SURFACE,
                   linewidths=1.2, zorder=4)
    ax.scatter([const_quota[0]], [const_quota[1]], s=40, marker="D", facecolors=SURFACE,
               edgecolors=INK_2, linewidths=1.2, zorder=4)
    p, q = rules["static"]
    ax.annotate("static", (p, q), xytext=(6, -2), textcoords="offset points",
                color=INK, va="center")
    ax.annotate("sim_hpa, tuned", (rules["sim_hpa"][0], rules["sim_hpa"][1]),
                xytext=(-34, 34), textcoords="offset points", color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.6))
    ax.annotate("PPO seeds (light)\nand model means", (47000, 1600), xytext=(36500, 1715),
                color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.6))
    zoom = (26000, 1545, 52500 - 26000, 1595 - 1545)
    ax.add_patch(Rectangle(zoom[:2], zoom[2], zoom[3], fill=False, edgecolor=INK_2,
                           linewidth=0.7, zorder=1))
    ax.text(zoom[0] + zoom[2], zoom[1] + zoom[3] + 5, "(b)", color=INK_2, va="bottom",
            ha="right")
    ax.set_xlim(12000, 54000)
    ax.set_ylim(1520, 1860)
    ax.set_xticks([15000, 25000, 35000, 45000])
    ax.set_xticklabels(["15K", "25K", "35K", "45K"])
    ax.set_xlabel("Pod-seconds per episode")
    ax.set_ylabel("SLO + failure cost per episode")
    ax.set_title("(a) All controllers", loc="left", fontsize=8.5, color=INK)
    style_axes(ax)

    # (b) Zoom on the region where scaling controllers sit: means only.
    ax = ax_b
    offsets = {  # label placement in points, tuned by eye after rendering
        "m1_mlp_w1": (-6, -7, "right"),
        "m2_mlp_w8": (-6, 4, "right"),
        "m3_gatv2_w8": (-6, -4, "right"),
        "m3_gatv2_w8_selfloop": (6, 3, "left"),
        "m4_gatv2_gru": (6, 0, "left"),
        "m3_gatv2_w8_complete": (-6, 4, "right"),
    }
    for m, (p, q) in means.items():
        ax.scatter([p], [q], s=34, color=PPO, edgecolors=SURFACE, linewidths=1.2, zorder=3)
        dx, dy, ha = offsets[m]
        ax.annotate(MODEL_LABEL[m], (p, q), xytext=(dx, dy), textcoords="offset points",
                    color=INK, ha=ha, va="center")
    for name in ("sim_hpa", "tuned_reactive_threshold"):
        p, q = rules[name]
        ax.scatter([p], [q], s=36, marker="s", color=RULE, edgecolors=SURFACE,
                   linewidths=1.2, zorder=4)
        ax.annotate(rule_label[name], (p, q), xytext=(7, 0), textcoords="offset points",
                    color=INK, ha="left", va="center")
    ax.scatter([const_quota[0]], [const_quota[1]], s=40, marker="D", facecolors=SURFACE,
               edgecolors=INK_2, linewidths=1.2, zorder=4)
    ax.annotate("CONST-QUOTA", const_quota, xytext=(0, -11), textcoords="offset points",
                color=INK, ha="center", va="center")
    ax.set_xlim(zoom[0], zoom[0] + zoom[2])
    ax.set_ylim(zoom[1], zoom[1] + zoom[3])
    ax.set_xticks([30000, 35000, 40000, 45000, 50000])
    ax.set_xticklabels(["30K", "35K", "40K", "45K", "50K"])
    ax.set_xlabel("Pod-seconds per episode")
    ax.set_title("(b) Zoom: means of the scaling controllers", loc="left", fontsize=8.5,
                 color=INK)
    style_axes(ax)

    # One legend for both panels: identity never rests on color alone.
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=PPO, markersize=6,
                   label="PPO model (mean of 10 seeds)"),
        plt.Line2D([], [], marker="o", linestyle="", color=PPO, alpha=0.35, markersize=4,
                   label="PPO seed"),
        plt.Line2D([], [], marker="s", linestyle="", color=RULE, markersize=6,
                   label="rule baseline"),
        plt.Line2D([], [], marker="D", linestyle="", markerfacecolor=SURFACE,
                   markeredgecolor=INK_2, markersize=6, label="CONST-QUOTA reference"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), labelcolor=INK)
    save(fig, "fig3_pods_vs_quality")
    return {"rules": rules, "const_quota": const_quota, "means": means}


# --------------------------------------------------------------------------- #
# Figure 4: Stage 3 screening, per arm, against the baselines and the exit rule #
# --------------------------------------------------------------------------- #

def figure4() -> dict:
    s = json.loads((ROOT / "results/stage3/gate3b/gate3b_selection.json").read_text())
    rule = s["exit_rule"]
    arms = ["F0", "F1", "F2", "F12", "F123"]
    scores = collections.defaultdict(list)
    for r in s["runs"]:
        scores[(r["model_id"], r["arm"])].append(r["score"])
    order = ["m3_gatv2_w8_selfloop", "m4_gatv2_gru"]
    for m in order:
        for a in arms:
            assert len(scores[(m, a)]) == 3, (m, a)
            mean = statistics.mean(scores[(m, a)])
            assert abs(mean - s["per_model"][m]["means"][a]) < 1e-12, (m, a)

    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.7), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    jitter = [-0.12, 0.0, 0.12]
    for ax, m in zip(axes, order):
        for i, a in enumerate(arms):
            ys = sorted(scores[(m, a)])
            ax.scatter([i + j for j in jitter], ys, s=12, color=PPO, alpha=0.45,
                       linewidths=0, zorder=3)
            mean = statistics.mean(ys)
            ax.plot([i - 0.26, i + 0.26], [mean, mean], color=PPO, linewidth=2,
                    solid_capstyle="round", zorder=4)
        ax.axhline(0.0, color=RULE, linewidth=1.2, zorder=2)
        ax.axhline(rule["baseline_scores"]["tuned_reactive_threshold"], color=RULE,
                   linewidth=1.2, zorder=2)
        ax.axhline(rule["baseline_scores"]["sim_hpa"], color=RULE, linewidth=1.2, zorder=2)
        ax.axhline(rule["threshold"], color=INK, linewidth=1.0, linestyle=(0, (4, 2)),
                   zorder=2)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms)
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_title(MODEL_LABEL[m], loc="left", fontsize=8.5, color=INK)
        style_axes(ax)
        ax.grid(False, axis="x")
        ax.set_xlabel("Arm")

    axes[0].set_ylim(-0.46, 0.03)
    axes[0].set_ylabel("Validation score $S_{val}$ (lower is better)")
    right = axes[1]
    x_end = len(arms) - 0.4
    for y, text in [(0.0, "static"),
                    (rule["baseline_scores"]["tuned_reactive_threshold"], "tuned"),
                    (rule["baseline_scores"]["sim_hpa"], "sim_hpa")]:
        right.annotate(text, (x_end, y), xytext=(4, 0), textcoords="offset points",
                       color=INK, va="center", ha="left", annotation_clip=False)
    left = axes[0]
    left.annotate(f"exit threshold {num(rule['threshold'])}", (-0.6, rule["threshold"]),
                  xytext=(2, 5), textcoords="offset points", color=INK, va="bottom",
                  ha="left")
    pm = s["primary_pair"]
    left.annotate(f"primary pair\nmean {num(pm['mean'])}", (4, pm["mean"]),
                  xytext=(4, -0.13), textcoords="data", color=INK, ha="center", va="top",
                  arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.6,
                                  shrinkA=2, shrinkB=4))
    left.set_ylim(-0.46, 0.03)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=PPO, alpha=0.45, markersize=4,
                   label="seed (selected checkpoint)"),
        plt.Line2D([], [], color=PPO, linewidth=2, label="arm mean (3 seeds)"),
        plt.Line2D([], [], color=RULE, linewidth=1.2, label="rule baseline"),
        plt.Line2D([], [], color=INK, linewidth=1.0, linestyle=(0, (4, 2)),
                   label="exit threshold"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), labelcolor=INK)
    save(fig, "fig4_stage3_screening")
    return {"threshold": rule["threshold"], "baselines": rule["baseline_scores"],
            "means": {m: {a: statistics.mean(scores[(m, a)]) for a in arms} for m in order}}


# --------------------------------------------------------------------------- #
# Figure 1: the mesh and the control loop (diagram)                           #
# --------------------------------------------------------------------------- #

def box(ax, x, y, w, h, text, *, edge=INK_2, fill=SURFACE, weight="normal", size=7.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.0,rounding_size=0.05",
                                linewidth=0.9, edgecolor=edge, facecolor=fill))
    ax.text(x, y, text, ha="center", va="center", color=INK, fontsize=size,
            fontweight=weight, linespacing=1.25)


def arrow(ax, a, b, *, color=INK_2, rad=0.0, lw=0.9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=color,
                                 linewidth=lw, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def figure1() -> None:
    # Coordinates are inches, so a gap can be compared with the text that must fit in it.
    width, height, edge = 5.55, 2.2, 0.01  # the margin keeps the outer borders whole
    fig = plt.figure(figsize=(width + 2 * edge, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(-edge, width + edge)
    ax.set_ylim(0, height)
    ax.axis("off")

    # Left: the mesh (SPEC_01 Sections 5.1, 6 and 16).
    ax.text(0.0, height, "Simulated mesh", fontsize=8.5, fontweight="bold", color=INK,
            va="top")
    w, h, dw = 0.55, 0.28, 0.68
    gx, mx, dx, mid = 0.275, 1.325, 2.44, 1.14
    rows = [("Auth", 1.69, 0.09, "\u00d71.0", "\u00d70.3"),
            ("Catalog", mid, 0.0, "\u00d70.8", "\u00d70.5"),
            ("Order", 0.59, -0.09, "\u00d70.2", "\u00d71.0")]
    for name, y, port, m_in, m_out in rows:
        # Each edge has its own port, so the three lines do not meet in one point. Sloped
        # edges carry their label on the line; the short level edge has it above.
        for a, b, label in [((gx + w / 2, mid + port), (mx - w / 2, y), m_in),
                            ((mx + w / 2, y), (dx - dw / 2, mid + port), m_out)]:
            arrow(ax, a, b)
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + (0.0 if port else 0.08), label,
                    ha="center", va="center", fontsize=7, color=INK_2,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.8) if port else None)
        box(ax, mx, y, w, h, name)
    box(ax, gx, mid, w, h, "Gateway")
    box(ax, dx, mid, dw, 0.4, "Database\n1 pod, fixed", fill="#f2f2f2", size=7)
    arrow(ax, (gx, 1.58), (gx, mid + h / 2))
    ax.text(gx, 1.61, "requests", fontsize=7, color=INK_2, ha="center", va="bottom")
    ax.text(0.0, 0.0,
            "Scalable: all but the Database (1\u201310 pods each)\n"
            "Cluster quota 28 pods \u00b7 boot 20 s \u00b7 termination 5 s\n"
            "Edge labels: downstream calls per completed request",
            fontsize=6.6, color=INK_2, va="bottom", linespacing=1.35)

    # Right: one control step (SPEC_01 Sections 24 and 28; SPEC_03 Section 1).
    bw, bh = 1.1, 0.46
    ox, px, top, bot = 3.55, 5.0, 1.58, 0.75
    ax.text(ox - bw / 2, height, "One control step (5 \u00d7 1 s substeps)", fontsize=8.5,
            fontweight="bold", color=INK, va="top")
    box(ax, ox, top, bw, bh, "Observation\n5 nodes \u00d7 9 features\nand the call graph",
        size=6.8)
    box(ax, px, top, bw, bh, "PPO policy\nMLP, GATv2\nor GATv2 + GRU", edge=PPO,
        fill="#eaf2fc", size=6.8)
    box(ax, px, bot, bw, bh, "Safety shield\nbounds, cooldown,\ncluster quota", size=6.8)
    box(ax, ox, bot, bw, bh, "env.step\nchecks the token,\nthen scales and runs",
        size=6.8)
    arrow(ax, (ox + bw / 2, top), (px - bw / 2, top))
    arrow(ax, (px, top - bh / 2), (px, bot + bh / 2))
    arrow(ax, (px - bw / 2, bot), (ox + bw / 2, bot))
    arrow(ax, (ox, bot + bh / 2), (ox, top - bh / 2))
    ax.text(px - 0.07, (top + bot) / 2, "proposal: \u22121, 0, +1 or +2\nper scalable service",
            fontsize=6.6, color=INK_2, ha="right", va="center", linespacing=1.25)
    ax.text((ox + px) / 2, bot - bh / 2 - 0.1,
            "The shield issues an ApprovedAction token:\none use, bound to this step",
            fontsize=6.6, color=INK_2, ha="center", va="top", linespacing=1.25)
    save(fig, "fig1_system")


def main() -> None:
    summary = {"figure3": figure3(), "figure4": figure4()}
    figure1()
    print(json.dumps(summary, indent=1, default=lambda v: round(v, 4)))


if __name__ == "__main__":
    main()
