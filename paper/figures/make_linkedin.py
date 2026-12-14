"""Build a 1200 x 1200 px image for a LinkedIn post about the study.

Run from anywhere with a Python that has matplotlib (not the project venv):

    python3 paper/figures/make_linkedin.py

It reuses figure3_data() from make_figures.py, so the numbers are the ones behind the
paper's Figure 3 and Table 1 (results/gate2c/gate2c_analysis.json, canonical suite).
The headline numbers printed on the image are recomputed here and asserted, so the
script fails rather than draw text that disagrees with the data.

Output: linkedin_post.png next to this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from make_figures import figure3_data  # noqa: E402

# Palette: reference categorical slots 1 and 2, validated for light mode
# (validate_palette.js: all checks pass; orange is 2.88:1 on white, so every orange
# bar is named on its own row). Text uses the ink tokens, never a series colour.
PPO = "#257de0"
RULE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e5e5e5"
BASE = "#c4c4c4"
SURFACE = "#ffffff"

DPI = 200
SIZE_IN = 6.0  # 6 in x 200 dpi = 1200 px

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "axes.unicode_minus": True,
})

ROWS = [  # (key, row label, colour); top to bottom
    ("sim_hpa", "HPA-style rule", RULE),
    ("tuned_reactive_threshold", "Threshold rule", RULE),
    ("m1_mlp_w1", "MLP", PPO),
    ("m2_mlp_w8", "MLP, 8-step window", PPO),
    ("m3_gatv2_w8", "GATv2, call graph", PPO),
    ("m3_gatv2_w8_selfloop", "GATv2, self-loops only", PPO),
    ("m4_gatv2_gru", "GATv2 + GRU", PPO),
    ("m3_gatv2_w8_complete", "GATv2, complete graph", PPO),
]
RULE_KEYS = ("sim_hpa", "tuned_reactive_threshold")


def headline(values: dict) -> tuple[str, str]:
    """The two claims printed on the image, recomputed from the data."""
    learned = {k: v for k, v in values.items() if k not in RULE_KEYS}
    rules = {k: values[k] for k in RULE_KEYS}
    lo = min(p for p, _ in learned.values()) / max(p for p, _ in rules.values()) - 1
    hi = max(p for p, _ in learned.values()) / min(p for p, _ in rules.values()) - 1
    worst = max(abs(q - rq) / rq for _, q in learned.values() for _, rq in rules.values())
    pods = f"{100 * lo:.0f}–{100 * hi:.0f}%"
    assert pods == "42–77%", pods
    assert worst < 0.02, worst
    return pods, "2%"


def rounded_barh(ax, y: float, width: float, height: float, color: str,
                 radius_px: float = 8.0) -> None:
    """A bar square at the baseline with a rounded data end (radius in pixels)."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    px_per_x, px_per_y = abs(x1 - x0), abs(y1 - y0)
    rx = radius_px / px_per_x
    ry = radius_px / px_per_y
    ax.add_patch(FancyBboxPatch(
        (0, y - height / 2), width, height,
        boxstyle=f"round,pad=0,rounding_size={rx}", mutation_aspect=ry / rx,
        facecolor=color, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((0, y - height / 2), width - rx, height,
                           facecolor=color, edgecolor="none", zorder=3))


def panel(fig, rect, values, ypos, xmax, ticks, fmt, title) -> None:
    ax = fig.add_axes(rect)
    ax.set_xlim(0, xmax)
    ax.set_ylim(max(ypos) + 0.6, min(ypos) - 0.6)
    for (key, _, color), y in zip(ROWS, ypos):
        rounded_barh(ax, y, values[key], 0.56, color)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt))
    ax.tick_params(axis="x", length=0, labelsize=10, labelcolor=INK_2, pad=6)
    ax.set_yticks([])
    ax.grid(True, axis="x", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASE)
    ax.spines["left"].set_linewidth(0.8)
    ax.text(0, 1.035, title, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=11.5, fontweight="bold", color=INK)


def main() -> None:
    rules, _const_quota, _seeds, means = figure3_data()
    values = {k: rules[k] for k in RULE_KEYS} | means
    pods_range, slo_gap = headline(values)

    fig = plt.figure(figsize=(SIZE_IN, SIZE_IN), dpi=DPI, facecolor=SURFACE)
    left = 0.065

    fig.text(left, 0.935, "Learned autoscalers over-provision", fontsize=18,
             fontweight="bold", color=INK, ha="left", va="baseline")
    fig.text(left, 0.885,
             f"Six PPO policies used {pods_range} more pod-seconds than two scaling rules,\n"
             f"for SLO and failure costs within {slo_gap} of theirs.",
             fontsize=11.5, color=INK, ha="left", va="top", linespacing=1.4)

    # Legend: swatch beside ink-coloured text.
    lx, ly = left, 0.78
    for color, label in ((RULE, "Scaling rules"), (PPO, "PPO policies, mean of 10 seeds")):
        fig.patches.append(FancyBboxPatch(
            (lx, ly - 0.011), 0.022, 0.022, boxstyle="round,pad=0,rounding_size=0.004",
            transform=fig.transFigure, facecolor=color, edgecolor="none"))
        t = fig.text(lx + 0.032, ly, label, fontsize=10.5, color=INK, ha="left",
                     va="center")
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(fig.transFigure.inverted())
        lx = bb.x1 + 0.045

    # Rows: a gap separates the two rules from the six policies.
    ypos = [0, 1, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    bottom, height = 0.195, 0.49
    label_w = 0.285
    gap = 0.08
    pw = (1 - left - label_w - gap - 0.055) / 2
    x_a = left + label_w
    x_b = x_a + pw + gap

    panel(fig, [x_a, bottom, pw, height], {k: v[0] for k, v in values.items()}, ypos,
          60_000, [0, 20_000, 40_000, 60_000], lambda v, _: "0" if v == 0 else f"{v / 1000:.0f}K",
          "Pod-seconds")
    panel(fig, [x_b, bottom, pw, height], {k: v[1] for k, v in values.items()}, ypos,
          2_000, [0, 1_000, 2_000], lambda v, _: f"{v:,.0f}",
          "SLO + failure cost")

    # Row labels, right-aligned against the first panel.
    lab = fig.add_axes([left, bottom, label_w - 0.015, height])
    lab.set_xlim(0, 1)
    lab.set_ylim(max(ypos) + 0.6, min(ypos) - 0.6)
    lab.axis("off")
    for (_, name, _), y in zip(ROWS, ypos):
        lab.text(1, y, name, ha="right", va="center", fontsize=10.5, color=INK)

    fig.text(left, 0.112,
             "Per episode, on 7 held-out traces in a simulated five-service mesh. SLO + failure\n"
             "differences were not tested statistically. The fixed-allocation baseline is not shown.",
             fontsize=8.5, color=INK_2, ha="left", va="top", linespacing=1.4)
    fig.text(left, 0.03, "github.com/youssefzuaiter/Self-Healing-Kubernetes", fontsize=8.5,
             color=INK_2, ha="left", va="baseline")

    out = HERE / "linkedin_post.png"
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    for (key, name, _), _y in zip(ROWS, ypos):
        p, q = values[key]
        print(f"{name:24s} pods {p:9,.0f}   slo+fail {q:8,.1f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
