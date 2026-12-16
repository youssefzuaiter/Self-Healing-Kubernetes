"""Draw the EuroMLSys version's figure: one network, trained two ways, on 420 traces.

    python3 paper/euromlsys2027/make_figure.py

Reads headroom/results/check_replay.json (read only) and writes fig_two_trainings.pdf and
.png next to this file. Needs matplotlib, so do not use the project venv.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "paper" / "figures"))
from make_figures import INK, INK_2, PPO, RULE, SURFACE, plt, style_axes  # noqa: E402

data = json.loads((ROOT / "headroom/results/check_replay.json").read_text())
cols = data["columns"]
S, PODS = cols.index("score"), cols.index("pod_seconds")
mean, runs = data["means"], data["by_run"]

fig, ax = plt.subplots(figsize=(3.35, 2.35))


def points(rows, marker, size):
    ax.scatter([r[PODS] for r in rows], [r[S] for r in rows], s=size, marker=marker,
               color=PPO, edgecolors=SURFACE, linewidths=0.8, zorder=4)


def label(text, xy, offset, ha):
    ax.annotate(text, xy, xytext=offset, textcoords="offset points", color=INK, ha=ha,
                va="center", fontsize=7.5)


# The same network keeps one colour; the marker shows how it was trained.
points(runs["ppo_networks"], "o", 30)
points(runs["new_networks"], "^", 40)
for name, text, offset, ha in [("tuned_rule", "tuned HPA rule", (7, -6), "left"),
                               ("hpa_0.70", "HPA rule", (7, 5), "left"),
                               ("threshold_rule", "threshold rule", (7, 0), "left")]:
    xy = (mean[name]["pod_seconds"], mean[name]["score"])
    ax.scatter(*xy, s=32, marker="s", color=RULE, edgecolors=SURFACE, linewidths=0.8, zorder=3)
    label(text, xy, offset, ha)
xy = (mean["planner"]["pod_seconds"], mean["planner"]["score"])
ax.scatter(*xy, s=32, marker="D", facecolors=SURFACE, edgecolors=INK_2, linewidths=1.2, zorder=3)
label("planner (teacher)", xy, (7, -2), "left")
ppo = mean["ppo_networks"]
label("M4 trained with PPO\n(10 runs)", (ppo["pod_seconds"], ppo["score"]), (-22, 24), "right")
new = mean["new_networks"]
label("M4 copying\nthe planner\n(3 runs)", (new["pod_seconds"], new["score"]), (-9, 4), "right")
ax.set_xlabel("Pod-seconds per episode")
ax.set_ylabel("Score S (lower is better)")
ax.set_xlim(12500, 53000)
ax.set_xticks([20000, 30000, 40000, 50000])
ax.set_xticklabels(["20K", "30K", "40K", "50K"])
ax.set_ylim(-0.565, -0.28)
style_axes(ax)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_two_trainings.{ext}", dpi=220 if ext == "png" else None,
                bbox_inches="tight", facecolor=SURFACE)
print("PPO runs:", [(round(r[PODS]), round(r[S], 4)) for r in runs["ppo_networks"]])
print("imitation runs:", [(round(r[PODS]), round(r[S], 4)) for r in runs["new_networks"]])
