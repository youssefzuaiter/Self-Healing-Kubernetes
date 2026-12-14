# Paper figures

Rebuild every figure from the committed result files:

```bash
python3 paper/figures/make_figures.py
```

This needs a Python with matplotlib. It is not the project venv, which stays free of
plotting packages. The script only reads the inputs below and writes into this folder. It
prints the plotted values and checks them against the source files.

| Figure | File | Source | What it shows |
|---|---|---|---|
| 1 | `fig1_system` | `docs/SPEC_01_SIMULATOR.md` §5.1, §6, §16, §24, §28 | The five-service mesh with its call multiplicities, and one control step through the shield |
| 2 | `results/gate2c/gate2c_results_claim4.svg` | already in the repository | The 18 intervals S(model) − S(baseline), all above 0 |
| 3 | `fig3_pods_vs_quality` | `results/gate2c/gate2c_analysis.json`, `metrics`, canonical suite, primary runs, selected checkpoints | Pod-seconds against SLO + failure cost per episode: (a) every seed, (b) the means of the scaling controllers |
| 4 | `fig4_stage3_screening` | `results/stage3/gate3b/gate3b_selection.json` | Stage 3 screening scores per arm and seed against the rule baselines and the exit threshold |

Each figure is written as `.pdf` and `.svg` for the paper, and as `.png` for a quick look.

## Checks

- The figure 3 points match the Gate 2C results report, §7.5. For example, `sim_hpa`:
  28,278 pod-seconds and 1,580.6 SLO + failure cost; M3-self-loop: 41,078 and 1,580.8.
- The figure 4 arm means match `per_model.*.means` in `gate3b_selection.json` to within
  1e−12. The script asserts this.

## Style

- Two categorical colours: blue for PPO, orange for the rules. Both are validated for
  colour-vision deficiency on every pair in light mode. The reference marker is grey.
- Orange falls below 3:1 contrast on white, so every orange mark has a visible label.
- Marker shape repeats the encoding (circle, square, diamond), so a figure still reads in
  greyscale.
- Figure 2 predates this style. Restyling it to match is optional.
