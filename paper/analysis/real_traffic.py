"""Per-window costs behind headroom/results/unfamiliar.json (real traffic only).

The scoring run kept its raw costs in ~/rl_autoscaler_artifacts/headroom/unfamiliar/rows.npz.
This copies what the paper quotes into real_traffic.json, so that check_numbers.py can
recompute it without the networks. Written after scoring. It decides nothing.

    ~/rl_autoscaler_artifacts/venv-rl/bin/python -B paper/analysis/real_traffic.py

Run from the repository root. Costs of several networks are averaged. Fatal check: the scores
recomputed here equal those in unfamiliar.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from headroom import recordings, retrain, unfamiliar  # noqa: E402

KEEP = ("networks", "tuned_rule", "planner", "ppo_networks", "static")
COLUMNS = {"cost": 0, "slo_failure": 1, "pod_seconds": 4}

records, traces = recordings.load()
scored = json.loads(unfamiliar.RESULT.read_text())["primary"]["by_trace"]
rows = {name: np.load(unfamiliar.RAW)[f"real/{name}"] for name in KEEP}
for name in KEEP:
    score = np.log(rows[name][:, :, 0] / rows["static"][:, :, 0]).mean(0)
    if np.abs(score - scored[name]).max() > 1e-12:
        raise SystemExit(f"{name}: the raw costs do not match unfamiliar.json")
windows = [{"source": record["source"], "unit": record["unit"],
            "peak": float(retrain.sustained_peak(trace.values)),
            **{name: {column: float(rows[name][:, i, at].mean()) for column, at in COLUMNS.items()} for name in KEEP}}
           for i, (record, trace) in enumerate(zip(records, traces, strict=True))]
out = ROOT / "paper/analysis/real_traffic.json"
out.write_text(json.dumps({"peak": "highest one-minute mean of the trace, requests/s", "windows": windows},
                          indent=1) + "\n", encoding="utf-8")
print(len(windows), "windows ->", out.relative_to(ROOT))
