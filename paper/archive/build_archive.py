"""Build the public archive of trained networks that paper/DRAFT.md promises. Uploads nothing.

    P=~/rl_autoscaler_artifacts/venv-rl/bin/python
    $P -B paper/archive/build_archive.py zips     # seven zip files, once; about 10 minutes
    $P -B paper/archive/build_archive.py finish   # README, checker and checksums; repeat after editing them

Output: ~/rl_autoscaler_artifacts/archive_v1. Files are copied byte for byte. The one exception is
REDACTED: two files name a private folder, which is replaced by "<repository>".
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = Path.home() / "rl_autoscaler_artifacts"
OUT = SOURCE / "archive_v1"
REDACTED = ("tuning_diagnostic/SUMMARY.md", "tuning_diagnostic/all33_results.json")
PRIVATE = re.compile(rb"/Users/[^/\s]+/Library/Application Support/Claude/scratch-workspaces/[\w/.-]+")
STAMP = (2026, 12, 20, 0, 0, 0)  # the same for every member, so that a rebuild gives the same zip


def tree(root: str, name: str, keep=lambda p: True) -> list[tuple[str, Path]]:
    base = SOURCE / root
    return [(f"{name}/{p.relative_to(base)}", p) for p in sorted(base.rglob("*"))
            if p.is_file() and not p.name.startswith(".") and keep(p)]


def runs(folder: str, name: str, numbers) -> list[tuple[str, Path]]:
    return [(f"imitation/{name}/run{n}.{kind}", path) for n in numbers for kind in ("pt", "json", "log")
            if (path := SOURCE / "headroom" / folder / f"run{n}.{kind}").exists()]


def parts() -> dict[str, list[tuple[str, Path]]]:
    optimizer = lambda p: p.name.endswith(".optim.pt")
    stage2 = [f for f in tree("gate2c/campaign", "stage2/campaign") if "/incomplete/" not in f[0]]
    stage3 = tree("stage3/gate3b/campaign", "stage3/campaign")
    second = [(f"imitation/second_attempt/{s}/run{n}.{kind}", SOURCE / f"headroom/foresight/trials/{s}/run{n}.{kind}")
              for s in "BCF" for n in range(3) for kind in ("pt", "json")]
    second += [(f"imitation/second_attempt/{s}/run{n}.log", SOURCE / f"headroom/foresight/logs/{s}{n}.log")
               for s in "BCF" for n in range(3)]
    return {
        "imitation_networks": runs("pilot2", "first_round", range(3)) + runs("finetune1", "fine_tuned", range(3))
        + runs("retrain1", "second_round", (3, 4, 5)) + runs("unfamiliar", "real_traffic_test", (6, 7, 8, 9, 11, 13, 14))
        + [("imitation/real_traffic_test/rows.npz", SOURCE / "headroom/unfamiliar/rows.npz")] + second
        + [("imitation/second_attempt/rows.npz", SOURCE / "headroom/foresight/rows.npz")],
        "stage2_networks": [f for f in stage2 if not optimizer(f[1])],
        "stage2_optimizer_states": [f for f in stage2 if optimizer(f[1])],
        "stage2_heldout_episodes": tree("gate2c/heldout", "stage2/heldout"),
        "stage3_networks": [f for f in stage3 if not optimizer(f[1])]
        + [("stage3/podseconds/episodes.json", SOURCE / "stage3/podseconds/episodes.json")],
        "stage3_optimizer_states": [f for f in stage3 if optimizer(f[1])],
        "tuning_diagnostic": [(f"tuning_diagnostic/{n}", SOURCE / "gate2b_diagnostic/all33" / n)
                              for n in ("SUMMARY.md", "all33_results.json", "differing_checkpoints.json")],
    }


def quarters() -> bytes:
    """Which quarter of the traffic each development window is in. The load itself stays out: it is others' data."""
    sys.path.insert(0, str(HERE.parents[1]))
    import numpy as np
    from headroom import real_traffic
    records, values = real_traffic.windows("development")
    order = np.argsort([np.mean(v) for v in values], kind="stable")
    quarter = np.empty(len(order), int)
    quarter[order] = np.arange(len(order)) * 4 // len(order)
    return json.dumps({"description": "Quarter of the 400 development windows by mean requests per second, 0 is the "
                                      "quietest. Same order as rows.npz and headroom/results/foresight_trials.json.",
                       "windows": [{"sha256": r["sha256"], "quarter": int(q)} for r, q in
                                   zip(records, quarter, strict=True)]}, indent=1).encode()


def zips() -> None:
    OUT.mkdir()  # fails if it exists: nothing is overwritten
    listing = []
    for part, files in parts().items():
        with zipfile.ZipFile(OUT / f"{part}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            def add(name: str, data: bytes) -> None:
                info = zipfile.ZipInfo(name, STAMP)
                info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
                archive.writestr(info, data)
                listing.append(f"{hashlib.sha256(data).hexdigest()}  {part}.zip  {name}")
            for name, path in files:
                data = path.read_bytes()
                if name in REDACTED:
                    data, count = PRIVATE.subn(b"<repository>", data)
                    if not count:
                        raise RuntimeError(f"{name}: nothing to redact")
                add(name, data)
            if part == "imitation_networks":
                add("imitation/second_attempt/window_quarters.json", quarters())
        print(part, len(files), "files", round((OUT / f"{part}.zip").stat().st_size / 1e6, 1), "MB", flush=True)
    (OUT / "FILES_SHA256.txt").write_text("\n".join(listing) + "\n")


def finish() -> None:
    for name in ("README.md", "check_archive.py"):
        shutil.copyfile(HERE / name, OUT / name)
    shutil.copyfile(HERE.parents[1] / "LICENSE", OUT / "LICENSE")
    names = sorted(p.name for p in OUT.iterdir() if p.name != "SHA256SUMS" and not p.name.startswith("."))
    lines = []
    for name in names:
        with open(OUT / name, "rb") as handle:
            lines.append(f"{hashlib.file_digest(handle, 'sha256').hexdigest()}  {name}")
    (OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"zips": zips, "finish": finish}[sys.argv[1]]()
