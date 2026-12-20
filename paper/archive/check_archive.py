"""Check a downloaded copy of the archive.

    python check_archive.py                    # checksums of every file; Python 3.11 or later, nothing else
    python check_archive.py --repo PATH        # also load every network and compare it with its record
    python check_archive.py --repo PATH --rescore
                                               # also score seven networks again on the 21 validation traces

PATH is a clone of https://github.com/youssefzuaiter/Self-Healing-Kubernetes with the packages of
requirements-rl.txt installed. Only the zip files that are present are checked. Networks are loaded
with ``weights_only=True``, so a file cannot run code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def checksums() -> dict[str, list[str]]:
    """Every zip against SHA256SUMS and every member against FILES_SHA256.txt. Returns members per zip."""
    listed = dict(reversed(line.split("  ", 1)) for line in (HERE / "SHA256SUMS").read_text().splitlines())
    missing = []
    for name, expected in listed.items():
        if not (HERE / name).exists():
            missing.append(name)
            continue
        with open(HERE / name, "rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise SystemExit(f"{name}: the file differs from SHA256SUMS")
    members: dict[str, dict[str, str]] = {}
    for line in (HERE / "FILES_SHA256.txt").read_text().splitlines():
        digest, part, name = line.split("  ", 2)
        members.setdefault(part, {})[name] = digest
    for part, files in members.items():
        if part in missing:
            print(f"{part}: not downloaded, skipped")
            continue
        with zipfile.ZipFile(HERE / part) as archive:
            if sorted(archive.namelist()) != sorted(files):
                raise SystemExit(f"{part}: its list of files differs from FILES_SHA256.txt")
            for name, digest in files.items():
                if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                    raise SystemExit(f"{part}: {name} differs from FILES_SHA256.txt")
        print(f"{part}: {len(files)} files match")
    return {part: list(files) for part, files in members.items() if part not in missing}


def networks(repo: Path, members: dict[str, list[str]], rescore: bool) -> None:
    """Load every network, compare it with its own record and with the hashes published in the repository."""
    sys.path.insert(0, str(repo))
    import torch
    from headroom import pilot
    from rl.checkpoint import file_sha256, load_checkpoint
    from rl.controllers import RLController
    from rl.evaluate import validate, validation_entries
    from rl3 import controllers as stage3
    from rl3.checkpoint import load_checkpoint as load_stage3

    # Stage 3 was trained under SPEC_04 1.0.1 (commit 870be2c). Version 1.0.2 only recorded the results,
    # but the loader compares the version label, so the label of the training runs is restored here.
    stage3.SPEC_LABEL = "SPEC_04 1.0.1"

    torch.set_num_threads(1)
    published = {}  # SHA-256 of a selected checkpoint -> the file in the repository that names it
    for path in ("results/gate2c/gate2c_selection.json", "results/stage3/gate3b/gate3b_selection.json"):
        for run in json.loads((repo / path).read_text())["runs"]:
            published[run["selected"]["checkpoint_sha256"]] = path
    locked = json.loads((repo / "headroom/unfamiliar_lock.json").read_text())["sha256"]
    trials = json.loads((repo / "headroom/results/foresight_trials.json").read_text())["parameters_sha256"]
    first = {run["run"]: run["validation_score"] for run in
             json.loads((repo / "headroom/results/validation_pilot.json").read_text())["runs"]}
    found, loaded, again = set(), {}, []

    with tempfile.TemporaryDirectory() as folder:
        for part, loader in (("stage2_networks.zip", load_checkpoint), ("stage3_networks.zip", load_stage3)):
            names = [n for n in members.get(part, []) if n.endswith(".pt")]
            if not names:
                continue
            with zipfile.ZipFile(HERE / part) as archive:
                for name in names:
                    weights = Path(archive.extract(name, folder))
                    archive.extract(name.removesuffix(".pt") + ".json", folder)
                    _, sidecar = loader(weights)  # refuses a file that differs from its record
                    digest = file_sha256(weights)
                    if digest in published and digest not in found:
                        found.add(digest)
                        again.append((name, weights, sidecar["validation"]["score"]))
            loaded[part] = len(names)
        for path in set(published.values()):
            part = "stage2_networks.zip" if "gate2c" in path else "stage3_networks.zip"
            wanted = {digest for digest, source in published.items() if source == path}
            if part in loaded and not wanted <= found:
                raise SystemExit(f"{part}: {len(wanted - found)} checkpoints named in {path} are missing")
        for part, count in loaded.items():
            print(f"{part}: {count} networks load and match their records")
        print(f"{len(found)} of them are the selected checkpoints named in the repository")

        part, imitation = "imitation_networks.zip", []
        if part in members:
            with zipfile.ZipFile(HERE / part) as archive:
                archive.extractall(folder)
            for name in (n for n in members[part] if n.endswith(".pt")):
                path = Path(folder) / name
                agent, _ = pilot.load_run(path.parent, int(path.stem[3:]))
                if "second_attempt" in name and pilot.parameters_sha256(agent) != trials[path.parent.name][path.stem[3:]]:
                    raise SystemExit(f"{name} differs from headroom/results/foresight_trials.json")
                if ("second_round" in name or "real_traffic_test" in name) and \
                        file_sha256(path) != locked[f"networks/{path.name}"]:
                    raise SystemExit(f"{name} differs from headroom/unfamiliar_lock.json")
                imitation.append((name, agent))
            print(f"{part}: {len(imitation)} networks load and match their records")

        if rescore:
            entries = validation_entries()
            jobs = [(name, RLController.from_checkpoint(weights), score) for name, weights, score in
                    [x for x in again if x[0].startswith("stage2")][::35][:3]]
            jobs += [(name, stage3.RL3Controller.from_checkpoint(weights), score) for name, weights, score in
                     [x for x in again if x[0].startswith("stage3")][:1]]
            jobs += [(name, pilot.controller(agent, int(Path(name).stem[3:])), first[int(Path(name).stem[3:])])
                     for name, agent in imitation if "/first_round/" in name]
            for name, controller, recorded in jobs:
                score = validate(controller, entries)["score"]
                print(f"{name}: scored {score:.12f}, recorded {recorded:.12f}")
                if abs(score - recorded) > 1e-9:
                    raise SystemExit("the scores differ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    if args.rescore and not args.repo:
        parser.error("--rescore needs --repo")
    members = checksums()
    if args.repo:
        networks(args.repo.resolve(), members, args.rescore)
    print("OK")


if __name__ == "__main__":
    main()
