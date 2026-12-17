"""Turn two public traffic recordings into 30-minute traces (PLAN_UNFAMILIAR.md Section 3.1).

    P=~/rl_autoscaler_artifacts/venv-rl/bin/python
    $P -B -m headroom.recordings fetch    # about 1.4 GB into ~/rl_autoscaler_artifacts/recordings
    $P -B -m headroom.recordings build    # writes windows.npz there and unfamiliar_windows.json here

World Cup 1998: M. Arlitt and T. Jin, https://ita.ee.lbl.gov/html/contrib/WorldCup.html, free for
non-commercial use. Azure Functions 2019: M. Shahrad et al., USENIX ATC 2020,
https://github.com/Azure/AzurePublicDataset, CC BY 4.0.

Every random choice comes from ``stream``, so the same files always give the same windows. No
controller is run here.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from headroom.retrain import sustained_peak
from sim.workloads import WorkloadTrace

SEED = 950_000_000
WINDOW, WINDOW_MINUTES = 1800, 30
LEVELS = (100.0, 800.0)  # requests per second, the highest one-minute mean of a window
FOLDER = Path.home() / "rl_autoscaler_artifacts" / "recordings"
LIST = Path(__file__).with_name("unfamiliar_windows.json")

# The 33 tournament days, 10 June to 12 July 1998, and how many files the archive lists for each.
WORLD_CUP_DAYS = dict(zip(range(46, 79), (8, 8, 7, 4, 4, 9, 6, 6, 6, 5, 3, 3, 6, 7, 7, 8, 10, 4, 3, 9, 11, 5, 3, 7,
                                          3, 2, 3, 6, 6, 3, 2, 2, 2)))
WORLD_CUP_URL = "https://ita.ee.lbl.gov/traces/WorldCup/"
PER_DAY, WORLD_CUP_BIN = 3, 10  # windows per day, seconds per rate bin
REQUEST = np.dtype([("time", ">u4"), ("client", ">u4"), ("object", ">u4"), ("size", ">u4"),
                    ("method", "u1"), ("status", "u1"), ("type", "u1"), ("server", "u1")])

AZURE_FILE = "azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz"
AZURE_URL = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/"
AZURE_SHA256 = "aff8b3ca7240a41a109e4ee598e0a96e45fcb92e7b8395ac19cb3748cd260d89"
AZURE_MEMBER = re.compile(r"invocations_per_function_md\.anon\.d(\d\d)\.csv$")
OWNERS, MIN_CALLS = 165, 100 * WINDOW_MINUTES  # at least 100 calls a minute on average


def stream(*parts) -> np.random.Generator:
    digest = hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()
    return np.random.default_rng(np.random.SeedSequence([SEED, int(digest[:16], 16)]))


# ------------------------------------------------------------------------------- from rates to a trace
def rate_curve(rates: np.ndarray, bin_seconds: int, peak: float) -> np.ndarray:
    """Join the bin centres with straight lines, then scale so the highest one-minute mean is ``peak``."""
    centres = (np.arange(len(rates)) + 0.5) * bin_seconds
    curve = np.interp(np.arange(WINDOW) + 0.5, centres, rates)
    return curve * (peak / sustained_peak(curve))


def draw_counts(curve: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return rng.poisson(curve).astype(np.float64)


def level(rng: np.random.Generator) -> float:
    return float(rng.uniform(*LEVELS))


def _finish(record: dict, rates: np.ndarray, bin_seconds: int, rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    record = {**record, "recorded_mean_per_second": float(rates.mean()), "peak": level(rng)}
    values = draw_counts(rate_curve(rates, bin_seconds, record["peak"]), rng)
    return {**record, "steadiness": float(sustained_peak(values) / values.mean()),
            "sha256": as_trace(record, values).sha256}, values


def as_trace(record: dict, values: np.ndarray) -> WorkloadTrace:
    return WorkloadTrace(record["source"], {key: record[key] for key in ("unit", "file", "start", "peak")}, values)


# ------------------------------------------------------------------------------- World Cup 1998
def file_order(day: int, files: int) -> list[str]:
    return [f"wc_day{day}_{i + 1}.gz" for i in stream("world_cup", day, "files").permutation(files)]


def read_world_cup(path: Path) -> tuple[int, np.ndarray]:
    """First whole second (UTC) and requests per second. The partial seconds at both ends are dropped."""
    times = np.frombuffer(gzip.decompress(path.read_bytes()), REQUEST)["time"].astype(np.int64)
    first = int(times.min())
    if times.max() - first > 2 * 86_400:
        raise ValueError(f"{path.name}: its requests span more than two days")
    return first + 1, np.bincount(times - first)[1:-1]


def pick_starts(counts: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Up to three windows that do not overlap. One with a minute of silence is drawn again."""
    chosen: list[int] = []
    free = np.ones(max(0, len(counts) - WINDOW + 1), bool)
    while len(chosen) < PER_DAY and free.any():
        start = int(rng.choice(np.flatnonzero(free)))
        free[start] = False
        if counts[start:start + WINDOW].reshape(WINDOW_MINUTES, 60).sum(1).min() > 0:
            chosen.append(start)
            free[max(0, start - WINDOW + 1):start + WINDOW] = False
    return chosen


def world_cup_day(day: int, files: int, get: Callable[[str], Path]) -> Iterator[tuple[dict, np.ndarray]]:
    """The first file in the drawn order that holds a window supplies them all."""
    for name in file_order(day, files):
        first, counts = read_world_cup(get(name))
        starts = pick_starts(counts, stream("world_cup", day, "starts"))
        for i, start in enumerate(starts):
            rates = counts[start:start + WINDOW].reshape(-1, WORLD_CUP_BIN).mean(1)
            record = {"source": "world_cup", "unit": str(day), "file": name, "start": start, "utc": first + start}
            yield _finish(record, rates, WORLD_CUP_BIN, stream("world_cup", day, "window", i))
        if starts:
            return


# ------------------------------------------------------------------------------- Azure Functions 2019
def _azure_rows(path: Path) -> Iterator[tuple[int, str, tuple[str, str], str]]:
    """Day, owner, (application, function) and the 1440 counts as text, for HTTP functions."""
    with tarfile.open(path, "r|xz") as archive:
        for member in archive:
            match = AZURE_MEMBER.search(member.name)
            if not match:
                continue
            lines = iter(archive.extractfile(member))
            if not next(lines).startswith(b"HashOwner,HashApp,HashFunction,Trigger,1,"):
                raise ValueError(f"{member.name}: unexpected columns")
            for line in lines:
                owner, app, function, trigger, counts = line.decode("ascii").rstrip("\r\n").split(",", 4)
                if trigger == "http":
                    yield int(match[1]), owner, (app, function), counts


def _counts(text: str) -> np.ndarray:
    if ",," in text or text[0] == "," or text[-1] == ",":
        values = np.array([float(v) if v else np.nan for v in text.split(",")])
    else:
        values = np.fromstring(text, sep=",")
    if values.shape != (1440,):
        raise ValueError(f"expected 1440 minutes, got {values.shape}")
    return values


def azure_windows(path: Path, owners: int) -> Iterator[tuple[dict, np.ndarray]]:
    """One window each for the first ``owners`` owners, in shuffled order, that have a busy one."""
    totals: dict[str, dict[tuple[str, str], float]] = {}
    for _, owner, function, text in _azure_rows(path):
        functions = totals.setdefault(owner, {})
        functions[function] = functions.get(function, 0.0) + float(np.nansum(_counts(text)))
    busiest = {owner: max(functions, key=lambda f: (functions[f], f)) for owner, functions in totals.items()}
    days: dict[str, dict[int, np.ndarray]] = {}
    for day, owner, function, text in _azure_rows(path):
        if busiest[owner] == function and totals[owner][function] >= MIN_CALLS:
            row, kept = _counts(text), days.setdefault(owner, {})
            kept[day] = kept[day] + row if day in kept else row
    names, found = sorted(totals), 0
    for i in stream("azure", "owners").permutation(len(names)):
        owner = names[i]
        choices = []
        for day, row in sorted(days.get(owner, {}).items()):
            sums = np.convolve(row, np.ones(WINDOW_MINUTES), "valid")  # a missing minute makes it NaN
            whole = np.convolve(np.isnan(row), np.ones(WINDOW_MINUTES), "valid") == 0
            choices += [(day, int(start)) for start in np.flatnonzero(whole & (np.nan_to_num(sums) >= MIN_CALLS - 1e-6))]
        if not choices:
            continue
        rng = stream("azure", owner)
        day, start = choices[int(rng.integers(len(choices)))]
        record = {"source": "azure", "unit": owner, "file": path.name, "application": busiest[owner][0],
                  "function": busiest[owner][1], "day": day, "start": start}
        yield _finish(record, days[owner][day][start:start + WINDOW_MINUTES] / 60.0, 60, rng)
        found += 1
        if found == owners:
            return


# ------------------------------------------------------------------------------- both
def build(folder: Path, days: dict[int, int] = WORLD_CUP_DAYS, owners: int = OWNERS) -> tuple[list[dict], list]:
    pairs = [pair for day, files in days.items() for pair in world_cup_day(day, files, lambda name: folder / name)]
    pairs += azure_windows(folder / AZURE_FILE, owners)
    return [record for record, _ in pairs], [values for _, values in pairs]


def enough(records: list[dict]) -> dict[str, int]:
    """The plan stops before scoring with fewer than 25 days or 100 owners."""
    units = {source: len({r["unit"] for r in records if r["source"] == source}) for source in ("world_cup", "azure")}
    if units["world_cup"] < 25 or units["azure"] < 100:
        raise RuntimeError(f"too few independent units for the plan: {units}")
    return units


def download(url: str, path: Path) -> Path:
    if path.exists():
        return path
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
        expected = response.headers.get("Content-Length")
    if expected is None or part.stat().st_size != int(expected):
        raise RuntimeError(f"{path.name}: got {part.stat().st_size} bytes, expected {expected}")
    part.replace(path)
    print(f"{path.name}: {int(expected) / 1048576:.0f} MB", flush=True)
    return path


def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    archive = download(AZURE_URL + AZURE_FILE, folder / AZURE_FILE)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != AZURE_SHA256:
        raise RuntimeError("the Azure archive is not the one GitHub lists")
    for day, files in WORLD_CUP_DAYS.items():
        windows = list(world_cup_day(day, files, lambda name: download(WORLD_CUP_URL + name, folder / name)))
        print(f"day {day}: {len(windows)} windows", flush=True)


def load(folder: Path = FOLDER) -> tuple[list[dict], list[WorkloadTrace]]:
    """The published windows. Every trace must match its published hash."""
    records = json.loads(LIST.read_text())["windows"]
    with np.load(folder / "windows.npz") as saved:
        traces = [as_trace(record, saved["values"][i]) for i, record in enumerate(records)]
        if len(saved["values"]) != len(records):
            raise RuntimeError("windows.npz does not match the published list")
    for record, trace in zip(records, traces):
        if trace.sha256 != record["sha256"]:
            raise RuntimeError(f"window {record['source']} {record['unit']} changed since it was published")
    return records, traces


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("fetch", "build"))
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args()
    if args.action == "fetch":
        fetch(args.folder)
        return 0
    if LIST.exists():
        raise FileExistsError(LIST)
    records, values = build(args.folder)
    units = enough(records)
    np.savez(args.folder / "windows.npz", values=np.array(values))
    text = {"seed": SEED, "units": units, "windows": records}
    LIST.write_text(json.dumps(text, indent=1) + "\n", encoding="utf-8")
    print(units, len(records), "windows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
