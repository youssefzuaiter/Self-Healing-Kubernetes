# Trained networks and run records: learned autoscaling of a simulated microservice mesh

Networks, training logs and evaluation records of a study that compares learned autoscalers with
simple rules on a simulated five-service mesh. The simulator, the training and evaluation code, the
result tables and the paper are at https://github.com/youssefzuaiter/Self-Healing-Kubernetes.
The instructions below were checked with commit `e1b616f`.

**The networks are research records, not a product.** They control a simulator and were never run on
a real cluster. Every architecture trained with proximal policy optimization (PPO) scored worse than
every simple rule on the held-out traces. The networks trained by imitation beat a tuned Horizontal
Pod Autoscaler (HPA) rule on generated traffic and lost to it on recorded traffic.

## Contents

Section numbers refer to the paper (`paper/DRAFT.md` in the repository).

| File | Size | Contents | Paper |
|---|---|---|---|
| `imitation_networks.zip` | 8 MB | 25 networks trained to copy a planner, with their training records and the costs per evaluation window | 7, 8 |
| `stage2_networks.zip` | 491 MB | 1,995 checkpoints from 105 PPO runs (19 per run), with validation records, training logs and the selection file | 4, 5 |
| `stage2_heldout_episodes.zip` | 11 MB | 5,350 episode manifests of the held-out evaluation and its result file | 5 |
| `stage2_optimizer_states.zip` | 734 MB | The optimizer state of each Stage 2 checkpoint. Needed only to continue training | – |
| `stage3_networks.zip` | 145 MB | 570 checkpoints from 30 PPO runs with three targeted fixes, with the same records | 6 |
| `stage3_optimizer_states.zip` | 187 MB | The optimizer state of each Stage 3 checkpoint | – |
| `tuning_diagnostic.zip` | 0.1 MB | The check behind the count of 9 selected tuning checkpoints that follow one constant policy | 5 |
| `FILES_SHA256.txt` | 2 MB | SHA-256 of every file inside the zip files | |
| `SHA256SUMS` | | SHA-256 of the files listed here | |
| `check_archive.py` | | Checks a download | |

Most readers need only `imitation_networks.zip`, or `stage2_networks.zip` for the main comparison.

### `imitation_networks.zip`

| Folder | Networks | Training |
|---|---|---|
| `first_round` | runs 0 to 2 | Generated traffic |
| `fine_tuned` | runs 0 to 2 | The first round, trained further with PPO |
| `second_round` | runs 3 to 5 | A traffic mix with more load near the capacity limit |
| `real_traffic_test` | runs 6 to 9, 11, 13 and 14 | As the second round. With runs 3 to 5, these are the ten networks tested on recorded traffic |
| `second_attempt/B`, `C`, `F` | runs 0 to 2 each | Half recorded, half generated traffic. Trial networks of an attempt that was stopped |

Each `runN.pt` holds the weights and each `runN.json` the settings, the training history and a hash of
the weights. `rows.npz` holds six numbers for each controller and window, in this order: cost, SLO and
failure cost, resource cost, scaling cost, pod-seconds and scaling events. `window_quarters.json`
gives the traffic quarter of each of the 400 development windows.

### PPO checkpoints

`stage2/campaign/runs/<run>/` and `stage3/campaign/runs/<run>/` hold one folder per training run. A
checkpoint `<name>_itNNNN.pt` has a record `<name>_itNNNN.json` with its settings, its hash and its
validation score. `gate2c_selection.json` and `gate3b_selection.json` name the selected checkpoint of
each run.

## Checking a download

```bash
python check_archive.py                          # checksums; Python 3.11 or later, nothing to install
python check_archive.py --repo PATH              # also loads every network
python check_archive.py --repo PATH --rescore    # also scores seven networks again
```

`PATH` is a clone of the repository with `requirements-rl.txt` installed. The imitation code also
needs a C compiler named `cc`. The checker skips zip files that were not downloaded.

## Using a network

From the root of the repository, with the zip files extracted to `ARCHIVE`:

```python
from pathlib import Path

from headroom import pilot
from rl.controllers import RLController
from rl.evaluate import validate, validation_entries

ARCHIVE = Path("ARCHIVE")

agent, record = pilot.load_run(ARCHIVE / "imitation/first_round", 0)       # an imitation network
controller = pilot.controller(agent, seed=0)

run = "rl_m4_gatv2_gru_s10000_H1"                                          # a PPO checkpoint
controller = RLController.from_checkpoint(ARCHIVE / f"stage2/campaign/runs/{run}/m4_gatv2_gru_s10000_H1_it0360.pt")

print(validate(controller, validation_entries())["score"])  # mean ln(cost / cost of the static rule); lower is better
```

**Stage 3 checkpoints** carry the label of SPEC_04 version 1.0.1. The current code accepts only 1.0.2,
although that version changed no behaviour. Check out commit `870be2c` to load them with
`rl3.controllers.RL3Controller.from_checkpoint`; `check_archive.py` handles this by itself.

The loaders refuse a file whose hash differs from its record. They use `weights_only=True`, so a
checkpoint cannot run code.

## What is left out

- The recorded traffic. Both recordings are public, and `headroom/recordings.py` fetches them.
- The files used to resume an interrupted imitation run, because they contain training data,
  some of it recorded traffic.
- The tuning campaign of Stage 2 (80 runs), the early diagnostic runs of Stage 3, and the planner's
  development files. Eight training runs that were interrupted and started again are also left out;
  only the completed runs are included.

## Changes to the original files

Files are byte-for-byte copies, with one exception. In the two main files of `tuning_diagnostic.zip`,
the name of a private folder is replaced by `<repository>`. `window_quarters.json` was made for this
archive. Other records still contain paths on the computer where they were made, such as
`/Users/youssefzuaiter/rl_autoscaler_artifacts/…`. Nothing reads those paths when a network is loaded.

## Environment

All training used the CPU of one Apple M2 computer, with Python 3.13.0, NumPy 2.5.5 and PyTorch
2.15.0. Other versions or processors may give slightly different scores.

## Licence and sources

The files are released under the MIT licence of the repository (`LICENSE`).

The networks in `second_attempt` were trained partly on request counts taken from two public
recordings, and `rows.npz` reports costs measured on them:

- M. Arlitt and T. Jin, *1998 World Cup Web Site Access Logs*, August 1998,
  https://ita.ee.lbl.gov/html/contrib/WorldCup.html. The logs' own notice limits distribution to
  non-commercial purposes and does not mention trained models.
- M. Shahrad et al., *Serverless in the Wild*, USENIX ATC 2020, Azure Functions 2019 dataset,
  https://github.com/Azure/AzurePublicDataset, CC BY 4.0.

## AI use

The author used generative AI tools for most of this work. Claude Code (Anthropic) wrote the code and
this description. The paper's AI-use statement gives the details.
