# Uploading the archive to Zenodo

The files to upload are in `~/rl_autoscaler_artifacts/archive_v1` (12 files, 1.6 GB). Zenodo's help
pages, read on 2026-12-20, allow 100 files and 50 GB per record.

**Publishing is permanent.** After a short correction period (the help pages give both 30 and 45
days), files can be changed only by publishing a new version. The title and description can be edited
at any time. To practise first, use https://sandbox.zenodo.org, a separate test site.

## Steps

1. Sign in at https://zenodo.org and start a new upload.
2. Drag in all 12 files from `archive_v1`.
3. At "Do you already have a DOI for this upload?", answer **No**. Zenodo then gives the record a DOI.
4. Fill in the form with the text below, and check the preview.
5. Publish, and copy the DOI from the record's page. It replaces "[archive and DOI to be added]" in
   the paper.

## Form

| Field | Text |
|---|---|
| Resource type | Dataset |
| Title | Trained networks and run records: learned autoscaling of a simulated microservice mesh |
| Creator | Your name as it should appear in the paper, with your institution |
| Licence | MIT License, the same as the repository |
| Version | 1.0 |
| Keywords | autoscaling, microservices, Kubernetes, simulation, reinforcement learning, imitation learning, graph neural networks, reproducibility |
| Related work | `https://github.com/youssefzuaiter/Self-Healing-Kubernetes`, relation "is supplement to" |

**Description:**

> Networks, training logs and evaluation records of a study that compares learned autoscalers with
> simple rules on a simulated mesh of five services.
>
> The archive holds 2,565 checkpoints from 135 reinforcement-learning runs (PPO, six architectures,
> and three targeted fixes), 25 networks trained to copy a planner, the 5,350 episode manifests of
> the held-out evaluation, and the costs measured on recorded traffic. Every file is listed with its
> SHA-256 hash, and a script checks a download and reproduces recorded scores.
>
> The networks control a simulator and were never run on a real cluster. Every architecture trained
> with PPO scored worse than every simple rule on the held-out traces. The imitation networks beat a
> tuned Horizontal Pod Autoscaler rule on generated traffic and lost to it on recorded traffic.
>
> The code, the specifications and the paper draft are in the linked repository. README.md describes
> the files. Most readers need only imitation_networks.zip or stage2_networks.zip.
>
> The author used generative AI tools for most of this work. Claude Code (Anthropic) wrote the code
> and this description.

## Before publishing

- **Your name becomes public with the record.** If a venue asks for anonymous submissions, do not link
  this record from the submission.
- **Nine of the networks learned partly from the World Cup 1998 logs.** Their notice limits
  distribution to non-commercial purposes and says nothing about trained models. The README names
  both recordings. To be cautious, leave out `second_attempt`; the archive must then be rebuilt.
