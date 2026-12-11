# Experiment evidence

The manuscript uses two outcome measures. Feasible rescue requires the patient and all three mobile agents to reach shelter. Infeasible salvage is the share of mobile agents that reach shelter. Uncertainty intervals resample training seeds. Held-out world and action draws stay within each seed's estimate. [Manuscript results notes](results-notes.md)

## Evidence by experiment

| Experiment | Protocol and results | Evidence included |
| --- | --- | --- |
| Held-out comparison and training controls | [Protocol](../publication-study/README.md), [manifest](../publication-study/manifest.json), [per-seed results](../publication-study/publication-results.md) | 59 final checkpoints, episode scores, receipts, and replay examples |
| Five-seed hard-suite comparison | [Protocol](../t49-t50/README.md), [paired results](../t49-t50/comparison-results.md) | 20 final checkpoints, episode scores, receipts, and trajectories |
| Gate A timing and placement follow-up | [Protocol](../rescue-followup/protocol.json), [results](../rescue-followup/results.md) | 15 final checkpoints, scores, and diagnostic replays |
| Fire retreat and shifted rescue confirmation | [Protocol](../rescue-confirmation/protocol.json), [results](../rescue-confirmation/results.md) | 3 final checkpoints, scores, and diagnostic replays |
| Feasible-only MAPPO and exploration controls | [Setup and results](../exp1-feasible-only/README.md) | Configuration and result summaries |
| Demonstration anchor, coaching, and layout sampling | [Anchor screen](../exp2-demo-regularized-rl/README.md), [coaching and layout sampling](../exp3-coach-varied/README.md), [long-run results](../exp4-overnight/README.md) | Configurations and per-seed scores |
| Self-imitation and multi-layout transfer | [Methods and results](../exp4-overnight/followup.md), [transfer protocol](../exp4-overnight/transfer-protocol.json), [paired results](../exp4-overnight/summary.md) | Per-seed scores and training protocol |
| 8×8 and 16×16 transfer pilot | [Protocol and results](../grid-size-pilot/README.md), [archived runs](../../artifacts/grid-size-pilot/) | 6 final checkpoints, scores, training metrics, and traces |

## Verification and training

Run the [README commands](../../README.md#reproduce-the-results) from the repository root. The verifier checks [SHA-256 hashes](../../artifacts/paper/SHA256SUMS), validates run receipts, and regenerates the checked-in tables for the first four studies. Those studies use the [checkpoint files](../../artifacts/paper/checkpoints/) and [evidence archives](../../artifacts/paper/evidence/). The hard-suite archive uses relative paths in its evaluation records. The corresponding receipt hashes cover those records. With `--replay`, the verifier executes recorded actions and compares the resulting simulator traces. With `--figures`, it additionally regenerates the held-out comparison plots. Matplotlib is required for plot generation.

The anchor and layout-transfer plots use the included per-seed score files. Several fine-tuning checkpoints from those experiments remain outside this artifact. The transfer report documents the training recipe and its original run receipts. Use the grid-size report command in the [pilot guide](../grid-size-pilot/README.md) to check the six additional checkpoints and regenerate the pilot tables.

To exercise the held-out study's training and evaluation on CPU, run one short uniform-MAPPO slot from a new directory. The smoke protocol uses 2,000 training steps and a subset of the held-out worlds.

```sh
export PYTHONHASHSEED=0
mkdir -p runs/publication-smoke
python -m scripts.publication_study prepare runs/publication-smoke/manifest.json --smoke
python -m scripts.publication_study run runs/publication-smoke/manifest.json core 0 --threads 2
```

The [publication study protocol](../publication-study/README.md) describes the full matrix and Slurm entry point. Frozen receipts record the original source revision and settings. Generate a fresh manifest from the current source before retraining.
