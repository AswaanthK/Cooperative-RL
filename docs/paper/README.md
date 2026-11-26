# Paper results and reproducibility

The held-out comparison is the primary experiment. The timing and safety studies test specific interventions on the same 8×8 topology. Each report gives the frozen settings, per-seed outcomes, and the scope of its conclusions.

| Experiment | Results and protocol | Final checkpoints |
|---|---|---:|
| Held-out comparison and training controls | [Study report](../publication-study/README.md), [per-seed results and intervals](../publication-study/publication-results.md), [manifest](../publication-study/manifest.json), [CURC index](../publication-study/archive-index.json) | 59 CURC |
| T49/T50 five-seed hard-suite comparison | [Report](../t49-t50/README.md), [paired results](../t49-t50/comparison-results.md), [CURC index](../t49-t50/archive-index.json) | 20 CURC |
| Gate A timing and placement transfer | [Report](../rescue-followup/README.md), [matched results](../rescue-followup/results.md), [protocol](../rescue-followup/protocol.json) | 15 local |
| Fire retreat and shifted rescue confirmation | [Report](../rescue-confirmation/README.md), [per-gate results](../rescue-confirmation/results.md), [protocol](../rescue-confirmation/protocol.json) | 3 local |
| Self-imitation confirmation and multi-layout transfer | [Results and figures 2–4](../exp4-overnight/followup.md), [paired results](../exp4-overnight/summary.md), [CURC index](../exp4-overnight/curc-followup-index.json) | 15 CURC |

## Main findings

- On the original layout, faster-scout imitation completed **70.30%** of feasible rescues and **99.07%** of infeasible mobile evacuations across ten seeds. Original scout imitation completed 23.03% of feasible rescues. The paired Gate A rescue gain was **45.28 percentage points** with a **44.07 to 46.30** point 95% interval. Uniform and Teacher P MAPPO completed zero rescues, as did the three 2M-step uniform controls. [Rescue and salvage figure](../publication-study/figures/rescue-salvage.pdf) · [Milestone figure](../publication-study/figures/rescue-milestones.pdf)
- The same faster-scout actors struggled after the kit and patient moved. Matched replays isolated early gate crossing as a source of stranding. Teaching a shared waiting post recovered nominal late Gate A rescues from **1 to 304 of 324** across three new training seeds, with at least 97.53% nominal infeasible salvage in each seed. [Timing and placement follow-up](../rescue-followup/README.md)
- Visible-fire retreat recovered the archived lower-kit seed from **74.54% to 100%** infeasible salvage. The three fresh seeds reached **100%** on all six confirmation placements under that guard. Explicit public-map navigation raised combined-shift rescue from **8.18% to 57.33%** and reduced original-layout rescue from 83.41% to 64.35%. The shifted late Gate A case requires carry by tick 22, and the optimistic shelter-side approach starts at tick 24. [Safety and transfer confirmation](../rescue-confirmation/README.md)

Report the paired intervals by training seed and keep the original and changed placements visible in tables. The navigation result measures the assisted policy. The timing and transfer follow-ups use three seeds, and the placement changes share one wall topology.

## Reproduce the results

The [checkpoint files](../../artifacts/paper/checkpoints) preserve the exact bytes evaluated in each run. The [evidence archives](../../artifacts/paper/evidence) contain the frozen plans, original receipts and per-episode scores, training records, and trajectory examples. The SHA-256 index covers every file in the package. The 59 held-out checkpoints comprise 50 confirmation runs, six validation runs, and three long controls. Reference actors used in later diagnostics are reused from these stored checkpoints. Numbered progress snapshots are available from the CURC archive indexes above.

Follow the [CPU setup](../../README.md#setup), then run from the repository root. The command assembles the inputs in a temporary directory, verifies package and run receipts, and reproduces the four checked-in result tables.

```sh
python -m scripts.verify_paper_artifacts
```

To keep the extracted study directories, regenerate the original figures, and replay the saved trajectories, install Matplotlib and supply a new output directory. Use `PYTHONHASHSEED=0` for the recorded simulator traces.

```sh
python -m pip install matplotlib
PYTHONHASHSEED=0 python -m scripts.verify_paper_artifacts --out paper-verification --figures --replay
```

The output contains `studies/` with the files used by each original evaluator and `reports/` with regenerated Markdown and JSON results. The checkpoints can also be evaluated with the code revisions and world settings listed in each plan. The checked-in figures and tables are ready to use in the manuscript.
