# T17: 8×8 MAPPO baseline on CURC

Slurm array `35742069` trained seeds 0, 1, and 2 on the
[hard MAPPO config](../../configs/mappo_8x8.yaml). Each task used four CPU
cores on Alpine's `acpu` partition with a 2,000,000 joint-step budget.
Training used a 50/50 feasible/infeasible mix, hidden-gate randomized starts,
seal ticks 12 or 16, and a fire interval of six ticks. Each task stopped at
the first full rollout past the budget, then evaluated its final checkpoint.

Evaluation sampled actions with policy seed 0 on the same 90 frozen
[`hard` worlds](../../eval/worlds_hard.json) for each training seed: 60
feasible (F) and 30 infeasible (I). Wall time includes training and evaluation.

| Run | Joint steps | Wall time | F completion | I mobile salvage | Mobile deaths/episode | Unsupported infeasible reports | Supported diagnosis in I | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_s0` | 2,000,022 | 1:10:08 | 0/60 | 100% | 0 | 0% | 0% | 29.735 |
| `baseline_s1` | 2,000,044 | 1:51:52 | 0/60 | 100% | 0 | 0% | 0% | 29.735 |
| `baseline_s2` | 2,000,046 | 1:58:39 | 0/60 | 100% | 0 | 0% | 0% | 29.735 |
| Mean ± sample SD | — | — | 0% ± 0 pp | 100% ± 0 pp | 0 ± 0 | 0% ± 0 pp | 0% ± 0 pp | 29.735 ± 0.000 |

The [full aggregate](aggregate.txt) includes per-scenario metrics and seed
bootstrap intervals. All three seeds matched the always-evacuate rule's
recorded episode outcomes on all 90 worlds. All mobile agents reached
shelter by tick 6, before the earliest gate seal at tick 12. The final
checkpoint evaluations do not show that the policy can recognize when a
rescue is feasible.

## Training curves

![Training curves for feasible rescue completion, infeasible mobile salvage, and episode length across the three seeds](training-overview.png)

Mobile salvage reached 100% early in training, around 10,000 joint steps.
No seed logged a completed feasible rescue in any training batch. The
[team return](return.png) and [mobile deaths](mobile_deaths.png) curves show
the corresponding changes in reward and survival. These curves use training
rollouts; the table above uses the frozen evaluation worlds.

The [T19/T23 analysis](../../AGENTS.md#results) found the same early
abandonment in the first saved checkpoints, near 24–25k steps, and at the
midpoint and end of training. This supports testing training starts that
give the team experience with coordinated rescues.

## Archive and reproducibility

The persistent CURC Cooperative-RL project archive is
`archives/curc-baseline-35742069/`. It holds one tar file per seed (120
checkpoint files each, including `checkpoint.pt`), all run configs,
`metrics.jsonl`, `eval.json`, the Slurm logs, and the source bundle
(`256e344fad87ef98f13fef3bf30589e23e2b06a9`). All 360 checkpoint files
were compared with the scratch originals. `SHA256SUMS` records the
verified hashes for the tar files and companion files.

From the repository root, after setting `archive` to that directory:

```bash
(cd "$archive" && sha256sum -c SHA256SUMS)
mkdir -p runs
for seed in 0 1 2; do
  tar -xf "$archive/baseline_s$seed.tar" -C runs
done
python -m analysis.aggregate runs/baseline_s{0,1,2}
python -m analysis.plot_curves runs/baseline_s{0,1,2} --output-dir runs/plots
```

The last command needs Matplotlib and plots all numeric metrics.
