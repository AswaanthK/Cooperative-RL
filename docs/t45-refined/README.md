# Refined rescue curriculum

The refined sampler moves backward through the final treatment decision, two remaining treatment decisions, full treatment, approach checkpoints two and four ticks before treatment, kit departure, kit pickup, and tick zero. Every checkpoint comes from a successful scripted rescue at its original simulator tick.

At least half the validation episodes in each timing context must finish a full rescue for two consecutive probe rounds before advancing. Twenty-five percent of assisted feasible draws rehearse a previously solved stage. Once training reaches tick zero, twenty-five percent of feasible draws continue that rehearsal. All unlocked stages remain in the probe set. Validation layouts and the hard evaluation layouts are excluded from the training draws.

The matched pilot uses seeds 0–2 for the original staged sampler and seeds 0–2 for the refined sampler. Each run receives 200,000 charged joint steps, including probes, and uses a 10,000-step probe interval. Each policy is evaluated on the same 90 hard worlds from tick zero. Training logs count kit pickup, treatment start, treatment completion, patient shelter arrival, full completion, and mobile survival by actual starting stage. The first three milestones count actions after the restored snapshot.

```bash
sbatch --account=ucb-general --export=ALL,CURC_PYTHON=/path/to/python \
    scripts/curc/refined.sbatch 200000 10000 matched
```

If treatment learning remains inconsistent, T22 tests learning rates 0.0001 and 0.0003 crossed with entropy coefficients 0.01 and 0.03. All four short trials use seed zero. Configuration selection uses validation progress through curriculum stages. A selected configuration then receives a fresh matched three-seed confirmation. The frozen hard test scores are reserved for reporting.

```bash
sbatch --account=ucb-general --array=0-3 --export=ALL,CURC_PYTHON=/path/to/python \
    scripts/curc/refined.sbatch 100000 10000 sweep
sbatch --account=ucb-general --array=0-2 \
    --export=ALL,CURC_PYTHON=/path/to/python,CURC_LR=0.0001,CURC_ENTROPY=0.03 \
    scripts/curc/refined.sbatch 200000 10000 confirm
```

The exploratory T49 screen requires a tick-zero feasible rescue in at least two seeds and at least 95% infeasible mobile salvage in every seed. Seed-level results and archive locations will be recorded after the runs finish.
