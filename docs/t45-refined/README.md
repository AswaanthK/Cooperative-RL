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

The exploratory T49 screen requires a tick-zero feasible rescue in at least two seeds and at least 95% infeasible mobile salvage in every seed.

## Matched results on 2026-11-22

Array `36150875` completed all six CPU runs using source revision `834a3cfae1eeb6a25d81f95ae80a87435aea3edf`. Every final policy completed 0 of 60 feasible tick-zero rescues and sheltered all mobile agents in 30 of 30 infeasible episodes. Both conditions therefore have feasible completion of 0% ± 0 percentage points and infeasible mobile salvage of 100% ± 0 percentage points across seeds. The screening criterion was unmet.

| Condition | Seed | Charged steps | Probe steps | Furthest stage |
|---|---:|---:|---:|---|
| Staged | 0 | 200,353 | 6,446 | Final treatment decision |
| Staged | 1 | 200,198 | 4,839 | Kit pickup |
| Staged | 2 | 200,237 | 5,223 | Final treatment decision |
| Refined | 0 | 200,169 | 4,763 | Final treatment decision |
| Refined | 1 | 200,694 | 17,204 | Near patient approach |
| Refined | 2 | 200,237 | 5,223 | Final treatment decision |

Refined seed 1 acquired treatment skills during training. Its rollout counts below measure episodes containing an event after the restored start.

| Start stage | Episodes | Kit pickups | Treatment starts | Treatment completions | Patient shelter arrivals | Full rescues |
|---|---:|---:|---:|---:|---:|---:|
| Final treatment decision | 1,554 | 0 | 28 | 688 | 396 | 381 |
| Two treatment decisions remaining | 982 | 0 | 0 | 615 | 384 | 384 |
| Full treatment | 757 | 0 | 381 | 351 | 219 | 218 |
| Near patient approach | 3,634 | 0 | 0 | 0 | 0 | 0 |
| Feasible tick zero | 1,765 | 13 | 0 | 0 | 0 | 0 |

At its final probe, refined seed 1 completed zero rescues in every unlocked stage and timing context. Rehearsal at the tested 25% fraction failed to preserve those skills. Its furthest stage records earlier learning, and the retention probes record the later regression. The [complete matched summary](matched-summary.json) contains every seed's milestone counts and probe history.

## T22 learning-rate and entropy sweep

The inconsistent treatment learning triggered array `36150975`, which tested the four requested settings on seed zero for 100,000 charged steps each. Every setting stayed at the first treatment stage with zero validation completion in both timing contexts. Each also completed zero tick-zero rescues with 100% infeasible mobile salvage on the hard evaluation.

| Learning rate | Entropy coefficient | Charged steps | Minimum validation completion |
|---|---:|---:|---:|
| 0.0001 | 0.01 | 100,334 | 0% |
| 0.0001 | 0.03 | 100,338 | 0% |
| 0.0003 | 0.01 | 100,244 | 0% |
| 0.0003 | 0.03 | 100,257 | 0% |

The settings tied on stage advancement and validation completion. The documented tie-break selected learning rate 0.0001 and entropy coefficient 0.03 for three-seed confirmation. This selection provides no measured advantage at the sweep budget. The [sweep summary](sweep-summary.json) records the parameters and selection rule.

The persistent archives are `/projects/depa9289/Cooperative-RL/pilots/t45-refined/archives/36150875` and `archives/36150975` under the same pilot folder. Each contains all checkpoints, metrics, evaluations, source, Slurm logs and accounting, a summary, and verified checksums.

## Three-seed confirmation

Array `36151053` confirmed the selected learning rate 0.0001 and entropy coefficient 0.03 with a 200,000-step budget and the original three training seeds. All jobs completed successfully.

| Seed | Charged steps | Probe steps | Furthest stage | Tick-zero feasible rescues | Infeasible worlds with all mobile agents safe |
|---|---:|---:|---|---:|---:|
| 0 | 200,409 | 7,801 | Final treatment decision | 0 / 60 | 30 / 30 |
| 1 | 200,269 | 6,558 | Final treatment decision | 0 / 60 | 30 / 30 |
| 2 | 200,420 | 7,815 | Final treatment decision | 0 / 60 | 30 / 30 |

The final validation completion was zero in both timing contexts for every seed. Training produced 0, 1, and 0 full rescues from the final treatment stage across 6,603, 7,968, and 6,663 episodes, respectively. The setting failed the exploratory T49 screen. The [confirmation summary](confirmation-summary.json) contains the milestones and probe history. Its full checkpoint archive is `archives/36151053` under the same CURC pilot folder.

## Trajectory verification and experiment decision

Replay job `36151140` recorded and verified 1,170 tick-zero trajectories from the early and final matched-pilot checkpoints plus scripted evacuation. All six final checkpoint episode summaries matched their saved hard evaluations. Every final policy recorded zero kit pickups, treatment starts, treatment completions, patient arrivals, and gate observations in its 60 feasible tick-zero episodes. The verified traces and summary are in `/projects/depa9289/Cooperative-RL/pilots/t45-refined/replays/36151140`, with checksums.

The tested refinement and T22 settings failed to transfer rescue skills to tick zero. Training success in one default seed was followed by regression in its retention probes. T49 remains pending. The next method experiment should test retention control and the approach-to-treatment transition, using final milestone evaluations and cross-seed rescue completion as the decision measures. T42 supplies the implemented return-progress comparator, with its documented two-bin probability-cap limitation.
