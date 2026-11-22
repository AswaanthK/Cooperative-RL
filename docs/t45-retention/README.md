# T45 retention and one-decision pilot

This follow-up tests whether preventing treatment forgetting and making every
approach transition one decision smaller improves rescues from normal starts.
The simulator, physical reward, actor inputs, MAPPO settings, stratum quota,
and frozen hard evaluation worlds stay fixed.

## Controller and starts

`teacher_fbc_onestep` replays successful scripted trajectories at their true
simulator tick. It starts one decision before treatment completes, then two
decisions before completion, then before full treatment, then at every earlier
decision back through patient approach and kit pickup to tick zero. Different
trajectory lengths are padded at tick zero. Consecutive stages therefore
differ by zero or one physical decision for every reference trajectory.
Training layouts exclude both the held-out probe layouts and frozen test
layouts. The reference policy supplies simulator starts, never student actions.

`teacher_fbc_retained` adds retention control to the same ladder. Each stage
requires at least 50% full rescue completion in each timing context on two
consecutive probe rounds. Every earlier unlocked stage must also pass. A lost
mastered stage becomes the training stage again. All stages ever unlocked
remain in the probe set, and 25% of eligible assisted feasible draws rehearse
mastered stages, including while recovering an earlier skill.

The best checkpoint is ranked lexicographically by the consecutive solved
stage count, mean completion at the first unsolved stage, minimum completion
across retained stages, and infeasible mobile salvage. A worse probe score
restores the best actor, critic, and optimizer. Charged steps, iteration count,
random-number streams, and curriculum history continue forward. Partial
progress on the first stage is protected too. `best_checkpoint.pt` is saved
atomically, and per-iteration flags record saves and recoveries.

This is an exploratory checkpoint-selection rule. It repeatedly uses a small
held-out validation bank and can overfit it. The 95% salvage threshold is the
final pilot screen, while validation salvage is logged and breaks ties in
checkpoint selection.

## Matched experiment

| Setting | Value |
|---|---|
| Conditions | Prior refined sampler, one-decision stages, one-decision stages with retention |
| Matched training seeds | 0, 1, 2 in every condition |
| Budget | 200,000 charged joint steps, including all training probes |
| Probes | Every 2,500 charged steps, four fixed worlds per timing context |
| Feasible stage threshold | 50% completion in both seal-tick contexts, twice consecutively |
| Training settings | Learning rate 0.0003, entropy 0.01, other settings in `mappo_8x8.yaml` |
| Evaluation | 90 fixed `hard` worlds, evaluation seed 0, sampled policy actions |
| CPU allocation | Four cores and 8 GB per array task |

The shorter probe interval and four-world validation contexts apply equally
to all three conditions. They differ from the previous 10,000-step interval
and eight-world contexts. All conditions enable `probe_context_rng`, which
uses a stable random seed per context. Unlocking another stage therefore
cannot change the sampled action noise of an existing retention probe.
The legacy flattened probe stream remains the default for old configurations.
Retention additionally probes infeasible tick-zero
worlds, so its charged evaluation cost can leave fewer student-update steps.
Report that cost alongside total steps. Stop after the final rollout and
probe, so a run can slightly exceed its requested budget.

Both final and validation-best retained checkpoints are evaluated from tick
zero. Recorded trajectories must replay exactly and reproduce the saved
episode evaluations. Separate post-training stage probes measure the actual
saved policies. Training probe scores immediately before a recovery describe
the pre-recovery policy and must not be described as final retained skill.
Post-training evaluation steps do not count as student training.

Milestone counts separate inherited treatment positioning from newly reaching
two distinct adjacent treatment positions with a kit holder. They also count
kit pickup, joint-treatment initiation, treatment completion, and patient
arrival at shelter. Assisted-stage success and tick-zero success are reported
separately.

## T42 cap check

The historical 25% cap becomes 50% in a two-bin stratum, forcing equal timing
sampling. The opt-in `sampler_options.teacher_p.sampling_cap: 0.8` permits
adaptation. Unit tests change one context's return and verify that its weight
rises above 50%. A three-seed CPU smoke run uses the 80% cap, a 20,000-step
budget, and 2,000-step probes to verify probability changes in real training.
Default configurations retain their historical cap.

CURC array `36152787` completed all three smoke seeds with exit code zero.
Every seed produced nonuniform sampling. The probability ranges for seal tick
12 were 41.87–51.09% in seed 0, 49.83–59.15% in seed 1, and 36.12–50.00% in
seed 2. Seal tick 16 received the complementary probability. Each final smoke
policy completed 0 of 60 feasible rescues and sheltered all mobile agents in
all 30 infeasible worlds. These short runs validate adaptation, rather than
demonstrating a rescue benefit. The [machine-readable smoke results](p-summary.json)
include both timing-bin ranges and matched trajectory milestone counts.

## Reproduction and decision

From a source checkout on CURC, using the existing project CPU environment:

```bash
sbatch --account=ucb-general --export=ALL,CURC_PYTHON=/projects/depa9289/Cooperative-RL/.venv/bin/python scripts/curc/retention.sbatch 200000 2500 pilot
sbatch --array=0-2 --account=ucb-general --export=ALL,CURC_PYTHON=/projects/depa9289/Cooperative-RL/.venv/bin/python scripts/curc/retention.sbatch 20000 2000 p-smoke
PYTHONHASHSEED=0 python -m analysis.curriculum_pilot /path/to/array/runs --mode retention --out summary.json
PYTHONHASHSEED=0 python -m analysis.curriculum_pilot /path/to/p-smoke/runs --mode p-smoke --out p-summary.json
```

T49 starts only if final tick-zero evaluations complete at least one rescue in
at least two of the three retained seeds, and every retained seed reaches at
least 95% infeasible mobile salvage. A successful assisted start or a selected
best checkpoint alone does not pass this screen. T49 then compares U, P with
the declared adaptive cap, the selected method, and its ablation across five
matched seeds. T50 reports seed-level confidence intervals, rescue improvement,
and the survival and feasible-completion guardrails.

## Completed results, 22 November 2026

CPU array `36152786` finished all nine tasks with exit code zero. Each ran
200,000 requested joint steps and 80 training probe rounds. All remained at
`treatment_finish`. Every current-stage completion score was zero throughout
training. The separate final probe pass completed zero treatments and zero
rescues in all eight feasible assisted worlds for every saved final policy.
No stage was mastered, so the retained runs made zero stage revisits and zero
checkpoint recoveries. The controlled trainer test exercises recovery of the
actual actor, critic, and optimizer after a synthetic skill loss. This pilot
does not establish an empirical benefit from recovery or smaller approach
steps because neither mechanism reached a learned stage to operate on.

| Condition | Seed | Charged steps | Probe steps | Assisted episodes | Treatments completed | Assisted full rescues |
|---|---:|---:|---:|---:|---:|---:|
| Refined | 0 | 200,253 | 11,173 | 8,731 | 4 | 0 |
| Refined | 1 | 200,264 | 14,386 | 7,320 | 6 | 1 |
| Refined | 2 | 200,216 | 14,348 | 7,257 | 3 | 0 |
| One decision | 0 | 200,421 | 14,215 | 7,228 | 4 | 0 |
| One decision | 1 | 200,264 | 14,386 | 7,320 | 6 | 1 |
| One decision | 2 | 200,216 | 14,348 | 7,257 | 3 | 0 |
| Retained | 0 | 200,507 | 18,529 | 7,038 | 4 | 0 |
| Retained | 1 | 200,261 | 18,432 | 7,134 | 6 | 1 |
| Retained | 2 | 200,262 | 18,463 | 7,063 | 3 | 0 |

Assisted starts already contain two completed treatment decisions and agents
in treatment positions. A completion counts the student's final treatment
decision. A treatment start counts a new attempt after inherited progress
has been interrupted. These counts can therefore differ. In the retained
condition, 13 of 21,235 assisted training episodes completed treatment
(0.061%), two delivered the patient to shelter, and one sheltered the full
team and patient. Its 5,478 feasible tick-zero training episodes had 31 kit
pickups and zero treatment-position arrivals, treatment starts, treatment
completions, or patient shelter arrivals. The complete per-stage counts for
all conditions are in [retention-summary.json](retention-summary.json).

| Final checkpoint, seeds 0–2 | Feasible full rescues per seed | Infeasible salvage per seed | Mean return |
|---|---|---|---:|
| Refined | 0/60, 0/60, 0/60 | 100%, 100%, 100% | 29.735 |
| One decision | 0/60, 0/60, 0/60 | 100%, 100%, 100% | 29.735 |
| Retained | 0/60, 0/60, 0/60 | 100%, 100%, 100% | 29.735 |

Across three seeds, the sample SD is zero for each listed outcome in every
condition. Final tick-zero trajectories recorded zero gate observations,
kit pickups, treatment-position arrivals, joint-treatment starts, treatment
completions, and patient shelter arrivals. These outcomes match the
[T17 evacuation-like baseline](../t17-curc-baseline/README.md).

The retained sampler saved validation-best checkpoints at 13,376, 9,007,
and 11,437 charged steps for seeds 0, 1, and 2. Each still rescued 0 of 60
patients from tick zero. Their infeasible salvage rates were 96.67%, 94.44%,
and 95.56%, respectively. Their separate assisted probes also completed
zero treatments. The small validation bank selected early evacuation
policies rather than retained treatment skill, and did not guarantee the
95% survival target on the frozen test worlds. The declared screen uses the
final checkpoint, whose salvage was 100% in every seed.

**Decision: T49 and T50 remain pending.** Zero of three retained seeds meet
the tick-zero rescue requirement. The next experiment should establish
reliable completion of the earliest treatment stage on held-out worlds.
Inspect joint RESCUE action probabilities and advantages at that decision
before extending budgets or making claims about the unvisited approach
stages. A brief demonstration warm start is a candidate to compare with
the same physical reward. The checkpoint restoration and one-decision
ladder are available for that follow-up.

## Verification and archives

The training source was commit
`22fa950b116fc53afc9a70b5f8cdce1919eb91e7`. All 198 tests passed locally,
in the CURC CPU environment, and in PR CI on Linux, macOS, and Windows.
`bash -n` validated the launcher. All 1,350 tick-zero trajectories from
the nine final curriculum policies, three retained best policies, and three
P smoke policies replayed exactly and reproduced their saved evaluations.
Replays use `PYTHONHASHSEED=0`, matching the recorded runs.

Persistent project archives are under
`/projects/depa9289/Cooperative-RL/pilots/t45-retention/archives/`.
Each contains all run files, checkpoints, configs, metrics, evaluations,
trajectories, Slurm logs, accounting, exact source, and a checksum manifest.
The curriculum archive also contains the exported probe history.

| Array | Purpose | Jobs | Checkpoint files | SHA-256 of `runs.tar.gz` |
|---|---|---:|---:|---|
| `36152786` | Matched curricula | 9 | 67 | `cefeae92a077909cf71d996a5a8d27492bb9ff7974aec29128fe1acbe6fc9707` |
| `36152787` | T42 cap smoke | 3 | 6 | `63fdd89e5b67ac5135879a4714b8a0d717006a9793f205ee05d440036be7d400` |

All recorded archive checksums were read back and verified. The downloaded
summaries and probe history also match their archived SHA-256 values. See
[archive-index.json](archive-index.json) for exact paths, source and data
checksums, job exits, resource allocations, and elapsed times. Curriculum
jobs took 5:38–10:58, and cap smoke jobs took 1:12–1:19.
[learning-history.json](learning-history.json) preserves every probe round's
stage scores and checkpoint events.
