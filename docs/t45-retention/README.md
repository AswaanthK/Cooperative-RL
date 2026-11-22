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

## Reproduction and decision

From a source checkout on CURC, using the existing project CPU environment:

```bash
sbatch --account=ucb-general --export=ALL,CURC_PYTHON=/projects/depa9289/Cooperative-RL/.venv/bin/python scripts/curc/retention.sbatch 200000 2500 pilot
sbatch --array=0-2 --account=ucb-general --export=ALL,CURC_PYTHON=/projects/depa9289/Cooperative-RL/.venv/bin/python scripts/curc/retention.sbatch 20000 2000 p-smoke
python -m analysis.curriculum_pilot /path/to/array/runs --mode retention --out summary.json
python -m analysis.curriculum_pilot /path/to/p-smoke/runs --mode p-smoke --out p-summary.json
```

T49 starts only if final tick-zero evaluations complete at least one rescue in
at least two of the three retained seeds, and every retained seed reaches at
least 95% infeasible mobile salvage. A successful assisted start or a selected
best checkpoint alone does not pass this screen. T49 then compares U, P with
the declared adaptive cap, the selected method, and its ablation across five
matched seeds. T50 reports seed-level confidence intervals, rescue improvement,
and the survival and feasible-completion guardrails.

Run identifiers, final results, archive checksums, and the resulting decision
will be added after the submitted jobs finish.
