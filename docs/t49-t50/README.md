# T49 and T50 comparison checklist

The [T45 retention pilot](../t45-retention/README.md) finished with zero tick-zero
rescues in all nine runs and 100% infeasible mobile salvage in every final policy.
Its candidate reproduced the baseline's evacuation behavior. Method selection
depends on a new three-seed pilot that meets the agreed rescue and salvage screen.

| Task | Work required | Completion evidence | Status |
|---|---|---|---|
| T49.1 | Diagnose treatment acquisition from saved checkpoints and select a candidate intervention. | Measure the probability and effect of the final joint treatment decision on fixed starts. | Diagnosed. A targeted demonstration warm start is the next candidate. |
| T49.2 | Train a candidate on three matched seeds and replay its final policies from tick zero. | At least two seeds complete a rescue and every seed reaches at least 95% infeasible mobile salvage. | Gate unmet. |
| T49.3 | Freeze U, adaptive P, the qualifying method, and an ablation that removes the specific component under test. | One plan records exact samplers, overrides, seeds, counted steps, source revision, and frozen world hash. | Plan generator ready. Candidate and ablation follow the screen. |
| T49.4 | Smoke test the launcher, evaluation checks, and T50 report. | All matrix slots produce complete artifacts with expected settings. | All 20 local slots passed. |
| T49.5 | Submit and monitor the full CPU array. Recover individual failed slots if needed. | Twenty runs finish on the matched five-seed protocol. | CURC launcher prepared. |
| T49.6 | Evaluate final checkpoints on all hard worlds and archive training and evaluation data. | All 1,800 tick-zero episodes match their replays. The persistent archive includes plan, source, checkpoints, metrics, logs, and verified checksums. | Replay and file checks exercised in smoke runs. |
| T50.1 | Aggregate per-seed metrics and bootstrap uncertainty. | Tables include condition estimates and paired contrasts against U, P, and the ablation. | Report generator tested on the smoke matrix. |
| T50.2 | Check the feasible-completion tolerance and report survival and rescue outcomes. | State the 5 percentage point guardrail, the paired interval relative to that margin, the number of rescue seeds, and salvage in every method seed. | Checks implemented. Final verdict awaits T49 data. |
| T50.3 | Publish the results and limitations in the repository. | Include the per-seed table, dataset and archive references, and interpretation of any ceiling or unresolved bottleneck. | Awaits the full comparison. |

## Treatment decision diagnostic

We recovered the three final and three validation-best retained checkpoints
from the checksummed CURC archive for array `36152786`. Each policy was measured
on eight treatment-finish validation starts (four per seal timing) from its
curriculum. On each start we ran eight paired action-seed draws. The environment
starts one decision before the patient enters carry. The intervention supplied
`RESCUE` for the kit holder and one eligible partner on that decision, then the
policy controlled the continuation. The matched rollout used sampled actions
throughout. Checkpoint data stayed fixed.

| Final checkpoint | Mean probability of joint `RESCUE` | Sampled full rescues | Full rescues with treatment decision supplied | Discounted return difference |
|---|---:|---:|---:|---:|
| Seed 0 | 3.32 × 10⁻¹¹ | 0/64 | 30/64 | +2.84 |
| Seed 1 | 7.05 × 10⁻⁹ | 0/64 | 32/64 | +3.23 |
| Seed 2 | 4.55 × 10⁻¹¹ | 0/64 | 32/64 | +3.79 |

The last joint treatment choice was nearly absent in the final actors. With
that choice supplied, they completed 94 of 192 assisted rescues. Mobile
arrivals at shelter fell from 526 to 454 out of 576 on these feasible trials.
All three earlier validation-best policies completed zero full rescues even
with the same intervention. The difference is measured under each saved
policy's continuation and discount factor. These repeated assisted validation
trials do not measure tick-zero transfer.

Use a short demonstration warm start for the joint treatment action as the
next candidate. Compare it with the same initialization and curriculum
without demonstrations, check both treatment and carry outcomes, and require
the original tick-zero rescue and salvage results before selecting a method
for T49.

The [diagnostic data](treatment-decision.json) include treatment, patient
shelter, and mobile shelter counts for all six checkpoints. To reproduce the
probe after extracting the retained checkpoints from the CURC archive:

```bash
PYTHONHASHSEED=0 python -m analysis.treatment_decision \
    "$archive_extract"/runs/retained_s{0,1,2}/{checkpoint,best_checkpoint}.pt \
    --out treatment-decision.json
```

## Planned protocol

Each condition uses training seeds 0 through 4. The proposed budget is
2,000,000 charged joint steps per run, matching T17. Adaptive probes count
toward the budget. The report lists the actual charged and probe steps because
teachers can spend different portions of that budget on validation. Default
P uses the tested 80% probability cap. The proposed interval is 2,500 charged
steps, as used in the retention pilot, with a stable random stream per context.
Freeze the candidate and ablation configurations before submitting the final
array.

Each run uses the final checkpoint on the same 60 feasible and 30 infeasible
`hard` worlds, sampled action seed 0, and the policy's own reporting head.
The start tick is zero in every evaluation. The manifest records the evaluation
suite hash, and replay verifies the actual scenario and environment seed in every
trace.

The primary metric is the fraction of mobile agents salvaged in infeasible
worlds. Report feasible rescue completion, mobile deaths, supported diagnosis,
unsupported reports, and team return as well. Use five training seeds as the
independent units and 10,000 percentile bootstrap draws with bootstrap seed 0.
Subtract each comparator's result from the corresponding method seed before
bootstrapping contrasts. The feasible-completion guardrail allows a mean loss of
up to 5 percentage points against U. Report whether the lower paired 95% bound
also clears that margin. List rescue gains and the absolute 95% salvage target
separately, since U already averages zero rescues and full salvage in T17.

## Run preparation

From the comparison source checkout, prepare a short local smoke matrix with
the existing retained and one-decision samplers:

```bash
python -m scripts.comparison prepare --smoke --threads 1 --out smoke-plan.json
for task in {0..19}; do
    python -m scripts.comparison run smoke-plan.json smoke "$task"
done
python -m analysis.final_comparison report smoke-plan.json smoke/runs \
    --out smoke-results.json --markdown smoke-results.md
```

The local smoke run used source `70bf08cf3b305bc8a58ed6e3cbba18ad3df0e2ff`
with 2,000 requested steps per slot and one CPU thread. All 20 training and
evaluation jobs produced a completion record. All 1,800 trajectories matched
the saved final evaluations, and the report emitted the per-seed tables,
condition intervals, paired contrasts, and guardrail results. The short
budget exercises the pipeline. The archived T45 summary also exercised the
final-plan rejection, showing 0/3 rescue seeds and 3/3 salvage seeds.

After a candidate passes the screen, prepare the final plan with its verified
pilot summary, the condition name in that summary, and the selected ablation's
sampler name. Use the chosen shared training configuration with `--config`
when it differs from `configs/mappo_8x8.yaml`.
Run these commands from the exact source checkout or a source archive with
`source-revision.txt` containing its Git commit.

```bash
python -m scripts.comparison prepare --pilot-summary "$pilot_summary" \
    --pilot-condition "$pilot_condition" --ablation "$ablation_sampler" \
    --out comparison-plan.json
sbatch --account=ucb-general \
    --export=ALL,CURC_PYTHON=/projects/depa9289/Cooperative-RL/.venv/bin/python \
    scripts/curc/comparison.sbatch comparison-plan.json
python -m analysis.final_comparison report comparison-plan.json "$array_output/runs" \
    --out comparison-results.json --markdown comparison-results.md
```

Array tasks 0–4 run U, 5–9 run P, 10–14 run the method, and 15–19 run its
ablation. Each slot gets four CPU cores and 8 GB, with five concurrent slots
requested. The default scratch path is
`/scratch/alpine/$USER/Cooperative-RL/t49/<array-id>/`. Each slot writes its
training and evaluation logs inside its run directory. A completion record
appears after the trajectory matches the final evaluation. The report verifies
the twenty slots, budget, identical config apart from the declared condition
and seed, and the saved checkpoint, evaluation, and trace checksums.

For a failed slot, keep the original logs and submit just that index with
`sbatch --array=<index>` using the same plan and source. Bring the successful
run directory from the retry into the collection used for reporting, together
with its Slurm accounting and logs. Archive the plan, source and all complete
run directories under the persistent Cooperative-RL project directory.
