# T49 comparison and T50 analysis

The [equal-weight scout demonstration policies](../t45-demonstration/README.md)
passed the three-seed rescue and salvage screen. Subsequent PPO fine-tuning
erased almost all of those rescues. T49 therefore compares the qualified
standalone policy and its treatment supervision ablation against U and P.
All 20 CURC runs finished. The method rescued 94/300 feasible patients,
compared with zero in each comparator. Mean infeasible mobile salvage was
98.67% for the method and 100% for U and P. All five method seeds cleared
95% salvage. The [full T50 tables](comparison-results.md) report the
matched seed estimates and guardrail.

| Task | Work required | Completion evidence | Status |
|---|---|---|---|
| T49.1 | Diagnose treatment acquisition from saved checkpoints and select a candidate intervention. | Measure the probability and effect of the final joint treatment decision on fixed starts. | Diagnostic and scout imitation pilot complete. |
| T49.2 | Test the final candidate on three matched seeds. | At least two seeds rescue from tick zero and every seed reaches at least 95% infeasible salvage. | Standalone imitation passed. Warm-start PPO failed. |
| T49.3 | Freeze U, adaptive P, the method, and its ablation. | The plan records the training recipes, budgets, seeds, source, and world hash. | Plan frozen before submission. |
| T49.4 | Smoke test launch, evaluation, and reporting. | Each training path produces readable and verified artifacts. | Twenty sampler smoke slots and two new imitation slots passed locally. |
| T49.5 | Run the 20-slot CPU array. | All conditions finish on five matched seeds. | CURC array `36159316` completed all 20 tasks. |
| T49.6 | Evaluate and archive final checkpoints. | All 1,800 tick-zero episodes match their replays and the project archive verifies. | Complete. The archive contains 100 checkpoint files. |
| T50.1 | Aggregate per-seed metrics and bootstrap uncertainty. | Tables include condition estimates, paired contrasts, and completion by gate. | Complete. |
| T50.2 | Check rescue and survival. | Report the 5-point completion margin, paired intervals, and per-seed salvage. | Rescue guardrail passed. Every method seed exceeded 95% salvage. |
| T50.3 | Publish results and limitations. | Include per-seed tables, archive references, and the remaining bottleneck. | See results and the gate timing audit below. |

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

The diagnostic motivated testing whether demonstrations could teach the
full sequence from tick zero and whether PPO could preserve that skill.

The [diagnostic data](treatment-decision.json) include treatment, patient
shelter, and mobile shelter counts for all six checkpoints. To reproduce the
probe after extracting the retained checkpoints from the CURC archive:

```bash
PYTHONHASHSEED=0 python -m analysis.treatment_decision \
    "$archive_extract"/runs/retained_s{0,1,2}/{checkpoint,best_checkpoint}.pt \
    --out treatment-decision.json
```

## Warm-start PPO pilot

The three equal-weight imitation checkpoints initialized the PPO actors.
Each run used a fresh critic and optimizer, the same one-decision retention
curriculum, learning rate 0.0001, and a 100,000 additional joint-step budget.
The budget charged student decisions and curriculum probes. The original
expert and validation interactions are reported separately. The decision
rule required at least two rescue-positive seeds, 95% infeasible salvage
in all three seeds, and a loss of no more than five percentage points in
mean feasible completion against the same starting checkpoints.

| Seed | Feasible rescues, before → after | Infeasible salvage, before → after | Student steps | Curriculum probe steps |
|---|---:|---:|---:|---:|
| 0 | 21 → 0 of 60 | 98.89% → 100% | 49,915 | 51,504 |
| 1 | 15 → 0 of 60 | 95.56% → 100% | 49,861 | 51,054 |
| 2 | 25 → 1 of 60 | 100% → 98.89% | 50,570 | 50,956 |

Mean rescue completion fell by 33.33 points. The first two final policies
picked up the kit in 38 and 57 feasible trials and reached no new treatment
positions. All three policies retained at least 50% completion on each
treatment-finish probe context at the end of training. Their performance
on assisted starts therefore missed the regression that mattered from
tick zero. The pilot establishes a loss of rescue skill under this
fine-tuning recipe. It leaves the contribution of the assisted sampling
distribution and the PPO objective open.

The [warm-start summary](warm-start-summary.json) includes the original
checkpoint hashes, the final probe and replay measurements, and exact
step accounting. All 270 final trajectories matched their saved
evaluations. The separate final checkpoint probes confirmed 50% completion
in both treatment-finish contexts for each seed. The local warm-start archive
has SHA-256 `37ac119305948e5a283ea83d6bd4eebbf0ebfb533e1441d5a754c9fbaf56e939`.

## Frozen comparison protocol

| Condition | Training recipe |
|---|---|
| U | Uniform MAPPO with 50% feasible and 50% infeasible training draws. |
| P | MAPPO with the adaptive return-progress teacher and 80% timing cap. Probe every 2,500 charged steps with stable per-context randomness. |
| Method | Recurrent scout imitation for 36 epochs with equal action weights and nine validation rounds. |
| Ablation | The same imitation schedule, data, architecture, and seeds with zero loss weight on demonstrated `RESCUE` actions. Other action and status supervision stays in the fit. |

All conditions train on seeds 0 through 4. The [frozen plan](comparison-plan.json)
uses a 120,000-interaction ceiling per run for the standalone imitation
comparison. This covers the 51,402 expert decisions and even nine validation
passes using the full 60-step horizon for all 108 validation episodes.
U and P train up to the ceiling and finish their current rollout and any due
probe. The imitation conditions complete their fixed 36-epoch schedule
within it. The 36 passes reuse the same expert decisions. The analysis
reports actual expert, student, and validation interactions separately.
The earlier two-million-step T17 runs remain a historical reference.

The frozen ordered start assignments are excluded from every condition's
training and validation. The imitation conditions use a further 18 ordered
assignments for validation and one feasible world per sealed gate for every
infeasible world in their demonstrations. U and P retain their 50/50 training
mix. Access to scout supervision and these differences in training data
matter when interpreting the comparison. The paired imitation ablation
isolates the treatment action loss within the demonstration recipe.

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

## Results and gate timing

| Condition | Tick-zero rescues, seeds 0–4 | Mean feasible completion | Mean infeasible salvage |
|---|---|---:|---:|
| Uniform MAPPO | 0, 0, 0, 0, 0 | 0.00% | 100.00% |
| Adaptive Teacher P | 0, 0, 0, 0, 0 | 0.00% | 100.00% |
| Scout imitation | 18, 16, 24, 19, 17 | 31.33% | 98.67% |
| Imitation without treatment labels | 0, 0, 0, 0, 0 | 0.00% | 98.67% |

The method's feasible completion gain over U was **31.33 percentage points**
with a paired 95% interval of **28.00 to 36.00 points**. The lower bound
clears the −5 point rescue guardrail. The primary salvage outcome was
**1.33 points lower** than U and P, with a paired interval of **−2.44 to
−0.22 points**. Each of the five method seeds exceeded 95% infeasible
salvage. The two imitation conditions had equal mean salvage, and
removing direct treatment-action supervision eliminated all full rescues.
P's probabilities varied in all five seeds, reaching 33.74%–66.26%
across the two timing bins. Its final outcomes matched U.

All 94 method rescues came in the Gate B sealed worlds, where Gate A
remained open. That is **62.67% completion** in that group, with a
95% seed-bootstrap interval of **56.00% to 72.00%**. Gate A sealed worlds
had zero full rescues. The method entered carry in 96 of 150 such trials.
An evaluator-only time-aware search found no safe carry route from any of
those 96 states. At the actual treatment positions, the last safe
post-seal decision was **6–12 ticks earlier**, with a median of **seven**.
A follow-up can test earlier approach or treatment in separate validation
worlds and measure whether the carrier reaches a viable departure window
while preserving infeasible salvage.

These estimates cover five seeds on the fixed hard suite. Demonstration
supervision and the different data mix matter when comparing imitation
with PPO. The method passed the rescue guardrail and improved supported
diagnosis while trading away some infeasible salvage and team return.
The results support the selected imitation recipe and its treatment
supervision on this benchmark. Further claims about novel layouts or
training compute require separate experiments.

All 1,800 trajectories replayed exactly and matched their saved episode
evaluations. The [archive index](archive-index.json) records all 20 clean
Slurm exits, the code revision, Linux CPU environment, and verified hashes.
Runs took 2:11–8:32 per slot on Alpine. The persistent archive includes
100 checkpoint files, training and evaluation data, Slurm logs, and the
exact source and plan. The checked hash for `runs.tar.gz` is
`aaa9a1be42d65b5b0b5f331ad424de535b37d028584739c9bf38f39717d6024b`.
[CURC archive](https://ondemand.rc.colorado.edu/pun/sys/dashboard/files/fs/projects/depa9289/Cooperative-RL/pilots/t49-comparison/archives/36159316)

The matching machine-readable [comparison](comparison-results.json) and
[carry timing audit](carry-timing.json) include the estimates and individual
carry deadlines. Reproduce the audit from the extracted run directory
with `python -m analysis.carry_timing "$runs"/method_s{0,1,2,3,4} --out carry-timing.json`.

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

Prepare the standalone comparison with its verified equal-weight pilot
summary and the imitation recipe.
Run these commands from the exact source checkout or a source archive with
`source-revision.txt` containing its Git commit.

```bash
python -m scripts.comparison prepare --pilot-summary docs/t45-demonstration/unweighted-summary.json \
    --pilot-condition unweighted --recipe imitation \
    --out comparison-plan.json
sbatch --array=0-19%10 --time=00:45:00 --account=ucb-general \
    --export=ALL,CURC_PYTHON=/projects/depa9289/Cooperative-RL/.venv/bin/python \
    scripts/curc/comparison.sbatch comparison-plan.json
python -m analysis.final_comparison report comparison-plan.json "$array_output/runs" \
    --out comparison-results.json --markdown comparison-results.md
```

Array tasks 0–4 run U, 5–9 run P, 10–14 run the method, and 15–19 run its
ablation. Each slot gets four CPU cores and 8 GB, with up to ten concurrent
slots. The default scratch path is
`/scratch/alpine/$USER/Cooperative-RL/t49/<array-id>/`. Each slot writes its
training and evaluation logs inside its run directory. A completion record
appears after the trajectory matches the final evaluation. The report verifies
the twenty slots, interaction accounting, each declared training recipe,
and the saved checkpoint, training files, evaluation, and trace checksums.

For a failed slot, keep the original logs and submit just that index with
`sbatch --array=<index>` using the same plan and source. Bring the successful
run directory from the retry into the collection used for reporting, together
with its Slurm accounting and logs. Archive the plan, source and all complete
run directories under the persistent Cooperative-RL project directory.
