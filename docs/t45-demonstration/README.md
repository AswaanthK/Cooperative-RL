# Rescue learning from scout demonstrations

Both demonstration-trained policies passed the three-seed T49 rescue and
salvage screen. The previous retained FBC policies completed zero rescues from
tick zero. The recurrent actors here completed rescues in every training seed.

## Pilot method

The [saved-policy diagnostic](https://github.com/AswaanthK/Cooperative-RL/pull/24)
showed that supplying the final joint treatment decision let the previous
retained actors finish some assisted rescues. At tick zero they also needed to
learn kit pickup, approach, gate checks, and retreat. We used the existing
actor-visible `ScoutRulePolicy` to demonstrate the full decision sequence.

We fit the same recurrent MAPPO actor architecture from scratch to the
demonstrated actions. The loss combines action cross-entropy and a 0.1 weight
on the policy's evidence-status loss. The actor receives the normal local
observations, legal action masks, and its own previous status probabilities.
During training we estimate the previous status feature with a detached
forward pass. Evidence-status targets only supervise the loss. Evaluation
uses the ordinary sampled recurrent actor, including its normal reporting
head. The training here uses supervised imitation without PPO updates.

Training and validation exclude the 30 ordered start assignments in the
frozen hard suite. Layout seed 20261122 splits the remaining 90 assignments
into 72 training and 18 validation assignments before collecting examples.
The physical map and some unordered sets of starting cells are shared.
Training uses 1,296 demonstrations across the two seal timings, three seal
sets, and three commander assignments. This is 51,402 demonstrated joint
decisions per run. Each validation pass uses 108 separate worlds, including
36 infeasible worlds.

Each condition fits seeds 0–2 for 36 epochs with Adam at 0.001, batches of 32
trajectories, and validation every four epochs. The weighted condition gives
`RESCUE` decisions four times the usual action weight. The unweighted
condition uses equal action weights and the same demonstrations, settings,
and seed inputs. Checkpoint selection uses validation salvage of at least
95%, then higher validation rescue completion. Before that threshold is
reached, selection prioritizes salvage. Pilot evaluations use the selected
checkpoint from each completed run on all 90 frozen `hard` worlds, from tick
zero, with policy action seed 0.

## Results

| Condition | Seed | Selected epoch | Feasible rescues | Infeasible mobile salvage | Feasible treatments completed |
|---|---:|---:|---:|---:|---:|
| Treatment weighted | 0 | 36 | 20/60 | 86/90 (95.56%) | 41/60 |
| Treatment weighted | 1 | 28 | 15/60 | 90/90 (100%) | 33/60 |
| Treatment weighted | 2 | 28 | 23/60 | 90/90 (100%) | 44/60 |
| Unweighted | 0 | 36 | 21/60 | 89/90 (98.89%) | 42/60 |
| Unweighted | 1 | 28 | 15/60 | 86/90 (95.56%) | 35/60 |
| Unweighted | 2 | 28 | 25/60 | 90/90 (100%) | 48/60 |

The weighted policies completed 32.22% of feasible rescues on average
(sample SD 6.74 percentage points) and reached 98.52% infeasible salvage
(SD 2.57 points). The unweighted policies averaged 33.89% rescue completion
(SD 8.39 points) and 98.15% salvage (SD 2.31 points). Each condition has
three rescue-positive seeds and all three seeds at or above 95% salvage. In
this matched pilot the extra treatment weight produced a mean change of
−1.67 percentage points in feasible completion and +0.37 points in
infeasible salvage. The results support using the plain imitation policy as
a candidate and give little reason to add treatment weighting for the next
comparison. The data are exploratory and cover this map and suite.

The scout teacher itself rescued 26/60 feasible patients and salvaged all 90
mobile agents on the hard suite in the original pilot gate. Both learned
conditions still trail that rule on the same tasks. Their mean team returns
on the fixed suite were 17.62 and 17.92, respectively, compared with 29.735
for the evacuation-like T17 baseline. Rescues improved while mobile losses and
longer attempts reduced return. Infeasible salvage measures only the
infeasible worlds and therefore leaves that trade-off visible.

The new policies routinely reached and completed treatment. All 58 weighted
full rescues occurred when Gate B sealed and Gate A remained open. Among the
90 trials with Gate A sealed, the weighted policies entered carry in 60.
The patient entered carry around tick 31. For every one of those 60 states,
the evaluator's time-aware path search, using the actual fire and seal
schedule and the two-tick carry cadence, found no safe route to shelter.
All 58 Gate B sealed trials that entered carry ended in a full rescue. This
isolates the remaining weakness around an
earlier approach or earlier departure through the southern route. Hidden
fire and seal information in this path audit is evaluation data.

## Reproduce and compare

```bash
export PYTHONHASHSEED=0
mkdir -p runs/scout-weighted runs/scout-unweighted
for seed in 0 1 2; do
    python -m mappo.demonstration --seed "$seed" --threads 2 \
        --out "runs/scout-weighted/scout_s$seed"
    python -m mappo.demonstration --seed "$seed" --threads 2 --rescue-weight 1 \
        --out "runs/scout-unweighted/unweighted_s$seed"
done
python -m analysis.demonstration_pilot runs/scout-weighted/scout_s{0,1,2} \
    --out runs/scout-weighted/summary.json
python -m analysis.demonstration_pilot runs/scout-unweighted/unweighted_s{0,1,2} \
    --out runs/scout-unweighted/summary.json
```

The pilot ran on macOS CPU with PyTorch 2.15.0 and source
`74d00e1462df26673257cbf3495e98cb15ee1ce6`. All 540 tick-zero trajectories
replayed exactly and reproduced their saved evaluator summaries. The
[weighted results](weighted-summary.json) and
[unweighted results](unweighted-summary.json) include per-seed milestone
counts, validation and final metrics, chosen epochs, and checkpoint hashes.
The [carry audit](carry-reachability.json) records the per-seed route check.

The local archive `pilot-runs.tar.gz` contains all six checkpoints, configs,
validation histories, final evaluations, and replayed trajectories. Its
verified SHA-256 is
`762fa75eabfc2863ccb1724b7987fdaed093cab934f66ccab173c8f3035ab2ad`.
The source bundle and archive both have verified manifests.

The behavioral screen is complete. For T49, declare how the comparison
counts the 51,402 expert decisions, validation interactions, and 36 passes
over the demonstration data. The current pilot exports an imitation-trained
actor. A comparison that adds MAPPO fine-tuning would need to check that its
exported policies retain these rescue and salvage outcomes.
