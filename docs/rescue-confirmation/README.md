# Fire retreat and shifted rescue confirmation

This study follows the [timing and layout results](../rescue-followup/README.md). It tests early retreat from observed fire, audits the late Gate A timing limit, and compares learned rescue with explicit public-map navigation on new placements.

## The lower-kit failure and its repair

The archived actor for seed 302 reached shelter with **483 of 648** mobile agents across 216 infeasible lower-kit trials. All 165 unsheltered agents died. We replayed the 164 trials with a death and reproduced the archived outcomes exactly. In **164 of 165** deaths, the agent saw fire at tick 9 and died at tick 20 at `(7, 2)`. At death it had evidence that Gate B had sealed and was still missing Gate A evidence. In 161 of those 164 losses, the agent waited on every decision from the time it first saw fire through the fatal tick. The remaining death occurred at `(3, 0)` at tick 32.

The visible-fire guard adds a retreat when the proposed action would end adjacent to or in fire the agent has observed on the shelter side. The agent commits to shelter once the guard triggers. It takes a route that avoids the observed flames and their fringe when possible, then falls back to a route that avoids the observed flames. The rule uses each agent's observations, local evidence and the public map. It keeps rescue navigation and treatment decisions with the actor until the safety condition applies. On the same 216 trials, all **648 of 648** agents sheltered. In the paired replay, A2 leaves the corner at tick 15 and shelters at tick 23. The original A2 waited there and died at tick 20.

## Earlier positioning on late Gate A

With the shifted patient at `(3, 6)` and Gate A sealed at tick 16, both scripted approaches start carry at tick 25. The latest safe carry from either of their best treatment cells is tick 22. Free placement anywhere on the shelter side would still require carry at tick 24 at the earliest. This bound assumes the rescuers have the kit ready, know the open gate as the seal occurs, and take the shortest approach without interruption from fire. It considers each ordered pair of distinct treatment cells and the safe carry deadline from the carrier's own cell. **The two-tick gap persists even under those allowances.**

The successful oracle witness carries by tick 12 after entering the patient side before the seal. It illustrates what the extra approach time buys when the gate outcome is known. The guarded comparison keeps both agents on the shelter side until seal evidence and checks if faster positioning helps the feasible cases within that constraint.

The coordinated scout chooses two distinct treatment cells that minimize the slower approach plus the carrier's return cost. The navigation intervention scripts that scout's movement and staging actions, including the route out. At kit pickup and joint treatment it leaves each actor responsible for selecting the interaction. A learned decision that would leave an assigned interaction position is held at that position until the actor acts or the route changes. This condition tests how much of the rescue gap comes from reaching the right positions. The [per-gate milestone table](results.md#first-missed-stage-on-routes-the-coordinated-scout-completes) compares the same cases on which the coordinated scout completes a rescue.

In one matched shifted trial with an earlier Gate A seal, the fire-guarded actor picked up the kit at tick 5 but never reached two distinct treatment positions. At tick 22 the two remaining rescuers were at `(6, 7)` and `(7, 4)`. Planned navigation put the pair in the treatment positions by tick 18, started carry at tick 22 and brought the patient to shelter at tick 45.

## Fresh confirmation

Seeds 400–402 fit fresh shared-post actors on 1,080 varied demonstration worlds with the previous 36-epoch recipe. They use identical checkpoints within each comparison. The three policies use the crossing guard with cut retreat, add visible-fire retreat, or add both visible-fire retreat and planned navigation. The shared-post scout and coordinated scout supply scripted comparisons. The [protocol](protocol.json) pins all settings, placements, seeds and world fingerprints.

The confirmation reuses the six held-out start groups and adds three previously unseen kit/patient placements. Each placement has 216 matched worlds, covering both single-gate outcomes and the infeasible cut at ticks 12 and 16. A new environment seed offset gives every actor three fresh action draws per world. The archive records feasible oracle rescues and infeasible salvage witnesses for every world. The 95% infeasible salvage criterion is evaluated on every training seed in each placement. The [results tables](results.md) report rescue by gate and time, salvage and seed-paired differences.

Both visible-fire variants reached **100% infeasible salvage in all three seeds on all six placements**. On the combined shift, planned navigation increased rescue from **8.18% to 57.33%**, a paired gain of **49.15 points** across the three seeds. Across the three fresh layouts, rescue with planned navigation was **50.00%, 39.74%, and 70.45%**. The fire-guarded actors completed zero rescues on those layouts before the navigation intervention. On the nominal layout, planned navigation reduced rescue from **83.41% to 64.35%**, driven by lower Gate A completion. The fire retreat alone preserved the nominal rescue rate.

On shifted worlds the scout could rescue, 695 of 866 misses under the fire guard first failed at kit pickup or treatment positioning. Planned navigation completed every Gate B rescue on that shift. In the earlier Gate A group, it reached carry in 319 of 324 trials. Of these, 224 entered carry outside the safe window and failed to shelter the patient. The late Gate A group stayed at zero rescue under the shelter-side constraint. The three fits used 37,680 expert decisions each and 53,225 to 54,895 validation interactions.

## Reproduce

The archive includes the source branch, the frozen protocol, the old checkpoint and scores used in the replay audit, the three new checkpoints, training logs, scores and replays. Set `PYTHONHASHSEED=0`. Run fits from the protocol's source revision. Use `RESULTS` for the path to the extracted archive and `NEW_RUN` for a new output path.

```bash
export PYTHONHASHSEED=0
python -m scripts.rescue_confirmation diagnose --source "$RESULTS/archived" --out "$NEW_RUN/diagnosis"
python -m scripts.rescue_confirmation fit --protocol "$RESULTS/protocol.json" --seed 400 --out "$NEW_RUN"
python -m scripts.rescue_confirmation score --protocol "$RESULTS/protocol.json" --out "$NEW_RUN/scores"
```

Use the report revision for aggregation and trajectory verification.

```bash
python -m analysis.rescue_confirmation "$RESULTS" --out "$NEW_RUN/report"
python -m eval.trajectory --replay "$RESULTS/diagnosis/lower-kit-after.jsonl"
```
