# 8×8 and 16×16 rescue pilot

This pilot compares scout imitation on the original map geometry and on a larger map with a longer patient-side route. The [frozen protocol](protocol.json) records world fingerprints, train and evaluation seeds, and fit settings. The [results tables](results.md) give each train/test pairing and rescue milestone.

## Map construction and feasibility

The 16×16 layout translates the shelter, starts, kit, and both gates four cells down and right. It moves the patient four more cells east and the fire source two more cells south. The full-height barrier has openings at `(6, 7)` and `(9, 7)`. The extra patient-side distance adds four approach moves and eight carry ticks to the scripted route. Moving the fire source two cells south gives the route twelve more ticks before fire reaches the gate. Both maps use seal ticks 12 and 16, fire ignition at tick 8, fire spread every six ticks, and a 60-tick horizon.

Closing both openings disconnects the patient from every start and from the kit. Every seal occurs by the optimistic earliest tick on which the patient could enter a gate. The oracle and the shared-post scout each provide rescue witnesses for the 144 feasible held-out worlds on each map. They also shelter all mobile agents in the 72 infeasible worlds on each map. The oracle uses the hidden schedule to witness physical feasibility. The scout uses the public map and observed gate evidence.

The scout brings the patient to shelter at a mean tick of 42 on the 8×8 map and 54 on the 16×16 map. When Gate A seals at tick 16, its carry starts on the last safe tick on both maps, tick 24 and tick 28 respectively. When Gate B seals at tick 16, the scout has 14 ticks of slack at carry start on 8×8 and five on 16×16. The shared clock keeps the longer route's timing constraint visible even with the adjusted fire location.

## Matched training and evaluation

The same ten training, four validation, and six test start groups are matched by translation. Every ordered agent assignment, commander assignment, seal outcome, and environment seed is paired between sizes. Each fit uses 1,080 teacher demonstrations, the same recurrent actor with a 5×5 local view, and the same 36-epoch training schedule with equal action weights. The final epoch is scored in every run. Each training seed, 500–502, is repeated at both sizes. Each checkpoint is evaluated on both sizes, using three matched sampled action draws per held-out world.

The pilot holds treatment, carry cadence, and reward fixed. It matches the number of demonstration episodes and records the different numbers of expert decisions and validation interactions. The larger geometry changes the patient and fire placements, coordinate normalization, and the time left after the longer route. Results measure these two layouts and this imitation recipe. The same-size cells compare performance after training on the respective layout, and the cross-size cells measure direct transfer of the saved actors.

## Findings

- Actors trained on their test grid rescued **1,229 of 1,296 feasible trials (94.83%) at each size**. The paired 16×16 minus 8×8 change was 0.00 points with a 95% seed-bootstrap interval from −1.16 to +0.93. Infeasible salvage was 98.82% on 8×8 and 99.18% on 16×16. Every same-size seed exceeded 98% salvage.
- When the 8×8 actors moved to 16×16, rescue fell to **0.00%** and salvage to **23.92%**. They picked up the kit in 65.12% of feasible trials and reached two treatment positions in 11.27%. In the infeasible trials, 1,462 of 1,479 unsheltered mobile agents were still alive at the horizon. In the reverse transfer, the 16×16 actors achieved 18.83% rescue and 93.00% salvage on 8×8.
- The 16×16 fits used **46,440 expert decisions each**, up from **37,800** on 8×8 for the same number of demonstration worlds. The experiment gives evidence that a freshly trained actor can handle the longer witnessed routes at roughly 23% more expert interactions. Direct transfer remains sensitive to the changed geometry and coordinate representation.

## Matched replay example

For seed 500 and the matched late Gate A case `start-08-0-s16-c0`, the 8×8 actor started carry at tick 24 and sheltered the patient at tick 45 on its training grid. On the 16×16 version, the same actor missed the kit and A3 had crossed by the seal. The 16×16-trained actor picked up the kit at tick 3, started carry at tick 28, and sheltered the patient at tick 57. In the two-gate closure of that same 16×16 case, the transferred actor sheltered one mobile agent and the 16×16-trained actor sheltered all three. The archive contains all five verified traces.

## Reproduce

The [results archive](../../artifacts/grid-size-pilot/grid-size-pilot-results.tar.gz) includes the six completed checkpoints, scores, training metrics, and the exact protocol. The [archive checksum](../../artifacts/grid-size-pilot/grid-size-pilot-results.tar.gz.sha256) verifies the download. Its Git bundle starts from paper-package commit `8626ccb`. Set `PYTHONHASHSEED=0`. Use the source revision named in the protocol for the fits. Use `RUN` for a new results directory and `PROTOCOL` for the frozen JSON path.

```sh
export PYTHONHASHSEED=0
python -m scripts.grid_size_pilot rules --protocol "$PROTOCOL" --size 8 --out "$RUN/scores"
python -m scripts.grid_size_pilot rules --protocol "$PROTOCOL" --size 16 --out "$RUN/scores"
python -m scripts.grid_size_pilot fit --protocol "$PROTOCOL" --size 8 --seed 500 --out "$RUN"
```

Run the report command from the report revision. `RESULTS` is the extracted archive folder.

```sh
python -m analysis.grid_size_pilot "$RESULTS" --out grid-size-report
```
