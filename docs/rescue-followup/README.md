# Rescue timing and layout transfer follow-up

This study tests whether a kit move explains pre-seal stranding, whether earlier staging recovers the late Gate A rescue, and whether access to the public map explains transfer to new kit and patient placements. The [frozen protocol](protocol.json) records seeds, placements, model settings, world fingerprints and oracle witnesses. The [results tables](results.md) give per-layout seed means and paired intervals.

## The kit move drives stranding on the tested shift

Ten archived faster-scout actors reproduced **12,960** original nominal and shifted episodes on rescue, salvage, deaths, and carry milestones. Each placement used the same held-out starts, seal outcomes, environment seeds and three action draws per world.

| Placement | Infeasible trials with an agent across at seal | Agents across at seal (A1 / A2 / A3) | Original salvage | Guard and retreat salvage | Guard and retreat rescue |
|---|---:|---:|---:|---:|---:|
| Nominal | 55 / 2,160 | 27 / 13 / 15 | 99.07% | 99.95% | 70.30% |
| Kit only | 1,959 / 2,160 | 651 / 661 / 664 | 69.24% | 99.52% | 40.14% |
| Patient only | 55 / 2,160 | 27 / 13 / 15 | 99.07% | 99.95% | 20.09% |
| Kit and patient | 1,959 / 2,160 | 651 / 662 / 664 | 69.23% | 99.52% | 20.19% |

The kit-only shift reproduced the combined shift's crossing rate. The patient-only shift retained the nominal crossing rate. On the combined shift, 1,977 agents were already across at the seal and two were on gate cells. All 1,979 ended alive on the patient side at the horizon. The matched replay for seed 200 shows A3 across by tick 5 and all three agents reaching shelter after adding the guard and retreat.

The guard masks entry from the shelter side until that agent receives evidence of the single seal event. The retreat routes an agent to shelter once it holds seal tokens for both gates. Both use the public cut and that agent's observations and accessible evidence. With the guard, the number of agents across at the seal fell to zero in all four placements. With the retreat, the lowest combined-shift salvage among the ten seeds was **96.45%**, and combined-shift rescue increased from **8.77% to 20.19%**. The remaining 31 unsheltered agents in that suite died, up from 15 under the original actor. On kit-only late Gate A, rescue fell from 55 to 1 of 1,080 even as overall kit-only rescue rose from 19.07% to 40.14%.

## One decision recovered the nominal late Gate A route

On nominal tick-16 Gate A trials, the saved actors entered carry in 1,038 of 1,080 trials. In 988 of those carries the first carry tick was one past the latest safe departure from the actual carry cell.

The original faster scout stages the rescuers at `(3, 2)` and `(4, 2)` on the shelter side. The new rule stages both at `(4, 2)`, where both gates are still visible and the route to Gate B is shorter. On a Gate A seal, the two rescuers can reach their distinct treatment positions a tick earlier. The rule waits for firsthand seal evidence and reuses the treatment and return logic. In the held-out timing replay the carry moved from tick 25 to tick 24, the last safe departure, and the patient reached shelter at tick 45.

The rule recovered **24 / 24** nominal validation rescues and **36 / 36** nominal held-out rescues in the late Gate A cell. The original rule completed zero in both. The kit-only layout showed the same gain. The shared post preserved **100% infeasible salvage** and **100% Gate B rescue** on the six held-out placements. With the patient at `(3, 6)`, the same move brought carry to tick 25 against a tick-22 deadline, leaving a three-tick gap.

The matched local-only imitation pilot reproduced the nominal timing gain. Replacing the demonstration teacher raised late Gate A rescues from **1 / 324 to 304 / 324**, a gain of **93.52 points** across three seeds. Safe carry increased from 3 to 310 of those 324 episodes. Overall nominal rescue rose from 69.98% to 94.37%, and Gate B rescue changed from 94.91% to 94.14%. Infeasible salvage was at least **97.53%** in each improved seed. Adding the guard and retreat to these actors yielded **305 / 324** late Gate A rescues and **100%** nominal infeasible salvage in all three seeds.

## Public setup information and layout variation

The rule replans with the public wall map, gate and shelter cells, kit and patient placement, and ordered team starts. It uses agent-local observations and gate evidence as the episode unfolds. The original actor gets a local view and its own coordinates. The blueprint intervention adds the same static geometry and setup positions to each learned actor's input. Local-only controls receive equal-width zeros in that part of the input. All pilot actors use the same architecture. The blueprint carries static public fields only. [Scout setup](../../baselines/always_rescue.py) · [Blueprint inputs](../../eval/rescue_followup.py)

The pilot fits five conditions on seeds 300–302. The nominal local-only pair changes the demonstration teacher and isolates the timing change. For the shared-post teacher, the four-way comparison crosses local-only versus public blueprint inputs with nominal versus varied training placements. Every fit has 1,080 matched training worlds, 36 epochs, batch size 32 and learning rate 0.001. Training variation rotates nominal and three additional kit/patient pairs through matched seal triples. The added pairs are `(2, 1)` and `(4, 7)`, `(5, 1)` and `(3, 7)`, and `(3, 1)` and `(5, 7)`. Every actor is evaluated at the last epoch in six configurations, including five placement combinations absent from training. All 4,320 frozen train, validation and test worlds passed the feasibility certificate and oracle witness check. Evaluation uses one wall topology and the same held-out start groups and environment seeds as the original study. The repeat evaluations of its layouts are targeted follow-ups, and the three-seed comparisons are exploratory.

| Shared-post actor training | Rescue over five changed placements | Infeasible salvage over five changed placements | Rescue on combined shift | Infeasible salvage on combined shift |
|---|---:|---:|---:|---:|
| Nominal demonstrations, local input | 0.23% | 84.44% | 0.00% | 72.17% |
| Nominal demonstrations, public blueprint | 3.09% | 86.29% | 0.23% | 72.07% |
| Varied demonstrations, local input | 12.53% | 97.07% | 11.03% | 98.10% |
| Varied demonstrations, public blueprint | 7.73% | 94.43% | 5.71% | 93.93% |

Varied demonstrations gave the clearest gain within the shared-post comparison. With local inputs, they added **12.30 points** of rescue and **12.62 points** of salvage over the five changed placements. The blueprint added 2.85 points of rescue with nominal demonstrations and reduced rescue by 4.80 points with varied demonstrations. Given the same public setup information as the blueprint actors, the scripted scout completed **75%** of rescues on the combined shift, where the best blueprint actor condition reached **5.71%**. The rule uses explicit route planning. Each fit charged 86,155 to 94,629 interactions for expert decisions and validation. All runs used offline imitation.

Guard and retreat gave the varied local actors **99.74%** salvage and **11.27%** rescue on the combined shift. The lowest salvage on that shift was 99.54%. The lower-kit placement still exposed a different failure. The worst varied local seed fell from 79.63% to 74.54% salvage with the guard, with all unsheltered agents dying on the shelter side. The best shared-post actor condition completed 0% of rescues on the upper-kit placement and 1.23% on the lower-kit placement.

## Reproduce

The results archive contains a Git bundle of the report branch, the protocol, 10 archived actors and 15 new checkpoints, original receipts and scores, training logs, per-episode scores, and four checked trajectory replays. Confirm the archive hashes with `shasum -a 256 -c SHA256SUMS` from the extracted directory. Set `PYTHONHASHSEED=0`, as the evaluator does for the original study.

Run new fits from a checkout of the protocol's `source_revision`. Here `RESULTS` is the extracted archive path and `NEW_RUN` is an empty destination for new results.

```bash
export PYTHONHASHSEED=0
python -m scripts.rescue_followup diagnose --source "$RESULTS/original" --seed 200 --out "$NEW_RUN/scores"
python -m scripts.rescue_followup rules --suite nominal --out "$NEW_RUN/scores"
python -m scripts.rescue_followup fit --protocol "$RESULTS/protocol.json" \
  --condition shared_nominal_local --seed 300 --out "$NEW_RUN"
```

From the report revision, regenerate tables and verify a saved replay.

```bash
python -m analysis.rescue_followup "$RESULTS" --out "$NEW_RUN/report" \
  --guarded shared_nominal_local shared_varied_local shared_varied_blueprint
python -m eval.trajectory --replay "$RESULTS/replays/shift-s200-guard_and_retreat.jsonl"
```
