# Matched Gate A replay examples

Both cases use held-out assignment `start-08-0-s12-c0`, with Gate A
sealing at tick 12. The learned policies use action draw 0. The
time-aware route audit defines the deadline at the actual carry cell.

| Suite and training seed | Policy | Treatment begins | Carry begins | Last safe departure | Patient sheltered | Mobile agents sheltered |
|---|---|---:|---:|---:|---:|---:|
| Nominal, 208 | Original scout imitation | 30 | 32 | 24 | — | 1/3 |
| Nominal, 208 | Faster-scout imitation | 19 | 21 | 24 | 42 | 3/3 |
| Shifted, 200 | Faster-scout imitation | 23 | 25 | 22 | — | 1/3 |
| Shifted | Faster scout rule | 20 | 22 | 22 | 45 | 3/3 |

On the nominal map the revised demonstrator's student reached carry 11
ticks earlier than the original student. On the shifted map the rule
adapted its route to the repositioned kit and patient and departed at the
deadline. The learned actor reached carry three ticks after its deadline.
These two cases illustrate the timing measurements in the aggregate
tables.

The archived `replay-examples.jsonl` files contain the decision traces in
`jobs/confirmation/scout_imitation_s208/`,
`jobs/confirmation/faster_scout_imitation_s208/`,
`jobs/confirmation/faster_scout_imitation_s200/`, and
`jobs/rules/faster_scout_rule/`. Replay a trace with
`PYTHONHASHSEED=0 python -m eval.trajectory --replay /path/to/replay-examples.jsonl`.
All 366 examples in the review bundle replayed exactly and matched their
saved evaluation scores.
