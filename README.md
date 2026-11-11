# Learning to Fail Safely Together: 8x8 rescue + MAPPO baseline

```
coop_rescue/        simulator (no RL code in here)
  config.py         ScenarioConfig, 8x8 fixture map, training-scenario sampler
  env.py            RescueParallelEnv: tick order, evidence tokens, radio, report audit
  oracle.py         BFS + public earliest-patient-exit bound (cut certificate validity)
  scripted.py       the six hand-scripted trajectories from the 8x8 report
mappo/              recurrent MAPPO baseline (shared GRU actor, centralized critic)
  model.py  rollout.py  train.py  evaluate.py
configs/mappo_8x8.yaml
tests/              fixture rewards (47.78, 28.98, 47.58, 28.78, 7.94, 28.79) + mechanics
```

## Setup
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt   # CPU torch is fine
.venv\Scripts\python -m pytest -q
```

## Run
```
.venv\Scripts\python -m mappo.train --run-name baseline_s0 --seed 0
.venv\Scripts\python -m mappo.evaluate --checkpoint runs\baseline_s0\checkpoint.pt --episodes 200
.venv\Scripts\python -m mappo.evaluate --random --episodes 200   # untrained reference
```
Per-iteration metrics go to `runs/<name>/metrics.jsonl`.

## MVP deviations from the proposal (deliberate, revisit later)
- 8x8 fixture map only; no procedural bank, no A (ambiguous) stratum.
- SHARE uses a fixed rule (newest unsent gate token per gate, SEALED first, max 2): the proposal's "fixed protocol" fallback.
- Report citations are automatic (commander's own minimal certificate for the chosen status) instead of a learned pointer head.
- Feasibility labels come from construction (cut / no cut). `rescue_reachable_now` ignores fire and time. The full certifying planner is still TODO.
- Recurrent training replays whole episodes (≤60 ticks) rather than 16-step chunks.
- Moves into walls/sealed gates are action-masked (both are visible in the 5x5 window).
