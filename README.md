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
Needs Python 3.11+ (tested on 3.12) and git. Everything runs on CPU; a GPU is not needed, since the bottleneck is the Python simulator and the small GRU.

**Windows (PowerShell or cmd)**
```
git clone https://github.com/AswaanthK/Cooperative-RL.git
cd Cooperative-RL
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
```

**macOS**
```
git clone https://github.com/AswaanthK/Cooperative-RL.git
cd Cooperative-RL
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

**Linux**: install the CPU-only torch wheel first. The default PyPI wheel bundles CUDA (~2 GB):
```
git clone https://github.com/AswaanthK/Cooperative-RL.git
cd Cooperative-RL
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Expected: `22 passed` (more as tests are added). After activating the venv (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS/Linux), plain `python` and `pytest -q` work too. CI runs the same tests on all three OSes for every push and PR (`.github/workflows/tests.yml`, added by T02).

**Troubleshooting**
- `ModuleNotFoundError: coop_rescue`: run commands from the repo root.
- Torch install fails on Windows: make sure you're on 64-bit CPython from python.org, not the Microsoft Store build.
- Training is slow: see the T03 throughput numbers in AGENTS.md Results (~2–3 h per 1M joint steps on a laptop CPU), and try `torch.set_num_threads(4)`.

## Run
Commands are shown Windows-style; on macOS/Linux use `.venv/bin/python` and forward slashes.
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
