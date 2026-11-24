# Learning to Fail Safely Together: 8x8 rescue + MAPPO baseline

[Paper results, figures, and evaluated checkpoints](docs/paper/README.md)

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
Use 64-bit Python 3.12 and Git. The 8×8 simulator and MAPPO trainer run on CPU. The test workflow uses Python 3.12 on Windows, macOS, and Linux.

```sh
git clone https://github.com/AswaanthK/Cooperative-RL.git
cd Cooperative-RL
```

**Windows (PowerShell or Command Prompt)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\pytest.exe -q
```

**macOS**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/pytest -q
```

**Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/pytest -q
```

On Windows and Linux the first install selects the CPU wheel. The requirements install then reuses that wheel. On macOS, install PyTorch from PyPI with the rest of the requirements. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/)

Run tests from the repository root. The suite checks all six reference trajectories. If your virtual environment is active, `pytest -q` uses the same test configuration.

## Run

On Windows, use `.\.venv\Scripts\python.exe` in place of `.venv/bin/python`.

```sh
.venv/bin/python -m mappo.train --run-name baseline_s0 --seed 0
.venv/bin/python -m mappo.evaluate --checkpoint runs/baseline_s0/checkpoint.pt --episodes 200
.venv/bin/python -m mappo.evaluate --random --episodes 200   # untrained reference
```
Per-iteration metrics go to `runs/<name>/metrics.jsonl`.

To estimate training wall time, benchmark rollout collection and the PPO update on the machine you plan to train on. Use the PyTorch thread count intended for training.

```sh
.venv/bin/python -m scripts.benchmark --iterations 10 --warmup 1 --threads 4
```

## MVP deviations from the proposal (deliberate, revisit later)
- 8x8 fixture map only; no procedural bank, no A (ambiguous) stratum.
- SHARE uses a fixed rule (newest unsent gate token per gate, SEALED first, max 2): the proposal's "fixed protocol" fallback.
- Report citations are automatic (commander's own minimal certificate for the chosen status) instead of a learned pointer head.
- Feasibility labels come from construction (cut / no cut). `rescue_reachable_now` ignores fire and time. The full certifying planner is still TODO.
- Recurrent training replays whole episodes (≤60 ticks) rather than 16-step chunks.
- Moves into walls/sealed gates are action-masked (both are visible in the 5x5 window).
