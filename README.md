# Failing Too Safely: Cooperative Agents Abandon Rescues They Never Learned to Attempt

This repository contains the simulator, training code, and reproducibility artifacts for a study of when cooperative reinforcement learning agents attempt or abandon a rescue. In the benchmark, three agents must respond to hidden gate closures. Matched worlds share the same history until the gates close, and an oracle certifies mission feasibility. **Rescue** measures the fraction of feasible trials in which the patient and all three mobile agents reach shelter. **Salvage** measures the fraction of mobile agents that reach shelter in infeasible trials.

Recurrent MAPPO completed 0% of feasible rescues in the tested settings, including training on feasible worlds only. Imitation of a scout using agent-visible information reached 70.30% rescue on the nominal held-out suite. Plain PPO fine-tuning lost all rescues in four of ten runs, while a decaying demonstration loss preserved rescue in all ten. Fine-tuning a multi-layout imitation policy increased rescue on the shifted layout from 10.51% to 21.67% with 99.60% salvage. Rescue averaged 5.49% across six unseen placements. [Manuscript](paper/main.tex) · [Experiment evidence](docs/paper/README.md)

## Setup

Use Python 3.12 and CPU PyTorch. Run commands from the repository root. On Linux and macOS:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
# Linux only
python -m pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
```

<details>
<summary>Windows PowerShell setup</summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Use `.\.venv\Scripts\python.exe` in place of `python` below. To set `PYTHONHASHSEED=0`, run `$env:PYTHONHASHSEED = "0"` before the command.

</details>

## Reproduce the results

Evaluate the scripted scout on the frozen 90-world hard suite as a quick check of the simulator and evaluator. The evaluation prints JSON.

```sh
PYTHONHASHSEED=0 python -m eval.run --worlds hard --policy baselines.scout_rule:ScoutRulePolicy
```

Verify the archived checkpoints and regenerate the four archived studies' result tables. Add `--replay` to verify 2,177 recorded trajectories against the simulator. Use a fresh output directory to keep the extracted studies and regenerated reports.

```sh
PYTHONHASHSEED=0 python -m scripts.verify_paper_artifacts --replay --out runs/paper-verification
```

The verifier checks 97 final checkpoints and recomputes tables from archived episode scores. To regenerate the main result plots from frozen scores, install Matplotlib and run the plotting module. The manuscript uses edited layouts of the plots in `paper/figures/`.

```sh
python -m pip install matplotlib
python -m analysis.exp4_figures --out runs/paper-figures
```

The [evidence guide](docs/paper/README.md) maps claims to protocols, per-seed results, and training entry points. It also records which experiments include checkpoints. The archived workflows run on CPU and require no cluster account.

## Repository layout

| Path | Contents |
| --- | --- |
| `coop_rescue/` | Simulator, observations, and feasibility checks |
| `mappo/`, `baselines/`, `curriculum/` | Recurrent MAPPO, imitation, rules, and scenario curricula |
| `configs/`, `eval/` | Training configurations, frozen world suites, and evaluation |
| `scripts/`, `analysis/` | Experiment entry points, table and figure generation, and replay verification |
| `artifacts/`, `docs/` | Checkpoints, recorded scores, protocols, and result tables |
| `paper/` | Anonymous manuscript source and figure assets |

The experiments cover one rescue simulator. Most layout changes vary kit and patient placements within one topology. The separate 16×16 pilot tests two grid geometries. [Layout transfer](docs/exp4-overnight/followup.md) · [Grid-size pilot](docs/grid-size-pilot/README.md)
