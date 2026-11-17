# T45 treatment follow-up

## Replaying the first pilot

CURC job `35801575` compared six early and six final checkpoints from array `35799608` with the scripted evacuation policy. It recorded and verified T19 trajectories on the 90 frozen `hard` worlds and applied the T23 failure classifier. All six final checkpoint replays matched their saved evaluation episode summaries.

The comparison also tested each policy from the same kit-pickup, joint-treatment, and patient-carry starts. For each of the 60 feasible `hard` worlds, an always-rescue witness supplied the three simulator snapshots at their original ticks. Counts measure events after each reset, including kit pickup, treatment start and completion, and patient shelter arrival.

| Policy | Feasible tick-zero kit pickups, treatment starts, and full rescues | Treatment completions from joint-treatment starts | Full rescues from carry starts |
|---|---:|---:|---:|
| Scripted evacuation | 0 of 60 for each milestone | 0 / 60 | 30 / 60 |
| Uniform MAPPO, six checkpoints | 0 of 60 per checkpoint for each milestone | 0 / 60 per checkpoint | 0–2 / 60 per checkpoint |
| Original FBC, six checkpoints | 0 of 60 per checkpoint for each milestone | 0 / 60 per checkpoint | 30 / 60 per checkpoint |

FBC reproduced the evacuation rule's carry completion rate from the earliest saved checkpoints. One early uniform checkpoint sheltered five already-carried patients and completed two full rescues. Every final uniform checkpoint sheltered zero patients from carry starts.

The replay summary and compressed traces are in `/projects/depa9289/Cooperative-RL/pilots/t45-treatment/replays/35801575`.

```bash
PYTHONHASHSEED=0 python -m analysis.rescue_progress \
    /path/to/35799608/runs/uniform_s{0,1,2} /path/to/35799608/runs/fbc_s{0,1,2} \
    --out /path/to/replay-results
```

## Staged training pilot

The pilot assigns seeds 0–2 a budget of 200,000 joint steps each, including probes, using the original hard MAPPO config with probes every 10,000 charged steps. Training draws feasible and infeasible episodes with equal probability. Infeasible episodes always start at tick zero. The sampler uses the current checkpoint stage for 80% of feasible episodes until it reaches tick zero.

The stages start one decision before joint treatment finishes, then at the beginning of joint treatment, then just before kit pickup, and finally at tick zero. The decision immediately before treatment finishes still requires two coordinated rescue actions. The sampler advances one stage after at least four of eight validation episodes in **each** seal-timing group finish a full rescue. Each context uses 16 witnessed training layouts and eight validation layouts. Validation and the frozen `hard` evaluation reserve ordered start layouts from all training draws. Probes use separate fixed scenarios and never update policy weights.

`metrics.jsonl` records the stage used in the latest probe, the next curriculum stage, and the actual rollout counts and outcomes by start stage. Final evaluation uses all 90 `hard` worlds from tick zero with the same evaluator seed as the first pilot. For the T49 decision, this pilot requires a feasible rescue in at least two of three training seeds and at least 95% infeasible mobile salvage for every seed.

```bash
sbatch --account=ucb-general --export=ALL,CURC_PYTHON=/path/to/.venv/bin/python \
    scripts/curc/treatment.sbatch 200000 10000
```
