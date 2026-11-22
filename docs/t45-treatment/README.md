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

## Results

CURC CPU array `35802015` ran source revision `3213a183da507d38e5a31d6533d230b781663e63`. All three jobs exited successfully and evaluated the same 90 worlds as the first pilot. Feasible completion was 0% ± 0 percentage points and infeasible mobile salvage was 100% ± 0 percentage points across seeds.

| Seed | Charged joint steps | Wall time | Furthest training stage | Tick-zero feasible rescues | Infeasible worlds with every mobile agent safe |
|---|---:|---:|---|---:|---:|
| 0 | 200,169 | 7:35 | Final treatment decision | 0 / 60 | 30 / 30 |
| 1 | 200,198 | 9:42 | Kit pickup | 0 / 60 | 30 / 30 |
| 2 | 200,237 | 9:12 | Final treatment decision | 0 / 60 | 30 / 30 |

Seed 1 passed the probe threshold for the final treatment decision at 40,794 charged steps and for full joint treatment at 60,962. The training logs record these full rescues per start stage.

| Training start | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Final treatment decision | 0 / 9,502 | 112 / 709 | 0 / 9,185 |
| Beginning of joint treatment | — | 226 / 431 | — |
| Kit pickup | — | 0 / 10,090 | — |
| Feasible tick zero | 0 / 2,334 | 0 / 2,913 | 0 / 2,359 |

In a separate matched checkpoint review of the final policies, seed 1 completed treatment in 51 of 60 worlds from the final treatment decision and in 37 of 60 from the beginning of treatment. It completed 26 and 16 full rescues from those starts, respectively. It completed zero treatments from kit-pickup starts. Seeds 0 and 2 and the scripted evacuation policy completed zero treatments from every matched start.

**T49 readiness.** All seeds cleared the mobile survival threshold. Zero seeds met the tick-zero rescue criterion, so the final comparison remains pending a method that can start and complete rescues from tick zero.

The persistent CURC archive is `/projects/depa9289/Cooperative-RL/pilots/t45-treatment/archives/35802015`. It contains the per-stage summary, all checkpoints and evaluations, the Slurm logs, and verified checksums in `SHA256SUMS`.

## Progress check on 2026-11-22

The CURC accounting history since November 16 contains the completed original pilot, matched replay, and staged pilot. The latest Cooperative-RL training remains array `35802015`. A new VS Code session, job `36150580`, is running. The staged pilot archive passed all six recorded checksum checks again, and its stored results confirm zero tick-zero rescues, 100% infeasible mobile salvage, and zero supported infeasibility diagnoses for every seed.

GitHub `main` remains at `c164a0c`, with no open pull requests. The replay tooling, staged curriculum, and report are committed locally on `t45-treatment-pilot`. Sharing that branch through a pull request is still pending.

## Updated next steps

1. **Share the completed T45 follow-up.** Publish `t45-treatment-pilot` and open a pull request containing the replay tooling, staged sampler, CPU launcher, and results. The recorded validation is 183 passing tests.
2. **Refine T45 around the observed gaps.** Add a checkpoint with two treatment decisions remaining and intermediate navigation checkpoints between kit pickup and treatment. Continue sampling some previously successful starts after a stage advance, and probe those stages to measure skill retention. The final seed-1 checkpoint still completes full treatment from a prepared start, so kit-to-patient navigation and treatment acquisition across seeds are the next skills to measure. The intermediate checkpoints and rehearsal are proposed changes to test.
3. **Run a matched short pilot.** Compare the current and refined staged curricula with seeds 0–2, the same charged joint-step budget, and the same tick-zero evaluation worlds. Log kit pickups, treatment starts and completions, patient arrivals, and mobile survival by actual starting stage. If the easiest stage continues to fail across seeds, use T22's learning-rate and entropy mini-sweep to test training sensitivity before increasing the full experiment budget.
4. **Prepare the final comparison when the rescue criterion is met.** Retain the exploratory criterion of a tick-zero rescue in at least two of three seeds and at least 95% infeasible mobile salvage in every seed. This is a pilot screening choice. T42, the return-progress teacher used as condition P, still needs implementation for the planned T49 comparison. T49 then runs U, P, the selected method, and a method ablation with five matched seeds. T50 reports seed-level uncertainty, rescue improvement, mobile survival, and the existing guardrail.
5. **Develop the write-up from the verified experiments.** T51–T53 can cover related work, mechanics, and methods using the baseline and pilot results. Evidence-head tasks T46–T47 become relevant if traces show gate evidence reaches the agents and its use limits performance. The existing zero-diagnosis results accompany an evacuation policy that ends before the seals occur.
