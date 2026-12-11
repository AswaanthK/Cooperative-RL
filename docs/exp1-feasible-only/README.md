# Exp 1: feasible-only training (proposal condition F)

**Question.** MAPPO trained on the usual 50/50 mix of feasible and infeasible worlds (U) learns to evacuate immediately and never rescues. Is that because seeing impossible missions teaches the team to give up? The proposal's condition F answers this: train on feasible worlds only and keep everything else the same.

**Setup.** `configs/mappo_8x8_feasible_only.yaml` is `configs/mappo_8x8.yaml` (the hard config) with `p_infeasible: 0.0`. The rest is unchanged: same MAPPO settings, reward, seeds 0–2 and code revision. Training ran on a Windows laptop, CPU only, 2 threads per run.

```sh
python -m mappo.train --config configs/mappo_8x8_feasible_only.yaml --run-name exp1_fonly_s0 --seed 0 --total-steps 2e6 --threads 2
python -m mappo.train --config configs/mappo_8x8.yaml               --run-name exp1_uniform_s0 --seed 0 --total-steps 2e6 --threads 2
python -m analysis.exp1_feasible_only --at-steps 5e5 --out docs/exp1-feasible-only/at-500k
```

The U runs were stopped at about 25k steps to free the CPU. They had already locked into evacuation by then, and long-run U behaviour is covered by T17 (3 seeds × 2M, 0% rescue) and by the 2M uniform controls in the publication study. The F runs are scored at the last checkpoint at or below 500k steps, the proposal's pilot budget (Section 11). They continue to 2M.

## Results ([table](at-500k/summary.md), [JSON](at-500k/summary.json), [curves](../../paper/figures/exp1_curves.png))

| Condition | Checkpoint | Hard-suite rescue (F worlds) | Hard-suite salvage (I worlds) | Return | Rescues during training | Kit pickups, final policy |
|---|---|---:|---:|---:|---:|---:|
| F, feasible only (3 seeds) | ≈495k steps | 0% / 0% / 0% | 100% / 100% / 100% | 29.73 | 0 | 0 / 60 per seed |
| U, 50/50 mix (3 seeds) | ≈25k steps | 0% / 0% / 0% | 100% / 100% / 100% | 29.73 | 0 | 0 / 60 per seed |

Both conditions collapse to "everyone runs to shelter" at the same point. Mean episode length drops from about 40 ticks to about 5 between 5k and 12k joint steps in every seed: F at 8.2k / 9.2k / 9.8k, U at 10.8k / 9.2k / 9.2k. After that, the share of PICKUP and RESCUE actions is exactly zero. One F seed shows a single noisy round at 387k steps (mean 13 ticks, still zero pickups). Training only on rescuable worlds neither delays the collapse nor reverses it.

**Why: the rescue is never discovered.** Policies that have learned nothing reach the kit often but never start treatment (600 episodes each, 10 repeats of the 60 feasible hard worlds):

| Policy | Kit pickup | Treatment started | Patient carried | Patient sheltered |
|---|---:|---:|---:|---:|
| Untrained MAPPO actor, 3 init seeds | 38.2–38.3% | 0% | 0% | 0% |
| Uniform random legal actions | 40.3% | 0% | 0% | 0% |

Treatment needs two agents on distinct cells next to the patient, one holding the kit, both choosing RESCUE for three consecutive ticks. Undirected exploration never produces this in 2,400 episodes, so PPO never observes the +50 rescue outcome. Evacuation (+30, minus the per-tick cost) is easy to find, and the policy converges to it.

## Interpretation

Over-abandonment in this task is an **exploration failure, not a side effect of exposure to infeasible missions**. Removing every impossible mission (F) leaves the outcome unchanged: 0% rescue, immediate evacuation, the same lock-in time. This rules out the explanation suggested by abstention work such as RLAAR (that impossible or abstain-worthy cases drive over-abstention) for this setting. It also explains why the curriculum teachers (D, P, FBC) could not help: a teacher that reweights scenarios cannot raise the probability of an outcome the student never reaches. It motivates demonstrations, or some other source of coordinated-rescue experience, before any feasibility-aware curriculum can act.

**Limitations.** Three seeds per condition. U was stopped early (≈25k steps) in this replication, and its long-run outcome rests on T17 and the publication controls. One map topology. The F 2M-step endpoint is still running.
