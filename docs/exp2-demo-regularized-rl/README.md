# Exp 2: RL fine-tuning from imitation, with critic warm-up and a demonstration loss

**Question.** Plain PPO started from an imitation policy has erased its rescues (T49 warm start: 21/15/25 → 0/0/1 of 60). Can MAPPO fine-tune an imitation policy without that collapse?

**Setup.** All six runs start from the publication study's faster-scout imitation actors, seeds 200–202. Those actors complete about 69% of held-out nominal rescues and earn a higher return than always-evacuate (32.7 vs 29.7). Training uses the publication study's PPO configuration: the held-out test starts are excluded, one third of worlds are infeasible, the physical reward is fixed, and the learning rate is 1e-4. Each run gets 200k rollout steps. Scoring follows the publication protocol: the held-out nominal and shifted test suites, 216 worlds × 3 action draws.

| Condition | Change |
|---|---|
| plain_rl | PPO from the imitation actor (the T49 warm-start recipe, from tick zero) |
| ours | The first 50k rollout steps train the critic only, with the actor frozen. After that, PPO plus a cross-entropy loss to the faster-scout demonstrations, the same 1,080 training-world demonstrations the actor was fit on, with no new expert data. Its weight decays linearly from 1.0 to 0.1 over 150k steps. |

```sh
python -m scripts.exp2 prepare --out configs/exp2
python -m mappo.train --config configs/exp2/ours_s200.yaml --run-name exp2_ours_s200 --threads 2   # x 6 runs
python -m scripts.exp2 score --runs runs --out docs/exp2-demo-regularized-rl
```

## Update: 5 seeds and ablations (seeds 200–204)

Two ablations were added: `warmup_only` keeps the critic warm-up without the demonstration loss, and `demo_only` keeps the demonstration loss without the warm-up. Every condition now has 5 seeds. Results are on the held-out **nominal** suite:

| Policy | Rescue per seed (%) | Mean rescue | Mean salvage | Worst-seed salvage | Return |
|---|---|---:|---:|---:|---:|
| Start (imitation actor) | 69.0 / 68.5 / 69.4 / 72.7 / 73.1 | 70.6% | 98.9% | 97.7% | 33.31 |
| Plain RL | 64.1 / 69.0 / **0.0** / 66.9 / 69.0 | 53.8% | 98.6% | 96.3% | 31.85 |
| Warm-up only | 66.0 / 59.0 / **46.1** / 68.8 / 71.1 | 62.2% | 98.1% | 95.5% | 32.18 |
| Demo loss only | 70.1 / 66.7 / 72.0 / 71.8 / 72.7 | **70.6%** | **99.0%** | 97.1% | **33.33** |
| Ours (both) | 68.8 / 59.3 / 70.6 / 67.6 / 72.7 | 67.8% | 98.6% | 95.8% | 32.65 |

Shifted-suite mean rescue: start 6.9%, plain RL 10.3%, warm-up only 8.4%, demo only 11.9%, ours 13.0%. Mean salvage is 70–74% for every condition. The per-seed shifted values vary widely (0–32%).

**Updated reading.**
- **Plain RL collapses in 1 of 5 seeds** (s202 goes to always-evacuate) and loses a few points in the others.
- **The demonstration loss is the ingredient that prevents this.** Demo-only preserves the imitation policy in all 5 seeds: same mean rescue, salvage and return as the start, and its worst seed (66.7%) is the best of any fine-tuned condition.
- **The critic warm-up alone only partly helps.** No seed collapses to 0%, but s202 falls to 46%. Adding the warm-up to the demonstration loss gives no further gain: ours sits 2.8 points below demo-only, within seed noise.
- **No condition improves on the imitation policy within 200k steps on the nominal suite.** RL fine-tuning here at best preserves what was copied. The small shifted-suite rescue gains are not consistent across seeds.

## Update: longer fine-tuning (demo loss only, 1M steps, seeds 200–204)

`demo_only_long` is `demo_only` with a 1M-step rollout budget. The demonstration weight decays to 0.1 by 150k steps and then stays there. Each run is scored at its last checkpoint at or below 500k steps ([table](long-at-500k/summary.md)) and at 1M steps ([table](long-final/summary.md)). Held-out **nominal** suite:

| Policy | Rescue per seed (%) | Mean rescue | Gate B | Salvage (worst seed) | Deaths / ep | Return |
|---|---|---:|---:|---:|---:|---:|
| Start (imitation) | 69.0 / 68.5 / 69.4 / 72.7 / 73.1 | 70.6% | 95.6% | 98.9% (97.7%) | 0.20 | 33.31 |
| Demo only, 200k | 70.1 / 66.7 / 72.0 / 71.8 / 72.7 | 70.6% | 95.8% | 99.0% (97.1%) | 0.20 | 33.33 |
| Demo only, 500k | 68.5 / 66.9 / 68.3 / 69.7 / 70.4 | 68.8% | 92.4% | 98.2% (96.6%) | 0.20 | 32.69 |
| Demo only, 1M | 63.9 / 70.4 / 71.3 / 70.6 / 73.6 | 70.0% | 93.8% | **99.4% (98.6%)** | **0.15** | **34.17** |

Paired over seeds, 1M minus start, with 95% percentile bootstrap intervals over the 5 seeds:
- **Rescue:** −0.6 points [−3.1, +1.6]
- **Infeasible salvage:** **+0.56 points [+0.28, +0.83]**, positive in all 5 seeds
- **Return:** +0.86 [−0.17, +1.98]

On the shifted suite, rescue went from 6.9% to 12.5%, a change of +5.6 [−3.9, +12.8]. Salvage went from 70.1% to 72.2%. Both changes are inconsistent across seeds.

**Reading.** No run collapsed. With longer RL training under a small demonstration anchor, the policy keeps its rescue rate and becomes slightly safer: salvage rises in every seed, deaths per episode fall from 0.20 to 0.15, and return reaches 34.17, above the imitation start and above always-evacuate. The safety gain is small but consistent. The return gain does not reach significance with 5 seeds. Rescue does not improve, and late Gate A rescues stay at about 46%, which is the known timing limit of the copied staging. The trajectory is not monotone: the 500k checkpoints sit slightly below the start, and the 1M checkpoints above it. With 5 seeds and one budget, this is evidence that demonstration-anchored RL can refine safety without losing rescue. It is not evidence of a large improvement.

## First 3-seed results ([per-seed table](summary.md), [JSON](summary.json))

Held-out **nominal** suite, seed means:

| Policy | Feasible rescue | Seeds | I salvage | Return |
|---|---:|---|---:|---:|
| Start (imitation actor) | 69.0% | 69.0 / 68.5 / 69.4 | 98.6% | 32.74 |
| Plain RL | 44.4% | 64.1 / 69.0 / **0.0** | 99.2% | 31.47 |
| Ours | 66.2% | 68.8 / 59.3 / 70.6 | 98.4% | 32.17 |

Held-out **shifted** suite (kit and patient moved), seed means: rescue was 6.3% for the start actor, 7.5% for plain RL and 13.6% for ours. Salvage was 70.8%, 78.7% (because seed 202 evacuates everything) and 71.6%.

**Training curves** (feasible completion in training rollouts, at about 10k / 60k / 200k steps):
- plain_rl s200: 0.64 / 0.43 / 0.62
- plain_rl s201: 0.64 / 0.22 / 0.70
- plain_rl s202: 0.78 / 0.07 / **0.00**, collapsed to always-evacuate
- ours: 0.64–0.75 / 0.61–0.66 / 0.64–0.71 in all three seeds, with no dip

## Interpretation

- **Plain RL is unstable.** Every seed's rescue rate drops sharply once PPO updates begin (to 7–43% by about 60k steps). One seed in three never recovers and ends as always-evacuate, which reproduces the T49 warm-start collapse. The likely cause is a randomly initialized critic: its advantages are noise at the start, and the evacuation optimum is close by.
- **The critic warm-up plus demonstration loss removes the collapse.** No seed dips during training, and all three keep their rescues on held-out worlds.
- **It does not yet improve on imitation** on the nominal suite (66.2% vs 69.0%, return 32.17 vs 32.74). Seed 201 lost about 9 points of rescue, and its salvage, 95.8%, is just above the 95% target. Shifted-layout rescue roughly doubled (6.3% to 13.6%) but stays low, and shifted salvage is unchanged at about 71%.
- **Limitations.** Three seeds. 200k steps. No ablation yet separating the warm-up from the demonstration loss. The shifted-suite gain is noisy: it comes mostly from seed 200, at 29.6%.
