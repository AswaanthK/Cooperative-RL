# Exp 4: 1M-step controls, more seeds, Teacher D over layouts, self-imitation

The [CURC follow-up](followup.md) extends standard self-imitation to ten seeds,
adds a multi-layout transfer pilot, and links the paper figures. The tables below
preserve the original overnight batch. See [summary.md](summary.md) for the combined scores.

**Questions.**
1. Does plain PPO fine-tuning still erase the imitation actor's rescues when it
   gets the same 1M-step budget as Exp 2's `demo_only_long`? (Exp 2 had no 1M
   plain-RL control.)
2. Does the demonstration-anchored result hold up with 10 seeds instead of 5?
3. Does an adaptive teacher (proposal §7 Teacher D) over kit/patient placements
   do better than uniform layout randomization?
4. Can self-imitation learning (SIL; Oh et al., 2018) on the student's own
   successful episodes improve on the demonstration anchor?

**Setup.** All runs start from the publication study's faster-scout imitation
actors and use the Exp 2 PPO setup (held-out test starts excluded, 1/3
infeasible worlds, fixed physical reward, lr 1e-4) for 1M rollout steps. The
demonstration loss decays 1.0 → 0.1 over 150k steps, then holds. Scoring uses
the publication study's held-out nominal and shifted suites with action draws
0–2, and (for the layout conditions) the six held-out Exp 3 placements.

| Condition | Seeds | What changes |
|---|---|---|
| `start` | 200–209 | the untouched imitation actor |
| `plain_rl_long` | 200–209 | plain PPO |
| `demo_only_long` | 200–209 | PPO + decaying demonstration loss (200–204 are the Exp 2 runs) |
| `demo_sil` | 200–204 | `demo_only_long` + SIL, coefficient 0.1 |
| `demo_sil_strong` | 200–204 | `demo_only_long` + SIL, coefficient 1.0 |
| `demo_varied_long` | 200–204 | `demo_only_long` + uniform layout randomization (4 training placements) |
| `teacher_d_layouts` | 200–204 | `demo_only_long` + Teacher D over (placement × seal tick) bins, probes every 50k steps, 25% cap |

SIL keeps the 512 most recent episodes and, after each PPO update, takes 4
extra gradient steps on 8 sampled episodes with the loss
−log π(a|s)·(G − V(s))₊ + 0.01·½(G − V(s))₊², so the actor only imitates its
own actions where they did better than the critic expected. Code:
`SelfImitationBuffer` / `self_imitation_loss` in `mappo/train.py`,
`curriculum/layout_teacher.py`, `scripts/exp4.py`. Tests:
`tests/test_exp3_options.py`.

## Results

Full tables, per-seed values and every paired comparison: [summary.md](summary.md).

### Held-out nominal suite

| Condition | Seeds | Rescue | Salvage | Deaths/ep | Return |
|---|---:|---:|---:|---:|---:|
| `start` | 10 | 70.30% | 99.07% | 0.19 | 33.34 |
| `plain_rl_long` | 10 | 35.72% | 99.77% | 0.04 | 32.89 |
| `demo_only_long` | 10 | 70.30% | 99.44% | 0.10 | 34.72 |
| `demo_sil` | 5 | 71.16% | 99.60% | 0.10 | **35.52** |
| `demo_sil_strong` | 5 | 72.41% | 99.48% | 0.11 | 35.20 |
| `demo_varied_long` | 5 | 6.02% | 99.91% | 0.00 | 30.10 |
| `teacher_d_layouts` | 5 | 8.43% | 99.97% | 0.01 | 30.27 |

Paired differences (seed-matched, 95% bootstrap CI over seeds):

| Comparison | Seeds | Δ rescue (pp) | Δ salvage (pp) | Δ return | Δ deaths/ep |
|---|---:|---:|---:|---:|---:|
| `plain_rl_long` − `start` | 10 | −34.58 [−53.03, −16.64] | +0.69 [+0.37, +1.03] | −0.45 [−2.07, +1.09] | −0.16 [−0.19, −0.11] |
| `demo_only_long` − `plain_rl_long` | 10 | +34.58 [+16.27, +53.56] | −0.32 [−0.68, +0.06] | +1.83 [+0.19, +3.52] | +0.07 [+0.02, +0.11] |
| `demo_only_long` − `start` | 10 | +0.00 [−1.55, +1.32] | +0.37 [+0.11, +0.62] | +1.38 [+0.59, +2.18] | −0.09 [−0.14, −0.05] |
| `demo_sil` − `demo_only_long` | 5 | +1.20 [−1.30, +4.26] | +0.15 [+0.00, +0.34] | +1.35 [+0.44, +2.52] | −0.05 [−0.10, −0.02] |
| `demo_sil_strong` − `demo_only_long` | 5 | +2.45 [−0.28, +5.51] | +0.03 [−0.65, +0.56] | +1.03 [+0.63, +1.42] | −0.04 [−0.09, −0.01] |

### Held-out shifted suite (kit and patient moved)

| Condition | Seeds | Rescue | Salvage | Return |
|---|---:|---:|---:|---:|
| `start` | 10 | 8.77% | 69.23% | 12.79 |
| `plain_rl_long` | 10 | 2.01% | 81.79% | 21.66 |
| `demo_only_long` | 10 | 12.11% | 72.16% | 15.54 |
| `demo_sil` | 5 | 17.41% | 70.65% | 18.88 |
| `demo_sil_strong` | 5 | 14.91% | 71.64% | 16.49 |
| `demo_varied_long` | 5 | 0.88% | 94.01% | 26.62 |
| `teacher_d_layouts` | 5 | 0.14% | 95.00% | 27.41 |

### Six held-out placements (mean)

| Condition | Rescue | Salvage | Return |
|---|---:|---:|---:|
| `demo_only_long` | 3.24% | 81.34% | 15.75 |
| `demo_varied_long` | 0.15% | 98.91% | 29.04 |
| `teacher_d_layouts` | 0.03% | 98.34% | 29.04 |

`teacher_d_layouts` − `demo_varied_long`: rescue −0.12 [−0.39, +0.03],
salvage −0.58 [−3.96, +2.40], return +0.00 [−1.10, +1.12].

## What it means

1. **Plain PPO erases rescues; the collapse is seed-dependent.** With 1M steps,
   4 of 10 plain-RL seeds fell to 0% nominal rescue and three more to 44–49%;
   only three kept ~70–73%. The mean loss is 35 points (CI excludes zero). Deaths
   drop because the policy evacuates more, so the return does not improve.
2. **The demonstration anchor is the robust recipe (10 seeds).** It keeps every
   seed's rescues (63.9–73.6%), beats plain RL by 35 points, and gives a small
   but significant improvement over the imitation actor it started from:
   +0.37 pp salvage, −0.09 deaths per episode, +1.38 return. This is the
   cleanest RL-improves-on-imitation result we have.
3. **Self-imitation: an early 5-seed gain that did not replicate.** *Correction
   (2026-11-26): with 10 seeds the SIL − anchor return difference is +0.32
   [−0.52, +1.24] and the rescue difference −0.16 [−1.81, +1.81]; see
   [followup.md](followup.md). The original 5-seed text follows.* On top of the
   anchor, SIL raised return by +1.35 (coef 0.1) or +1.03 (coef 1.0) and cut
   deaths, again with CIs excluding zero; rescue gains (+1.2, +2.5 pp) are not
   significant with 5 seeds. `demo_sil` has the best nominal return of any
   condition (35.52 vs 33.34 for the imitation actor). SIL fits the proposal's
   theme: the student learns from its own successful coordinated rescues rather
   than only from the rule.
4. **Transfer is still unsolved, and Teacher D does not change that.** With
   layout randomization, both the uniform sampler and Teacher D converge to
   near-always-evacuate by 1M steps (nominal rescue 6–8%, held-out salvage ~98–99%),
   further than at 500k in Exp 3 (41.5%). Teacher D is indistinguishable from
   uniform sampling on every metric. On new layouts, evacuating (return ~29)
   beats the imitation actors' failed rescue attempts (return ~13–16), so PPO
   learns the safe fallback rather than new rescue skill.

## Reproduce

```
python -m scripts.exp4 prepare --out configs/exp4
python -m mappo.train --config configs/exp4/demo_sil_s200.yaml --run-name exp4_demo_sil_s200 --threads 2
python -m scripts.exp4 score --runs runs --out docs/exp4-overnight --name demo_sil --seed 200
python -m scripts.exp4 report --out docs/exp4-overnight
```

Run from the repository root with `PYTHONHASHSEED=0`. The overnight queue ran
35 runs, 8 in parallel at 2 threads each, on a Windows laptop CPU
(00:12–08:04, 2026-11-25). Checkpoints are in the local `runs/exp4_*`
directories (not committed).
