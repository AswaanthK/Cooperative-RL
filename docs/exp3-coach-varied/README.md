# Exp 3: online coaching and varied kit/patient layouts

**Question.** Exp 2 showed that a decaying demonstration loss keeps the imitation
actor's rescues during PPO fine-tuning, but the actors still transfer poorly when
the kit and patient move (7–13% rescue, ~70% infeasible salvage). Can RL
fine-tuning fix transfer, either by coaching the student on its *own* states
(DAgger-style) or by randomizing the kit/patient placement during training?

**Setup.** Every run starts from the publication study's faster-scout imitation
actors (seeds 200–204) and uses the Exp 2 PPO setup: held-out test starts
excluded, 1/3 infeasible worlds, fixed physical reward, lr 1e-4, 500k rollout
steps. The supervision weight decays 1.0 → 0.1 over 150k steps in every
condition. Training placements are the four `eval.rescue_followup.TRAIN_LAYOUTS`;
every scored placement except `nominal` is held out from training. Scoring uses
the publication study's held-out start suites with action draws 0–2.

| Condition | Supervision | Layouts in RL training |
|---|---|---|
| `demo` | Exp 2 `demo_only_long`, last checkpoint ≤ 500k | nominal only |
| `demo_varied` | offline demonstrations (nominal layout) | 4 training placements |
| `demo_varied_both` | offline demonstrations recorded on the 4 placements | 4 training placements |
| `coach` | faster-scout rule labels the student's own states | nominal only |
| `coach_varied` | same online coach | 4 training placements |

Code: `scripts/exp3.py` (prepare/score/report), `placements` option in
`coop_rescue.sample_training_scenario`, `coach_factory` in `mappo.rollout.collect`,
coach loss in `mappo.train.ppo_update`. Tests: `tests/test_exp3_options.py`.

## Results

Full per-placement table with per-seed values: [summary.md](summary.md). Means
over 5 seeds; "held-out mean" averages the six held-out placements.

| Condition | Nominal rescue | Nominal salvage | Held-out rescue | Held-out salvage | Held-out return |
|---|---:|---:|---:|---:|---:|
| start (imitation actor) | 70.6% | 98.9% | 3.6% | 79.3% | 13.31 |
| `demo` | 68.8% | 98.2% | 2.3% | 81.6% | 14.84 |
| `demo_varied` | 41.5% | 99.9% | 2.5% | 95.4% | 26.96 |
| `demo_varied_both` | 0.9% | 100.0% | 0.0% | 100.0% | 29.54 |
| `coach`, `coach_varied` | collapsed to 0% rescue by ~120k steps (stopped) | | | | |

Paired differences against `demo` (seed-matched, 95% bootstrap CI over seeds):

| Condition | Placement | Δ rescue (pp) | Δ salvage (pp) | Δ return |
|---|---|---:|---:|---:|
| `demo_varied` | nominal | −27.27 [−47.50, −13.75] | +1.64 [+0.80, +2.65] | −2.17 [−3.65, −0.77] |
| `demo_varied` | held-out mean | +0.19 [−1.87, +2.67] | +13.81 [+10.16, +17.68] | +12.12 [+9.47, +14.61] |
| `demo_varied_both` | nominal | −67.82 [−68.80, −66.90] | +1.76 [+0.96, +2.72] | −3.44 [−3.79, −3.15] |
| `demo_varied_both` | held-out mean | −2.33 [−3.56, −1.00] | +18.40 [+14.34, +22.76] | +14.70 [+12.43, +16.97] |

## What it means

1. **Online coaching fails with a stateful rule expert (negative result).** In
   all 10 coach runs, training feasible completion fell from 47–75% (nominal) or
   11–45% (varied) to 0% within ~120k steps, and the sampled actions agreed with
   the coach only ~40% of the time (`coach_agreement` at the end of `coach` seed 200). The faster-scout rule decides from its own
   memory of what it has already done (which gate it scouted, whether it
   committed). Asked to label a state the *student* reached, it answers as if it
   had made the student's earlier choices, so the labels are inconsistent with the
   student's history. DAgger assumes a memoryless (or state-consistent) expert;
   ours is not. The runs were stopped and are not scored.
2. **Layout randomization buys safety, not rescues.** On held-out placements,
   `demo_varied` raised infeasible salvage by ~14 points and team return by ~12,
   with every seed improving, but rescues stayed near zero and nominal rescues
   dropped by ~27 points. Recording the demonstrations on the varied layouts too
   (`demo_varied_both`) pushed the policy all the way to always-evacuate: 100%
   salvage, ~0% rescue everywhere.
3. **Interpretation.** When the layout varies, the critic sees many more
   worlds where a rescue attempt fails, the return of evacuating is reliably
   ~29.7, and PPO converges to the safe fallback. The transfer gap is therefore
   not fixed by more varied RL experience alone; the student needs rescue
   competence on new layouts that it cannot discover by itself in this budget.
   Exp 4 tests the same question at 1M steps and with an adaptive teacher.

## Reproduce

```
python -m scripts.exp3 prepare --out configs/exp3
python -m mappo.train --config configs/exp3/demo_varied_s200.yaml --run-name exp3_demo_varied_s200 --threads 2
python -m scripts.exp3 score --runs runs --out docs/exp3-coach-varied --conditions demo_varied --seeds 200
python -m scripts.exp3 report --out docs/exp3-coach-varied
```

Run from the repository root with `PYTHONHASHSEED=0`. Checkpoints are in the
local `runs/exp3_*` directories (not committed).
