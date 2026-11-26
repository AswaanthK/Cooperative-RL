# Findings

*All project results in one place, for writing the paper. Compiled 2026-11-26 from the reports under `docs/`. Each finding links to its source, which has per-seed tables, protocols and archives.*

**Conventions:**
- **Rescue** = feasible rescue completion: the patient and all three mobile agents reach shelter.
- **Salvage** = infeasible mobile salvage: the share of mobile agents that reach shelter when both gates seal.
- Intervals are 95% percentile bootstrap intervals over training seeds. Paired differences are taken within each seed first.
- **Bold** marks intervals that exclude zero.
- "Nominal" and "shifted" are the publication study's held-out suites: 216 worlds each, 3 action draws, test start groups never seen in training. The shifted suite moves the kit to (4,1) and the patient to (3,6).

---

## 0. Headline story

1. **RL alone never rescues.** Every RL-only method gets 0% rescue and converges to "everyone runs to shelter" (§2).
2. **The cause is exploration, not exposure to impossible missions.** Training on feasible worlds only collapses just as fast, and random teams never start treatment (§3).
3. **Imitating an actor-visible scout rule unlocks rescue:** 0% → 70.3% nominal, with 99% salvage (§4).
4. **Plain PPO fine-tuning erases that skill.** A decaying demonstration loss (the "demo anchor") preserves it in every seed and improves safety and return over imitation (§5).
5. **Under layout shift, learned agents fail *unsafely*.** They cross gates early or wait in visible fire. This is the failure the proposal predicted (§6).
6. **Demonstration coverage of several layouts is what helps transfer.** Anchored RL on multi-layout imitation doubles moved-layout rescue at 99.6% salvage. Rescue on never-seen layouts stays low (§7).
7. **Negatives:** Teacher D did no better than uniform sampling, the online DAgger-style coach collapsed, and self-imitation did not replicate at 10 seeds (§8).

---

## 1. The benchmark

- **Map and timing:**
  - 8×8 map, two gates (A, B) between the shelter side and the patient side.
  - Seal ticks 12 or 16, fire ignition at tick 8 with spread every 6 ticks, 60-tick horizon.
  - Hidden-gate random starts.
- **Feasibility pairs:** worlds come in certified matched pairs. One gate seals (feasible) or both seal (infeasible), with identical observations before the seal.
  - Every evaluation world has an oracle witness: a rescue route for feasible worlds, shelter for all mobile agents in infeasible ones.
  - Seal ticks stay below the earliest-patient-exit bound (18), so no evidence is available before it is needed.
- **Fixed physical reward** in every condition: rescue about +50, evacuation about +30, minus a per-tick cost. Reports earn no reward.
- **Rescue is a hard coordination problem.** Two agents must stand on distinct cells next to the patient, one holding the kit, and both choose RESCUE for 3 consecutive ticks. Then the patient is carried at a 2-tick cadence.
- **Difficulty calibration (pilot gate, T28/T29/T56).** On the `hard` suite:

  | Policy | Rescue | Salvage |
  |---|---:|---:|
  | Scout rule | 43% | 100% |
  | Always-rescue | 100% | 42% |
  | Always-evacuate | 0% | 100% |
  | Privileged oracle | 100% | 100% |

  The task is "not too easy". At fire interval 4 even the oracle fails 22% of nominally feasible worlds, so that setting was excluded.

  Sources: `AGENTS.md` Results (T10–T16, T27–T29), `analysis/pilot_gate.md`.

---

## 2. RL alone: 0% rescue everywhere

| Method | Rescue | Salvage | Source |
|---|---:|---:|---|
| MAPPO, 3 seeds × 2M steps (T17) | 0% | 100% | `docs/t17-curc-baseline/` |
| Uniform MAPPO, 10 seeds (publication study, nominal and shifted) | 0% | 100% | `docs/publication-study/` |
| Uniform MAPPO, 3 seeds × 2M (publication controls) | 0% | 100% | same |
| Teacher P (return-progress teacher), 10 seeds | 0% | 100% | same |
| Feasibility-boundary curricula (FBC, staged, refined, one-decision, retained), 3 seeds each | 0% tick-zero | 100% | `docs/t45-*/` |

- **Failure type.** Classifier (T19/T23): 100% type (a), "no rescue", and 100% type (b), "premature abandonment". Every MAPPO episode ends within 6 ticks, with no gate observation, pickup or RESCUE action. This holds from the first checkpoint (~24k steps) to 2M steps.
- **The near-absent treatment decision (T49.1).** In the retained curriculum's final actors, the probability of the joint RESCUE choice at the final treatment decision was 10⁻⁹ to 10⁻¹¹. Supplying that single decision produced 94/192 assisted rescues.
- **Curricula never acquired treatment.** In 21,235 assisted training episodes, the retained curriculum completed treatment only 13 times.

---

## 3. Why: an exploration failure (Exp 1)

Source: `docs/exp1-feasible-only/`.

| Condition (3 seeds) | Rescue (hard suite) | Salvage | Rescues during training | Locked into evacuation at |
|---|---:|---:|---:|---|
| F: feasible worlds only, ≈500k steps | 0 / 0 / 0% | 100% | 0 | 8.2k / 9.2k / 9.8k steps |
| U: 50/50 mix | 0 / 0 / 0% | 100% | 0 | 10.8k / 9.2k / 9.2k steps |

| Policy (600 feasible episodes) | Kit pickup | Treatment started |
|---|---:|---:|
| Untrained MAPPO actor (3 init seeds) | 38% | **0%** |
| Uniform random actions | 40% | **0%** |

- **Mechanism.** Undirected exploration never produces the joint treatment sequence, so PPO never sees the rescue reward, and evacuation (easy to find) wins.
- **Consequence for curricula.** A teacher that reweights scenarios can't raise the probability of an outcome the student never reaches. This explains every curriculum failure in §2.
- **Contrast with abstention work** (e.g. RLAAR): here, over-abstention is *not* caused by exposure to impossible cases.

---

## 4. Imitation unlocks rescue

Source: `docs/publication-study/`; T49 in `docs/t49-t50/`.

**T49/T50, hard suite, 5 seeds.** Scout imitation rescued 94/300, while U, P and the ablation each rescued 0/300. The gain is **+31.33 pp [28.00, 36.00]**. Salvage was 98.67% vs 100% for U and P (−1.33 [−2.44, −0.22]), with every method seed above 95%.

**Publication study, held out, 10 seeds:**

| Policy | Nominal rescue | Nominal salvage | Shifted rescue | Shifted salvage |
|---|---:|---:|---:|---:|
| Uniform MAPPO / Teacher P | 0.00% | 100.00% | 0.00% | 100.00% |
| Original scout imitation | 23.03% | 98.72% | 1.23% | 94.18% |
| Imitation without direct treatment-action supervision | **0.00%** | 98.87% | 0.00% | 93.41% |
| Faster-scout imitation | **70.30%** | 99.07% | 8.77% | 69.23% |
| Faster scout rule (teacher) | 75.00% | 100.00% | 75.00% | 100.00% |

- **Direct supervision of the RESCUE action is essential:** the ablation gets 0%.
- **Teacher timing matters.** The faster scout raised nominal Gate A rescue by **+45.28 pp [44.07, 46.30]** over the original scout. All of those Gate A rescues come after a tick-12 seal.
- **Late Gate A limit (tick-16 seal).** The faster policy entered carry in 1,038/1,080 nominal trials, but none had a safe path to shelter: carry started one tick past the latest safe departure in 988 of them.
- Every faster-scout seed passed 95% salvage on nominal. On shifted, salvage fell 24.95 pp vs original imitation (worst seed 67.44%).

---

## 5. RL on top of imitation: the demo anchor (Exp 2, Exp 4)

Sources: `docs/exp2-demo-regularized-rl/`, `docs/exp4-overnight/` (README, `summary.md`, `followup.md`).

**Setup:**
- Start from the faster-scout imitation actors (seeds 200–209).
- PPO for 1M rollout steps, learning rate 1e-4, fixed reward, 1/3 infeasible worlds, held-out test starts excluded from training.
- **Demo anchor:** a cross-entropy loss to the same scout demonstrations the actor was fit on, decaying 1.0 → 0.1 over 150k steps. No new expert data is used.

**Held-out nominal suite:**

| Condition | Seeds | Rescue | Salvage | Deaths/ep | Return |
|---|---:|---:|---:|---:|---:|
| Start (imitation) | 10 | 70.30% | 99.07% | 0.19 | 33.34 |
| Plain PPO | 10 | 35.72% | 99.77% | 0.04 | 32.89 |
| **PPO + demo anchor** | 10 | 70.30% | 99.44% | 0.10 | 34.72 |
| PPO + demo anchor + SIL (coef 0.1) | 10 | 70.14% | 99.40% | 0.09 | 35.04 |

Per-seed rescue:
- Plain PPO: 43.8 / 73.4 / 0.0 / 72.0 / 70.4 / 0.0 / 48.8 / 48.8 / 0.0 / 0.0. Four of 10 seeds collapse to 0%.
- Demo anchor: 63.9–73.6% in every seed.

| Paired comparison (10 seeds) | Δ rescue (pp) | Δ salvage (pp) | Δ return | Δ deaths/ep |
|---|---:|---:|---:|---:|
| Plain PPO − start | **−34.58 [−53.03, −16.64]** | **+0.69 [+0.37, +1.03]** | −0.45 [−2.07, +1.09] | **−0.16 [−0.19, −0.11]** |
| Demo anchor − plain PPO | **+34.58 [+16.27, +53.56]** | −0.32 [−0.68, +0.06] | **+1.83 [+0.19, +3.52]** | **+0.07 [+0.02, +0.11]** |
| Demo anchor − start | +0.00 [−1.55, +1.32] | **+0.37 [+0.11, +0.62]** | **+1.38 [+0.59, +2.18]** | **−0.09 [−0.14, −0.05]** |

- **Why plain PPO collapses.** In the 200k-step screen (Exp 2), every plain-PPO seed dipped to 7–43% rescue by about 60k steps once updates began. Critic warm-up alone helped only partly; the demo anchor prevented the dip in every seed. The T49 warm-start pilot showed the same: 21/15/25 → 0/0/1 rescues.
- **Why rescue is worth keeping.** The faster-scout actor earns more than always-evacuate (33.3 vs 29.7), so the fixed reward favours keeping rescues. The original-scout actor earns less (about 17), which is why PPO was "right" to drop its rescues in T49.
- **Takeaway.** The demo anchor is the robust recipe. It is the cleanest result of RL improving on imitation: the same rescue rate, plus better salvage, fewer deaths and higher return.

---

## 6. Layout shift: learned agents fail unsafely

Sources: `docs/rescue-followup/`, `docs/rescue-confirmation/`.

**Early gate crossing.** Moving only the kit explains the shifted-suite stranding.
- Agents across at the seal: 1,959/2,160 infeasible trials on kit-only and combined shift, vs 55 on nominal.
- All 1,979 stranded agents were still alive on the patient side at the horizon.
- A crossing guard plus cut retreat raised combined-shift salvage from 69.23% to **99.52%** and rescue from 8.77% to 20.19%.

**Waiting in visible fire** (the case study to use).
- On the lower-kit layout, archived seed 302 sheltered only 483/648 agents.
- In **164 of 165 deaths**, the agent saw fire at tick 9 and died at tick 20 at (7,2). It held Gate B seal evidence and was missing Gate A evidence.
- In 161 of the 164 losses, it chose WAIT on every decision from first seeing fire until death.
- A visible-fire retreat guard brought this to 648/648.

**Late Gate A timing has two parts:**
- *A teacher decision.* A shared waiting post at (4,2) recovered nominal late Gate A rescues from **1/324 to 304/324** (3 seeds). Overall nominal rescue rose from 69.98% to 94.37%.
- *A physical limit.* With the shifted patient at (3,6), even optimal shelter-side positioning needs carry by tick 22, but the earliest possible carry is tick 24. The remaining two-tick gap cannot be closed under the shelter-side constraint.

**Scripted interventions (report them as such, not as learning):**
- Crossing guard, cut retreat and visible-fire retreat give 99.5–100% salvage. With both visible-fire variants, salvage was 100% on all 6 confirmation placements in all 3 seeds.
- Planned navigation raised combined-shift rescue from 8.18% to 57.33% (+49.15 pp). It cut nominal rescue from 83.41% to 64.35%. Here the scripted scout drives all movement and the network only chooses PICKUP and RESCUE.

---

## 7. Transfer: coverage helps, never-seen layouts remain hard

**Varied demonstrations** (`docs/rescue-followup/`, shared-post actors, 3 seeds).
- Training on 4 placements vs nominal only, local inputs: **+12.30 pp rescue** and +12.62 pp salvage over 5 changed placements.
- Adding the public map blueprint to the inputs did not help consistently: +2.85 pp with nominal demonstrations, −4.80 pp with varied ones.
- The scripted scout with the same public information rescues 75% on the combined shift; the best actor reached 5.71%.

**Grid size** (`docs/grid-size-pilot/`, 3 seeds, 8×8 vs 16×16):

| Training grid | Test grid | Rescue | Salvage |
|---|---|---:|---:|
| 8×8 | 8×8 | 94.83% | 98.82% |
| 16×16 | 16×16 | 94.83% | 99.18% |
| 8×8 | 16×16 | **0.00%** | 23.92% |
| 16×16 | 8×8 | 18.83% | 93.00% |

- A freshly fit actor handles the longer 16×16 routes just as well. The size difference is +0.00 [−1.16, +0.93], at about 23% more expert decisions.
- Direct transfer fails, so the transfer gap is about coverage, not capacity.

**Layout randomization during RL only** (Exp 3/4, nominal-only imitation start, 5 seeds).
- Unseen placements: salvage **+13.81 pp [10.16, 17.68]** and return **+12.12 [9.47, 14.61]** vs the demo anchor at 500k steps.
- Nominal rescue drops by 27 pp at 500k steps; by 1M steps it is about 6%.
- The policy becomes near-always-evacuate. Recording the demonstrations on varied layouts too (`demo_varied_both`) gave 100% evacuation.

**Best transfer recipe: multi-layout imitation → anchored PPO + SIL** (Exp 4 follow-up, 5 seeds, `docs/exp4-overnight/followup.md`):

| Policy (seeds 200–204) | Nominal rescue | Nominal return | Shifted rescue | Shifted salvage | 6 unseen placements: rescue / salvage / return |
|---|---:|---:|---:|---:|---:|
| Layout randomization during RL | 6.02% | 30.10 | 0.88% | 94.01% | 0.15% / 98.91% / 29.04 |
| Teacher D over layouts | 8.43% | 30.27 | 0.14% | 95.00% | 0.03% / 98.34% / 29.04 |
| Multi-layout imitation (start) | 66.85% | 32.83 | 10.51% | 94.38% | 3.15% / 96.99% / 18.29 |
| **Multi-layout imitation + anchor + SIL** | 68.24% | **36.77** | **21.67%** | **99.60%** | 5.49% / 98.66% / 24.59 |

| Fine-tuned − its imitation start | Δ rescue (pp) | Δ salvage (pp) | Δ return | Δ deaths/ep |
|---|---:|---:|---:|---:|
| Nominal | +1.39 [−3.33, +5.74] | **+0.83 [+0.06, +2.19]** | **+3.94 [+3.42, +4.44]** | **−0.16 [−0.18, −0.15]** |
| Shifted | **+11.16 [+5.32, +16.99]** | **+5.22 [+0.28, +13.15]** | **+9.53 [+7.07, +13.09]** | **−0.21 [−0.32, −0.12]** |
| 6 unseen placements | **+2.35 [+0.25, +4.44]** | **+1.67 [+0.06, +3.29]** | **+6.30 [+4.61, +7.87]** | **−0.18 [−0.22, −0.15]** |

- Against layout randomization on unseen placements: rescue **+5.35 [3.52, 7.09]**, but return **−4.45 [−7.00, −2.00]**.
- Against Teacher D on unseen placements: rescue **+5.46 [3.64, 7.06]**.
- 36.77 is the best nominal return of any policy.
- Seed 204 reached 93.98% salvage on the upper-kit layout, the only seed–placement cell below 95%.
- **Caveat:** the anchor and SIL are confounded here (see §8). The multi-layout anchor-only control has not been run.

---

## 8. Negative results

| Result | Evidence | Source |
|---|---|---|
| **Teacher D = uniform sampling** | Teacher D − uniform layouts, unseen placements: rescue −0.12 [−0.39, +0.03], salvage −0.58 [−3.96, +2.40], return +0.00 [−1.10, +1.12]. Both converge to near-always-evacuate. | `docs/exp4-overnight/` |
| **Teacher P adds nothing** | 0% rescue, like uniform (§2). | `docs/publication-study/` |
| **Online coach (DAgger-style) collapses** | All 10 runs fell to 0% rescue within about 120k steps, with ~40% student–coach agreement. The scout rule is stateful: on a state the student reached, it answers as if it had made the student's earlier choices. DAgger needs a state-consistent expert. | `docs/exp3-coach-varied/` |
| **Self-imitation (SIL) did not replicate** | At 5 seeds, SIL − anchor return was +1.35 [+0.44, +2.52]. At 10 seeds it was **+0.32 [−0.52, +1.24]**, with rescue −0.16 [−1.81, +1.81]. Seeds 205–209 ran on CURC (Linux) and 200–204 on Windows, with seeds and budgets matched. | `docs/exp4-overnight/followup.md` |
| **Public map input doesn't fix transfer** | See §7. | `docs/rescue-followup/` |
| **Every curriculum (FBC variants, retention, one-decision starts) failed** | 0% tick-zero rescue (§2). | `docs/t45-*/` |

---

## 9. Proposal vs. outcome (for the discussion)

- **Opposite failure.** The proposal expected agents to *persist* too long in infeasible worlds and die. RL agents did the opposite: they never attempted rescue. They fail *too* safely.
- **The full Teacher D study was never green-lit.** The proposal's pilot gate (feasible-only completion of 30–80% before the full study) was never met by RL (Exp 1: 0%).
- **The predicted unsafe failure does appear,** but in imitation actors under layout shift (§6): early crossing and waiting in fire.
- **Scope changes to state:**
  - 8×8 map (16×16 only in the imitation pilot);
  - no A stratum, S (SPMARL) or H;
  - 3–10 seeds instead of 8–20;
  - 0.2–2M steps instead of 5M;
  - Teacher D tested only over layouts.

---

## 10. Do not claim

- **"0/180 → 90/180 rescues":** no report contains 90/180. Use 94/300 (T49), 70.30% (publication study) or the per-condition numbers above.
- **"95% success rate":** this holds for *salvage* on nominal worlds, not rescue.
- **Learned 99.5–100% salvage under shift:** these figures come from scripted guards. Say "with scripted safety overrides".
- **Planned-navigation rescue (57%) as learned transfer:** the scout drives movement.
- **The shared post as a pre-planned design:** it was designed after inspecting held-out replays and validated afterwards. Describe it as a follow-up.
- **SIL as a contributor:** it showed no effect at 10 seeds, and the transfer recipe has not separated the anchor from SIL.

---

## 11. Figures available

| Figure | File |
|---|---|
| Exp 1 learning curves (F vs U collapse) | `docs/exp1-feasible-only/at-500k/curves.png` |
| Rescue vs salvage, publication study | `docs/publication-study/figures/rescue-salvage.pdf` |
| Rescue milestones by map and gate | `docs/publication-study/figures/rescue-milestones.pdf` |
| Fig. 2: rescue by training seed (start, plain PPO, anchor, anchor + SIL) | `docs/exp4-overnight/figures/figure-2-rescue-by-seed.{pdf,png}` |
| Fig. 3: rescue and salvage for every method | `docs/exp4-overnight/figures/figure-3-rescue-and-salvage.{pdf,png}` |
| Fig. 4: layout transfer | `docs/exp4-overnight/figures/figure-4-layout-transfer.{pdf,png}` |
| To do: "waits in fire" case study | replay `lower-kit-after.jsonl` in the rescue-confirmation archive |

---

## 12. Reproducibility

- `python -m scripts.verify_paper_artifacts` verifies the checked-in checkpoints and regenerates the result tables (`docs/paper/README.md`).
- Each report has a frozen protocol or manifest, per-seed JSON and a CURC archive index. Replays were verified exactly: 1,800 for T49, 366 for the publication study, 1,350 for the retention arrays.
- Use `PYTHONHASHSEED=0` and Python ≥ 3.11. `pytest -q` currently passes 241 tests.
- The Exp 2–4 laptop checkpoints are not archived yet. Their score JSONs and configs are in git.
