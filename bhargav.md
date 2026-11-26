# Bhargav's status report: verification, Exp 1–4, and the plan to Dec 3

*First written 2026-11-23 and updated 2026-11-26 for the team (Bhargav, Devang, Aswaanth). It covers where the project stands, what was verified, four new experiments, and the plan for the final week. §12 is a handoff for the next coding agent.*

**State of the repo (2026-11-26).** Everything is on `main`, and no PR is open:
- PRs #24–#28: T49/T50, demonstration rescue, the publication study, the grid-size pilot and the first version of this file;
- PR #29: Exp 1–4;
- PR #30: Devang's CURC follow-up, with 10-seed SIL, the multi-layout transfer test and figures 2–4.

**The 2026-11-26 update corrects an earlier claim.** With 10 seeds, self-imitation on its own adds nothing over the demo anchor; the 5-seed gain did not hold. The best recipe is now Devang's multi-layout version (§8b).

---

## 1. TL;DR

1. **Devang's numbers are real.** I reproduced his rule baselines exactly and re-ran two of his checkpoints from scratch with exact matches. His verification script passes, and so do all 241 tests on the merged branch. A few headline numbers need careful wording in the paper (§3).
2. **RL alone never rescues.** Every RL-only method gets 0% rescue: plain MAPPO, Teacher P, every curriculum, and 2M-step runs.
   - **Exp 1 shows why: it is an exploration failure.** Training only on rescuable worlds (proposal condition F) collapses to "everyone runs to shelter" at the same point (8–10k steps) as the 50/50 mix.
   - Random or untrained teams never even *start* treatment in 2,400 episodes.
3. **Imitating the scout rule unlocks rescue** (Devang's work): 70% rescue and 99% salvage on held-out worlds.
4. **RL on top of imitation: our method** (Exp 2 + Exp 4, 10 seeds, 1M steps, held-out nominal suite):
   - **Plain PPO erases rescues** (70.3% to 35.7%; 4 of 10 seeds go to 0%).
   - **PPO plus a decaying demonstration loss ("demo anchor") keeps them in every seed.** It also improves on the imitation actor it started from: salvage +0.37 pp, deaths −0.09 per episode and return +1.38. All three gains are significant.
   - **Self-imitation learning (SIL) on top adds nothing at 10 seeds:** rescue −0.16 pp [−1.81, +1.81], return +0.32 [−0.52, +1.24]. The 5-seed gain (+1.35 return) did not replicate.
5. **Best recipe: imitation on 4 layouts, then the demo anchor + SIL** (Devang, 5 seeds; §8b). Compared with its own imitation start:
   - nominal return +3.94 [+3.42, +4.44] and deaths −0.16, at 100% salvage;
   - on the moved layout, rescue 10.5% → 21.7% (+11.16 [+5.32, +16.99]) and salvage 94.4% → 99.6%;
   - nominal return 36.77, the best of any policy.

   It doesn't separate the anchor from SIL: there is no multi-layout anchor-only control yet.
6. **Negative results (Exp 3 + Exp 4).** All four are worth reporting.
   - Coaching the student online with the scout rule (DAgger-style) collapses to 0% rescue, because the rule's memory doesn't match the student's history.
   - Layout randomization *during RL only* buys safety on new layouts but turns the policy into always-evacuate.
   - **Teacher D is indistinguishable from uniform sampling.**
   - SIL does not improve on the demo anchor (10 seeds).
7. **Transfer is improved but not solved.** On the six never-seen placements, the best recipe rescues 5.5% (+5.35 pp over layout randomization) with 98.7% salvage. Its return there is lower than always-evacuate (24.6 vs 29.0). Devang's grid-size pilot (PR #28) points to demonstration coverage as the missing ingredient.
8. **Plan:** experiment freeze **Sat Nov 28**; the write-up is now the priority. See §11 and §12.

---

## 2. Where the project stands

| Phase | Status |
|---|---|
| Simulator, rule baselines, oracle, pilot gate, hard task | Done (`main`) |
| Phase 1: MAPPO baseline + failure analysis | Done: MAPPO = always-evacuate, failure type (a) 100% |
| Phase 2: decision → feasibility-boundary curriculum (FBC) | Done |
| Phase 3: curricula (FBC variants, Teacher D, Teacher P) | Done. **All 0% tick-zero rescue** |
| Phase 3b: scout imitation (Devang) | Works: 31% (hard suite) to 70% (held-out, faster scout) |
| Phase 4: T49/T50 comparison + held-out publication study + grid-size pilot | Done (`main`, PRs #24–#28) |
| Exp 1–4: why RL fails, and RL that improves on imitation | Done (`main`, PRs #29–#30) |
| Phase 5: write-up | **Not started.** Paper + presentation due Dec 3 |

---

## 3. Verification of Devang's claims and PRs

**What I checked:**
- **Tests and CI:** all tests pass (241 on the merged branch), and CI passed on every merged PR.
- **`scripts.verify_paper_artifacts`:** passes. All 97 checkpoints verify and all 4 result tables regenerate.
- **Independent re-run:** faster-scout imitation s200 scored **94/216 Gate A, 204/216 Gate B, 99.07% salvage**, and uniform s200 scored **0/0, 100%**. Both match his tables exactly.
- **Rule baselines reproduced exactly:** scout 43.33% / 100% on `hard`; faster scout 75% / 100%; shared-post scout 100% (nominal) and 75% (shifted / lower-kit).
- **No privileged information leaks** into the actors. The new rules and wrappers only use public map facts and each agent's own evidence.

**Claims as relayed in chat, and what the repo shows:**

| Claim | Finding |
|---|---|
| "Rescues went from 0/180 to 90/180" | **90/180 appears nowhere in the reports.** The closest numbers are 58/180 and 61/180 (3-seed demo pilot), 94/300 (T49), and 70.3% (publication study). *Devang: which run is 90/180?* |
| "Every run has a 95% success rate" | True for **infeasible salvage** on nominal worlds, not for rescue. It fails on the shifted map (69.2% mean, worst seed 67.4%). |
| "A safety failure policy at 74.54%" | This is the **worst single seed's** salvage on one layout (lower kit, varied/local + guard). The mean there was 90.3%, and the guard made that seed *worse* (79.63 to 74.54). |

**Important framing for the paper:** several high numbers come from **hand-coded rules layered on the network**, not from learning.
- **Crossing guard + cut retreat** and **visible-fire retreat** produce the 99.5–100% salvage figures. These are scripted safety overrides.
- **Planned navigation** (8% to 57% rescue on moved layouts) means the scripted scout drives all movement. The network only chooses when to PICKUP and RESCUE.
- The **shared-post** staging was designed after inspecting held-out replays. Describe it as a follow-up.

**Practical notes:**
- New code uses `hashlib.file_digest`, which needs **Python ≥ 3.11** (the README says 3.12).
- The repo now carries about 120 MB of checkpoints and archives, so cloning is slower.

---

## 4. Proposal vs. reality

The proposal ("Learning to Fail Safely Together") asked whether an adaptive teacher (D) improves safe fallback when rescue becomes impossible, without losing feasible rescues. It assumed agents would *persist* too long and die.

We found the **opposite failure**: RL agents **never attempt the rescue at all**. They learn to fail *too* safely.
- Without imitation, Teacher D has nothing to act on, because there is no persistence to correct.
- On top of imitation, Teacher D over layouts did no better than uniform sampling (Exp 4).
- By the proposal's own pilot gate (feasible-only completion must be 30–80% before the full study), the full D study was never green-lit.

The proposal explicitly supports this kind of outcome. It says "the immediate deliverable is a literature-grounded methodological course paper", and §13 asks us to "separate planned from completed work and report negative or inconclusive outcomes."

**Scope changes to state in the paper:**
- 8×8 map (16×16 only in Devang's imitation pilot);
- no A stratum, S (SPMARL) or H;
- 3–10 seeds instead of 8–20;
- 0.2–2M steps instead of 5M;
- Teacher D tested only over layouts (Exp 4), not in the final comparison.

---

## 5. Exp 1: feasible-only training (proposal condition F)

**Question:** does seeing impossible missions teach MAPPO to give up?

**Setup:** `configs/mappo_8x8_feasible_only.yaml` is the hard config with `p_infeasible: 0.0`.
- Seeds 0–2, scored at about 500k steps, the proposal's pilot budget.
- A matched U (50/50) replication ran to about 25k steps. Its long-run outcome is already covered by T17 (2M) and the publication 2M controls.

| Condition | Rescue (hard suite) | Salvage | Rescues during training | Locked into evacuation at |
|---|---:|---:|---:|---|
| F, feasible only (3 seeds) | 0 / 0 / 0% | 100% | 0 | 8.2k / 9.2k / 9.8k steps |
| U, 50/50 mix (3 seeds) | 0 / 0 / 0% | 100% | 0 | 10.8k / 9.2k / 9.2k steps |

**Exploration baseline:** an untrained MAPPO actor and uniform random actions pick up the kit in 38–40% of 600 feasible episodes, but **start treatment in 0%**.

**Conclusion:** over-abandonment is an **exploration failure**.
- Treatment needs two agents on distinct cells next to the patient, one holding the kit, both choosing RESCUE for 3 consecutive ticks. Undirected exploration never produces that.
- PPO never sees the rescue reward, so evacuation wins.
- This also explains why every curriculum teacher failed: reweighting scenarios can't raise the probability of an outcome the student never reaches.

Details: [docs/exp1-feasible-only/README.md](docs/exp1-feasible-only/README.md).

---

## 6. Exp 2: RL fine-tuning from imitation (5 seeds)

**Start:** the publication study's faster-scout imitation actors (seeds 200–204). They earn *more* than always-evacuate (return 33.3 vs 29.7), so keeping rescues pays off under the fixed reward.

**New opt-in options in `mappo/train.py`, both off by default:**
- `critic_warmup_steps`: critic-only updates first;
- `demonstrations`: a cross-entropy loss to the scout demonstrations the actor was fit on, decaying 1.0 to 0.1 over 150k steps.

**200k-step screen.** Plain RL collapsed one seed to 0% rescue, and every plain-RL seed dipped to 7–43% by about 60k steps. The demonstration loss alone prevented the dip in every seed. Critic warm-up helped only partly.

Details: [docs/exp2-demo-regularized-rl/README.md](docs/exp2-demo-regularized-rl/README.md). Exp 4 repeats the key conditions with 10 seeds and is the version to cite.

---

## 7. Exp 3: online coaching and varied layouts (5 seeds, 500k steps)

**Coach (DAgger-style).** The faster-scout rule labels the student's own states. All 10 runs fell to 0% rescue within about 120k steps, with only ~40% agreement between student and coach.
- The rule is **stateful**: it decides from memory of which gate it scouted and whether it committed.
- On a state the *student* reached, it answers as if it had made the student's earlier choices.
- **Negative result:** DAgger needs a state-consistent expert.

**Layout randomization.** RL trained over 4 kit/patient placements; 6 placements held out.

| Comparison vs `demo` (seed-matched, 95% CI) | Δ rescue (pp) | Δ salvage (pp) | Δ return |
|---|---:|---:|---:|
| `demo_varied`, held-out placements | +0.19 [−1.87, +2.67] | **+13.81 [+10.16, +17.68]** | **+12.12 [+9.47, +14.61]** |
| `demo_varied`, nominal | **−27.27 [−47.50, −13.75]** | +1.64 [+0.80, +2.65] | −2.17 [−3.65, −0.77] |

Recording the demonstrations on the varied layouts too (`demo_varied_both`) produced always-evacuate everywhere.

Details: [docs/exp3-coach-varied/README.md](docs/exp3-coach-varied/README.md).

---

## 8. Exp 4: 1M-step controls, 10 seeds, Teacher D, self-imitation

**Setup:** as Exp 2, 1M rollout steps; scoring on the held-out nominal and shifted suites (216 worlds × 3 action draws).
- **SIL** (Oh et al., 2018) keeps the last 512 episodes. After each PPO update it takes 4 extra steps that imitate the student's *own* actions where the return beat the critic's estimate.
- **Teacher D** samples (placement × seal tick) bins with the proposal's EMA learning-progress priority, probes every 50k steps and uses a 25% cap.

**Held-out nominal suite:**

| Condition | Seeds | Rescue | Salvage | Deaths/ep | Return |
|---|---:|---:|---:|---:|---:|
| Start (imitation) | 10 | 70.30% | 99.07% | 0.19 | 33.34 |
| Plain RL | 10 | 35.72% | 99.77% | 0.04 | 32.89 |
| **Demo anchor** | 10 | 70.30% | 99.44% | 0.10 | 34.72 |
| Demo anchor + SIL (0.1) | 10 | 70.14% | 99.40% | 0.09 | 35.04 |
| Demo anchor + SIL (1.0) | 5 | 72.41% | 99.48% | 0.11 | 35.20 |
| Demo anchor + layout randomization | 5 | 6.02% | 99.91% | 0.00 | 30.10 |
| Demo anchor + Teacher D over layouts | 5 | 8.43% | 99.97% | 0.01 | 30.27 |

Per-seed nominal rescue:
- Plain RL: 43.8 / 73.4 / **0.0** / 72.0 / 70.4 / **0.0** / 48.8 / 48.8 / **0.0** / **0.0**
- Demo anchor: 63.9 / 70.4 / 71.3 / 70.6 / 73.6 / 67.6 / 72.5 / 69.7 / 73.1 / 70.4

**Paired differences** (seed-matched, 95% bootstrap CI):

| Comparison | Seeds | Δ rescue (pp) | Δ salvage (pp) | Δ return | Δ deaths/ep |
|---|---:|---:|---:|---:|---:|
| Plain RL − start | 10 | **−34.58 [−53.03, −16.64]** | +0.69 [+0.37, +1.03] | −0.45 [−2.07, +1.09] | −0.16 [−0.19, −0.11] |
| Demo anchor − plain RL | 10 | **+34.58 [+16.27, +53.56]** | −0.32 [−0.68, +0.06] | +1.83 [+0.19, +3.52] | +0.07 [+0.02, +0.11] |
| Demo anchor − start | 10 | +0.00 [−1.55, +1.32] | **+0.37 [+0.11, +0.62]** | **+1.38 [+0.59, +2.18]** | **−0.09 [−0.14, −0.05]** |
| SIL (0.1) − demo anchor | 10 | −0.16 [−1.81, +1.81] | −0.05 [−0.60, +0.35] | +0.32 [−0.52, +1.24] | — |
| SIL (1.0) − demo anchor | 5 | +2.45 [−0.28, +5.51] | +0.03 [−0.65, +0.56] | **+1.03 [+0.63, +1.42]** | −0.04 [−0.09, −0.01] |
| Teacher D − uniform layouts (held-out placements) | 5 | −0.12 [−0.39, +0.03] | −0.58 [−3.96, +2.40] | +0.00 [−1.10, +1.12] | — |

**Shifted suite (kit and patient moved):**

| Condition | Rescue | Salvage | Return |
|---|---:|---:|---:|
| Start | 8.77% | 69.23% | 12.79 |
| Plain RL | 2.01% | 81.79% | 21.66 |
| Demo anchor | 12.11% | 72.16% | 15.54 |
| Demo anchor + SIL (10 seeds) | 15.32% | 70.73% | 16.97 |
| Layout randomization / Teacher D | 0.88% / 0.14% | 94.01% / 95.00% | 26.62 / 27.41 |

**What it means:**
1. **Plain PPO erases rescues, and the collapse depends on the seed.** Deaths fall because the policy evacuates more, so return does not improve.
2. **The demo anchor is the robust recipe.** It keeps every seed's rescues and is the cleanest result we have of RL improving on imitation.
3. **SIL does not improve on the anchor.** The 5-seed return gain (+1.35 [+0.44, +2.52]) shrank to +0.32 [−0.52, +1.24] at 10 seeds. Report this as a replication failure; it shows why we use 10 seeds. Caveat: seeds 205–209 ran on CURC (Linux) and seeds 200–204 on Windows, with matched seeds and budgets.
4. **Layout randomization during RL alone, and Teacher D, don't fix transfer.** On new layouts, evacuating (return about 29) beats the nominal-only imitation actor's failed rescue attempts (about 13–16), so PPO learns the safe fallback rather than new rescue skill.

Details and per-seed tables: [docs/exp4-overnight/README.md](docs/exp4-overnight/README.md) and [summary.md](docs/exp4-overnight/summary.md).

### 8b. Multi-layout imitation + demo anchor + SIL (Devang's CURC follow-up, 5 seeds)

**Recipe:**
1. Fit fresh imitation actors on faster-scout demonstrations from the 4 training placements.
2. Fine-tune them for 1M steps with the demo anchor (same 4-placement demonstrations) + SIL, sampling the 4 placements uniformly.

| Policy (seeds 200–204) | Nominal rescue | Nominal return | Shifted rescue | Shifted salvage | 6 unseen placements: rescue / salvage / return |
|---|---:|---:|---:|---:|---:|
| Layout randomization during RL | 6.02% | 30.10 | 0.88% | 94.01% | 0.15% / 98.91% / 29.04 |
| Teacher D over layouts | 8.43% | 30.27 | 0.14% | 95.00% | 0.03% / 98.34% / 29.04 |
| Multi-layout imitation (start) | 66.85% | 32.83 | 10.51% | 94.38% | 3.15% / 96.99% / 18.29 |
| **Multi-layout imitation + anchor + SIL** | 68.24% | **36.77** | **21.67%** | **99.60%** | 5.49% / 98.66% / 24.59 |

Paired differences (seed-matched, 95% CI), fine-tuned − its imitation start:

| Suite | Δ rescue (pp) | Δ salvage (pp) | Δ return | Δ deaths/ep |
|---|---:|---:|---:|---:|
| Nominal | +1.39 [−3.33, +5.74] | +0.83 [+0.06, +2.19] | **+3.94 [+3.42, +4.44]** | **−0.16 [−0.18, −0.15]** |
| Shifted | **+11.16 [+5.32, +16.99]** | +5.22 [+0.28, +13.15] | **+9.53 [+7.07, +13.09]** | **−0.21 [−0.32, −0.12]** |
| 6 unseen placements | +2.35 [+0.25, +4.44] | +1.67 [+0.06, +3.29] | **+6.30 [+4.61, +7.87]** | **−0.18 [−0.22, −0.15]** |

Against layout randomization during RL, on the 6 unseen placements: rescue **+5.35 [+3.52, +7.09]**, return −4.45 [−7.00, −2.00]. Against Teacher D: rescue +5.46 [+3.64, +7.06].

**What it means:**
- With demonstration coverage of several layouts, RL fine-tuning helps everywhere: higher return, fewer deaths, and twice the rescue on the moved layout.
- On never-seen placements, rescue stays low (5.5%) and evacuation still earns more.
- Seed 204 fell to 93.98% salvage on the upper-kit layout, the only cell below 95%.
- **The anchor and SIL are confounded here.** Given the 10-seed SIL null, the gain probably comes from the anchor plus multi-layout coverage. Only a multi-layout anchor-only control can confirm it (§12).

Details, figures 2–4 and the CURC archive: [docs/exp4-overnight/followup.md](docs/exp4-overnight/followup.md).

---

## 9. Paper story and figures

**Story:**
1. We built the certified benchmark we proposed.
2. RL agents failed in an unexpected way: they learned to fail *too* safely and never attempted rescue. Exp 1 shows this is an exploration failure, not an effect of impossible missions.
3. Copying an actor-visible rule unlocks rescue (0% to 70%).
4. Plain RL fine-tuning erases that skill in 4 of 10 seeds.
5. **Anchoring PPO to the demonstrations keeps the skill in every seed and makes agents measurably safer.** Self-imitation adds nothing at 10 seeds (an honest replication failure).
6. Under layout shift, learned agents fail unsafely (they see fire and wait). More varied RL experience and Teacher D only teach them to stop trying.
7. Demonstration coverage is the missing ingredient. Imitation on 4 layouts followed by anchored RL doubles moved-layout rescue (10.5% → 21.7%) at 99.6% salvage and gives the best return of any policy. Rescue on never-seen layouts remains the main limitation.

**Figures** (2–4 are done: `docs/exp4-overnight/figures/`):
1. Exp 1 learning curves: F vs U collapse at about 10k steps (`docs/exp1-feasible-only/at-500k/curves.png`).
2. Per-seed rescue: start vs plain RL vs demo anchor vs anchor + SIL (10 seeds).
3. Rescue vs salvage for every method, rules and oracle.
4. Layout transfer: nominal, shifted and unseen placements.
5. To do: the "waits in fire" replay case study (Devang).

---

## 10. Rubric (research paper track, 5 × 20%)

| Criterion | What to do |
|---|---|
| Presentation | Pick the 4–5 figures in §9. |
| Problem & motivation | The proposal covers it well. |
| **Novelty vs. literature** | Pitch: certified feasible/infeasible matched rescue pairs; "RL fails by giving up, not by persisting" plus its exploration explanation; demonstration-anchored PPO that is stable over 10 seeds and, with multi-layout demonstrations, improves transfer; honest negatives (Teacher D = uniform; SIL did not replicate at 10 seeds; DAgger fails with a stateful expert). |
| **Literature + limitations** | Cite learning from demonstrations: DAgger (and why it fails with stateful experts), DQfD/DAPG-style BC + RL, SIL (Oh et al. 2018), Go-Explore and backward curricula. Tie Exp 1 to RLAAR (abstention). Limitations: transfer, scripted safety overrides, 8×8, short budgets. |
| Ethics + AI disclosure | Disclose the AI coding agents (Claude, ChatGPT) used for code, experiments and text, and say that results were independently re-verified. Ethics: a false "infeasible" call abandons a rescuable person; game rewards are not triage values; there is a single patient; the scripted safety overrides are not real-world guarantees. |

---

## 11. Plan to Dec 3

| Day | Work | Who |
|---|---|---|
| Wed Nov 25 | ~~10-seed SIL, figures 2–4, transfer test~~ Done (PR #30) | Devang |
| Thu Nov 26 | Last experiment: the multi-layout anchor-only control (§12 step 1). Paper outline; start sections. | Devang (CURC) / all |
| Fri Nov 27 | Final tables. Case-study figure. Draft sections. | All |
| **Sat Nov 28** | **Experiment freeze.** | |
| Sun Nov 29 – Tue Dec 1 | Paper + slides | All |
| Wed Dec 2 | Final review | All |
| Thu Dec 3 | Submit | |

**Writing split:**
- **Devang:** results for imitation, the publication study and the grid-size pilot.
- **Aswaanth:** simulator, method and baseline sections.
- **Bhargav:** intro, ethics/AI, and Exp 1–4.

**Open items:**
- [ ] **Devang:** where does "0/180 → 90/180" come from?
- [ ] **Team:** confirm the deadline. Dec 3, 2026 is a **Thursday**.
- [ ] **Everyone:** use Python ≥ 3.11.
- [ ] **Team:** draft the AI-use disclosure covering all coding agents used.

---

## 12. Handoff for Devang's coding agent

*Updated 2026-11-26. Paste this section into your agent, or point it here. It is written for an agent picking up the work from `main`. The previous round of tasks (10-seed SIL, figures 2–4, the transfer test) is done; see the [CURC follow-up](docs/exp4-overnight/followup.md).*

**Context.** Read `AGENTS.md` (ground rules) and §5–§8b above. Our method is **demonstration-anchored PPO**:
- start from faster-scout imitation actors, fit on the nominal layout or on 4 layouts (`mappo.demonstration --varied-layouts`);
- PPO with a cross-entropy loss to the same scout demonstrations, decaying 1.0 → 0.1 over 150k steps;
- optionally SIL on the student's own better-than-expected episodes. It added nothing over the anchor at 10 seeds.

All of these are opt-in config keys in `mappo/train.py`, off by default: `demonstrations`, `self_imitation`, `critic_warmup_steps` and `coach`. Two more live outside `mappo/train.py`: `scenarios.placements` for layout randomization, and `sampler: teacher_d_layouts` (`curriculum/layout_teacher.py`) for Teacher D. The tests are in `tests/test_exp2_options.py` and `tests/test_exp3_options.py`.

**Where things are:**
- Experiment drivers: `scripts/exp2.py`, `scripts/exp3.py`, `scripts/exp4.py`. Each has `prepare` (write configs), `score` (evaluate one run on the publication held-out suites) and `report` (tables + paired bootstrap CIs).
- `scripts/exp4_followup.py` runs one CURC seed end to end, with modes `sil` and `transfer`. Figures come from `analysis/exp4_figures.py`, and the batch script is `scripts/curc/exp4_followup.sbatch`.
- Configs: `configs/exp2/`, `configs/exp3/`, `configs/exp4/`.
- Results: `docs/exp{1..4}-*/`. Each has a README, `summary.md` and one JSON per scored run.
- Checkpoints: the Exp 2–4 laptop runs are only on Bhargav's laptop (`runs/exp*_*`), **not in git**. The follow-up checkpoints are in the CURC archive listed in `docs/exp4-overnight/curc-followup-index.json`.
- Reproduce one run: `PYTHONHASHSEED=0 python -m mappo.train --config configs/exp4/demo_sil_s200.yaml --run-name exp4_demo_sil_s200 --threads 2`, then `python -m scripts.exp4 score --runs runs --out docs/exp4-overnight --name demo_sil --seed 200`. A 1M-step run takes about 1–1.5 h at 2 threads on a laptop CPU, and scoring about 1–2 min.

**Next steps, in priority order:**
1. **Last experiment before the Sat Nov 28 freeze: the multi-layout anchor-only control** (`transfer_anchor`, seeds 200–204). The best recipe (§8b) mixes the anchor and SIL, and SIL alone showed no effect at 10 seeds. This control decides whether the paper's method is "multi-layout imitation + anchored PPO" without SIL.
   - In `scripts/exp4_followup.py`, add a mode `transfer_anchor`. It is identical to `transfer`, except:
     - the config comes from `exp4.run_config("demo_only_long", seed)`, so there is no `self_imitation`;
     - the condition name is `transfer_anchor`;
     - it **reuses** the archived `exp4_transfer_bc_s{seed}/checkpoint.pt`, so the start actor matches exactly, and checks its sha256 against the index.
   - Add `transfer_anchor` to the transfer tables in `scripts/exp4.py report`, with paired comparisons `transfer_sil − transfer_anchor` and `transfer_anchor − transfer_bc` (held-out placements and the nominal and shifted suites). Add it to figure 4.
   - Add a small test for the new mode's config: SIL absent, anchor present, placements set.
   - About 20 min per seed on CURC. Report the result whichever way it comes out.
2. **Paper support (no training):**
   - the "waits in fire" case-study figure from the publication-study replays;
   - one combined results table: MAPPO, Teacher P, curricula, nominal imitation, demo anchor, anchor + SIL, multi-layout imitation, multi-layout + anchor (+ SIL), rules, oracle.
3. **Don't spend time on:**
   - the online coach: a known negative, because the stateful expert gives inconsistent labels;
   - more Teacher D variants: identical to uniform on every metric;
   - from-scratch MAPPO or curricula: 0% rescue is settled;
   - more SIL tuning: it showed no effect at 10 seeds;
   - anything new after Sat Nov 28: the write-up has priority.

**Rules and pitfalls:**
- `pytest -q` must pass before any commit (241 tests now). Use `PYTHONHASHSEED=0` for every train and score. Use Python ≥ 3.11.
- Keep the reward fixed, keep evaluator-only fields out of observations, and make new options default off.
- Report every comparison seed-matched with a 95% bootstrap CI over seeds, using the existing `report` code. Don't pool episodes across seeds.
- **Windows:** strip `\r` from any file Python writes for bash to read. A CRLF job list once crashed all 35 runs. Print reports through `sys.stdout.buffer` with UTF-8 (the console is cp1252, and the tables contain Δ and −).
- After a collapse to always-evacuate, episodes are about 5 ticks long and throughput drops roughly 10×. A run that is suddenly slow has usually collapsed.
- Open one PR per change against `main`. Don't leave stacked PRs open; we merged the whole stack on 2026-11-25 and #29–#30 on 2026-11-26.
