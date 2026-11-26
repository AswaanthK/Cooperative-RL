# Bhargav's status report: verification, Exp 1–4, and the plan to Dec 3

*First written 2026-11-23 and updated 2026-11-25 for the team (Bhargav, Devang, Aswaanth). It covers where the project stands, what was verified, four new experiments, and the plan for the final week. §12 is a handoff for Devang's coding agent.*

**State of the repo (2026-11-25).** PRs #24–#28 are merged into `main`: T49/T50, demonstration rescue, the publication study, the grid-size pilot and the first version of this file. Exp 1–4 arrive in the PR that adds this update (branch `bhargav-rl-experiments`). After that PR merges, everything is on `main` and no other PR is open.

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
   - **Adding self-imitation learning (SIL)** gives a further significant gain: return +1.35, deaths −0.05. Best nominal return of any condition: 35.52, vs 33.34 for imitation.
5. **Negative results (Exp 3 + Exp 4).** All three are worth reporting.
   - Coaching the student online with the scout rule (DAgger-style) collapses to 0% rescue, because the rule's memory doesn't match the student's history.
   - Layout randomization buys safety on new layouts but turns the policy into always-evacuate.
   - **Teacher D is indistinguishable from uniform sampling.**
6. **Still unsolved: rescue on moved layouts** (about 12–17% shifted rescue, ~0–3% on held-out placements). Devang's grid-size pilot (PR #28) points to coverage, not capacity: a freshly fit actor rescues 95% on either map size, but direct transfer gets 0%.
7. **Plan:** experiment freeze **Sat Nov 28**; write in parallel now. Concrete next steps are in §11 and §12.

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
| Exp 1–4: why RL fails, and RL that improves on imitation | Done (this PR) |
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
| **Demo anchor + SIL (0.1)** | 5 | 71.16% | 99.60% | 0.10 | **35.52** |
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
| SIL (0.1) − demo anchor | 5 | +1.20 [−1.30, +4.26] | +0.15 [+0.00, +0.34] | **+1.35 [+0.44, +2.52]** | **−0.05 [−0.10, −0.02]** |
| SIL (1.0) − demo anchor | 5 | +2.45 [−0.28, +5.51] | +0.03 [−0.65, +0.56] | **+1.03 [+0.63, +1.42]** | −0.04 [−0.09, −0.01] |
| Teacher D − uniform layouts (held-out placements) | 5 | −0.12 [−0.39, +0.03] | −0.58 [−3.96, +2.40] | +0.00 [−1.10, +1.12] | — |

**Shifted suite (kit and patient moved):**

| Condition | Rescue | Salvage | Return |
|---|---:|---:|---:|
| Start | 8.77% | 69.23% | 12.79 |
| Plain RL | 2.01% | 81.79% | 21.66 |
| Demo anchor | 12.11% | 72.16% | 15.54 |
| Demo anchor + SIL | 17.41% | 70.65% | 18.88 |
| Layout randomization / Teacher D | 0.88% / 0.14% | 94.01% / 95.00% | 26.62 / 27.41 |

**What it means:**
1. **Plain PPO erases rescues, and the collapse depends on the seed.** Deaths fall because the policy evacuates more, so return does not improve.
2. **The demo anchor is the robust recipe.** It keeps every seed's rescues and is the cleanest result we have of RL improving on imitation.
3. **SIL adds a further small, significant gain.** The student learns from its own successful coordinated rescues, not only from the rule. Its rescue gains are not significant with 5 seeds.
4. **Transfer is unsolved, and Teacher D doesn't change that.** On new layouts, evacuating (return about 29) beats the imitation actor's failed rescue attempts (about 13–16), so PPO learns the safe fallback rather than new rescue skill.

Details and per-seed tables: [docs/exp4-overnight/README.md](docs/exp4-overnight/README.md) and [summary.md](docs/exp4-overnight/summary.md).

---

## 9. Paper story and figures

**Story:**
1. We built the certified benchmark we proposed.
2. RL agents failed in an unexpected way: they learned to fail *too* safely and never attempted rescue. Exp 1 shows this is an exploration failure, not an effect of impossible missions.
3. Copying an actor-visible rule unlocks rescue (0% to 70%).
4. Plain RL fine-tuning erases that skill in 4 of 10 seeds.
5. **Anchoring PPO to the demonstrations keeps the skill in every seed and makes agents measurably safer. Self-imitation on the student's own successes adds a further gain.**
6. Under layout shift, learned agents fail unsafely (they see fire and wait). More varied RL experience and Teacher D only teach them to stop trying.
7. Devang's grid-size pilot suggests the missing ingredient is demonstration coverage of the new layout.

**Figures:**
1. Exp 1 learning curves: F vs U collapse at about 10k steps (exists: `docs/exp1-feasible-only/at-500k/curves.png`).
2. **Per-seed rescue: start vs plain RL vs demo anchor vs anchor + SIL** (10 seeds; the main result).
3. Rescue vs salvage scatter for every method: MAPPO, Teacher P, curricula, imitation variants, Exp 4 conditions, rules, oracle.
4. Nominal vs shifted vs held-out placements for anchor, SIL, layout randomization and Teacher D (the transfer trade-off).
5. The "waits in fire" replay case study (Devang).

---

## 10. Rubric (research paper track, 5 × 20%)

| Criterion | What to do |
|---|---|
| Presentation | Pick the 4–5 figures in §9. |
| Problem & motivation | The proposal covers it well. |
| **Novelty vs. literature** | Pitch: certified feasible/infeasible matched rescue pairs; "RL fails by giving up, not by persisting" plus its exploration explanation; a demonstration-anchored PPO + SIL recipe that is stable over 10 seeds; Teacher D = uniform as an honest negative. |
| **Literature + limitations** | Cite learning from demonstrations: DAgger (and why it fails with stateful experts), DQfD/DAPG-style BC + RL, SIL (Oh et al. 2018), Go-Explore and backward curricula. Tie Exp 1 to RLAAR (abstention). Limitations: transfer, scripted safety overrides, 8×8, short budgets. |
| Ethics + AI disclosure | Disclose the AI coding agents (Claude, ChatGPT) used for code, experiments and text, and say that results were independently re-verified. Ethics: a false "infeasible" call abandons a rescuable person; game rewards are not triage values; there is a single patient; the scripted safety overrides are not real-world guarantees. |

---

## 11. Plan to Dec 3

| Day | Work | Who |
|---|---|---|
| Wed Nov 25 | Merge this PR. Start figures 2–4 from the existing JSON. Queue the SIL seeds 205–209 (§12 step 1). | Bhargav / Devang |
| Thu Nov 26 | Optional: transfer run (§12 step 3). Writing. | Devang (CURC) |
| Fri Nov 27 | Final tables with 10-seed SIL. Writing. | All |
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

The three coding tasks below are complete. The [CURC follow-up](docs/exp4-overnight/followup.md) records the ten-seed analysis, figures 2–4, and the transfer pilot.

*Paste this section into your agent, or point it here. It is written for an agent picking up the RL work from `main` once this PR is merged.*

**Context.** Read `AGENTS.md` (ground rules) and §5–§8 above. Our method is **demonstration-anchored PPO with optional self-imitation**:
- start from the faster-scout imitation actors;
- PPO with a cross-entropy loss to the scout demonstrations, decaying 1.0 → 0.1 over 150k steps;
- optionally SIL on the student's own better-than-expected episodes.

All of these are opt-in config keys in `mappo/train.py`, off by default: `demonstrations`, `self_imitation`, `critic_warmup_steps` and `coach`. Two more live outside `mappo/train.py`: `scenarios.placements` for layout randomization, and `sampler: teacher_d_layouts` (`curriculum/layout_teacher.py`) for Teacher D. The tests are in `tests/test_exp2_options.py` and `tests/test_exp3_options.py`.

**Where things are:**
- Experiment drivers: `scripts/exp2.py`, `scripts/exp3.py`, `scripts/exp4.py`. Each has `prepare` (write configs), `score` (evaluate one run on the publication held-out suites) and `report` (tables + paired bootstrap CIs).
- Configs: `configs/exp2/`, `configs/exp3/`, `configs/exp4/`.
- Results: `docs/exp{1..4}-*/`. Each has a README, `summary.md` and one JSON per scored run.
- Checkpoints: only on Bhargav's laptop (`runs/exp4_*`), **not in git**. Retrain from the configs or ask Bhargav to archive them.
- Reproduce one run: `PYTHONHASHSEED=0 python -m mappo.train --config configs/exp4/demo_sil_s200.yaml --run-name exp4_demo_sil_s200 --threads 2`, then `python -m scripts.exp4 score --runs runs --out docs/exp4-overnight --name demo_sil --seed 200`. A 1M-step run takes about 1–1.5 h at 2 threads on a laptop CPU, and scoring about 1–2 min.

**Next steps, in priority order:**
1. **Bring `demo_sil` to 10 seeds.** In `scripts/exp4.py`, change `"demo_sil"` in `RUNS` from `FIRST5` to all ten seeds (200–209). Run `python -m scripts.exp4 prepare --out configs/exp4`. Train and score seeds 205–209, then re-run `report`.
   - Make the `demo_sil − demo_only_long` comparisons in `report` use 10 seeds.
   - This is the main paper result. Its rescue gain (+1.2 pp) is not yet significant.
   - Keep `demo_sil_strong` at 5 seeds.
2. **Make the figures in §9** (2–4) from the JSON files in `docs/exp4-overnight/` and `docs/exp3-coach-varied/`. No new training is needed.
3. **Optional transfer test (only if time allows before Sat Nov 28).** Your grid-size pilot showed that fitting on the target layout gives 95% rescue. Test whether coverage is the fix:
   - start from actors **imitation-fit on all 4 training placements**;
   - run the demo anchor + SIL with the anchor's demonstrations recorded on those same placements;
   - score on the 6 held-out placements, using `scripts/exp3.py score` as the template.

   Compare against `demo_varied_long` and `teacher_d_layouts`. If held-out rescue stays near 0%, report transfer as a limitation and stop.
4. **Don't spend time on:**
   - the online coach: a known negative, because the stateful expert gives inconsistent labels;
   - more Teacher D variants: identical to uniform on every metric;
   - from-scratch MAPPO or curricula: 0% rescue is settled.

**Rules and pitfalls:**
- `pytest -q` must pass before any commit (241 tests now). Use `PYTHONHASHSEED=0` for every train and score. Use Python ≥ 3.11.
- Keep the reward fixed, keep evaluator-only fields out of observations, and make new options default off.
- Report every comparison seed-matched with a 95% bootstrap CI over seeds, using the existing `report` code. Don't pool episodes across seeds.
- **Windows:** strip `\r` from any file Python writes for bash to read. A CRLF job list once crashed all 35 runs. Print reports through `sys.stdout.buffer` with UTF-8 (the console is cp1252, and the tables contain Δ and −).
- After a collapse to always-evacuate, episodes are about 5 ticks long and throughput drops roughly 10×. A run that is suddenly slow has usually collapsed.
- Open one PR per change against `main`. Don't leave stacked PRs open; we merged the whole stack on 2026-11-25.
