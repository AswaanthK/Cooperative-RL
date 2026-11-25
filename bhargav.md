# Bhargav's status report: verification, new experiments, and the plan to Dec 2

*Written 2026-11-23 for the team (Bhargav, Devang, Aswaanth). It covers where the project stands, what was verified, two new experiments, and the plan for the final nine days.*

All experiment code, configs, results and write-ups are on the branch **[`bhargav-rl-experiments`](https://github.com/AswaanthK/Cooperative-RL/tree/bhargav-rl-experiments)**. It is built on top of PR #26 (`rescue-timing-transfer`), so it includes PRs #24–#26. It has **not** been merged into `main`. This file is the only change pushed to `main`.

---

## 1. TL;DR

1. **Devang's numbers are real.** I reproduced his rule baselines exactly and re-ran two of his checkpoints from scratch with exact matches. His verification script passes, and so do all 227 tests. Several of the headline numbers need careful wording in the paper, though (§3).
2. **Every RL-only method gets 0% rescue,** including plain MAPPO, Teacher P, all curricula, and 2M steps. **Exp 1 shows why:** it is an *exploration* failure. Training on rescuable worlds only (proposal condition F) collapses to "everyone runs to shelter" at the same point (8–10k steps) as the normal mix. Random or untrained teams never even *start* treatment in 2,400 episodes.
3. **Imitation of the scout rule unlocks rescue** (Devang): about 70% rescue and 99% salvage on held-out worlds.
4. **Exp 2: plain RL on top of imitation is unstable.** It collapsed to always-evacuate in 1 of 5 seeds. **Adding a demonstration ("keep copying") loss prevents the collapse in every seed**, and after 1M steps RL makes the agents **slightly safer** without losing rescues: salvage +0.56 points (95% CI +0.28 to +0.83), deaths per episode 0.20 to 0.15, return 33.3 to 34.2.
5. **Big remaining gaps:** transfer to moved kit/patient layouts (7–13% rescue, about 70% salvage) and the late Gate A timing limit (about 46%).
6. **Next 9 days:** try four RL improvements aimed at those gaps (§9), freeze experiments on **Sat Nov 28**, and write in parallel starting this week.

---

## 2. Where the project stands

| Phase | Status |
|---|---|
| Simulator, rule baselines, oracle, pilot gate, hard task | Done (on `main`) |
| Phase 1: MAPPO baseline + failure analysis | Done: MAPPO = always-evacuate, failure type (a) 100% |
| Phase 2: decision → feasibility-boundary curriculum (FBC) | Done |
| Phase 3: curricula (FBC variants, Teacher D, Teacher P) | Implemented. **All 0% tick-zero rescue** |
| Phase 3b: scout imitation (Devang) | Works: 31% (hard suite) to 70% (held-out, faster scout) |
| Phase 4: T49/T50 comparison + held-out publication study | Done in PRs #24–#26 (**not merged yet**) |
| Exp 1 + Exp 2 (this report) | Done on `bhargav-rl-experiments` |
| Phase 5: write-up | **Not started.** Paper + presentation due Dec 3 (see §10) |

Open PRs, all from Devang, are stacked: **#25 → #24 → #26**. Merging #26 merges all three. Review them in that order.

---

## 3. Verification of Devang's claims and PRs

**What I checked:**
- **Tests and CI:** all 227 tests pass, and CI passes on all three PRs.
- **`scripts.verify_paper_artifacts`:** passes. All 97 checkpoints verify and all 4 result tables regenerate.
- **Independent re-run:** faster-scout imitation s200 scored **94/216 Gate A, 204/216 Gate B, 99.07% salvage**, and uniform s200 scored **0/0, 100%**. Both match his tables exactly.
- **Rule baselines reproduced exactly:** scout 43.33% / 100% on `hard`; faster scout 75% / 100%; shared-post scout 100% (nominal) and 75% (shifted / lower-kit).
- **No privileged information leaks** into the actors. The new rules and wrappers only use public map facts and each agent's own evidence.

**Claims as relayed in chat, and what the repo shows:**

| Claim | Finding |
|---|---|
| "Rescues went from 0/180 to 90/180" | **90/180 appears nowhere in the reports.** The closest numbers are 58/180 and 61/180 (3-seed demo pilot, PR #25), 94/300 (T49, PR #24), and 70.3% (publication study). *Devang: which run is 90/180?* |
| "Every run has a 95% success rate" | True for **infeasible salvage** (agents escaping when rescue is impossible) on nominal worlds, not for rescue. It fails on the shifted map (69.2% mean, worst seed 67.4%). |
| "A safety failure policy at 74.54%" | This is the **worst single seed's** salvage on one layout (lower kit, varied/local + guard). The mean there was 90.3%, and the guard made that seed *worse* (79.63 to 74.54). |
| "Sufficient to write a paper" | Yes, with honest framing (§8). |

**Important framing for the paper:** several high numbers come from **hand-coded rules layered on the network**, not from learning:
- **Crossing guard + cut retreat** and **visible-fire retreat** produce the 99.5–100% salvage figures. These are scripted safety overrides.
- **Planned navigation** (8% to 57% rescue on moved layouts) means *the scripted scout drives all movement*, and the network only chooses PICKUP/RESCUE timing. It still scores below the rule alone (57% vs 75%) and lowers nominal rescue (83% to 64%).
- The **shared-post** staging was designed after inspecting held-out replays. It was then validated (24/24 on validation), but it should be described as a follow-up.

**Useful finding from Devang's diagnosis:** in the failing lower-kit seed, agents **saw fire at tick 9 and waited until it killed them at tick 20**. That is exactly the "failing unsafely" behaviour the proposal predicts, and it makes a good case study.

**Practical notes:**
- New code uses `hashlib.file_digest`, which needs **Python ≥ 3.11**. The README specifies 3.12. A 3.10 venv fails 8 tests. On my branch the trainer no longer needs it, but other scripts still do.
- PR #26 commits about 119 MB of checkpoints and archives to git. That's acceptable for a class repo, but cloning is slower.

---

## 4. Proposal vs. reality

The proposal ("Learning to Fail Safely Together") asked whether an adaptive teacher (D) improves safe fallback when rescue becomes impossible, without losing feasible rescues. It assumed agents would *persist* too long and die.

What we found is the **opposite failure**: RL agents **never attempt the rescue at all**. They learn to fail *too* safely. Teacher D cannot act on this because there is no persistence to correct. By the proposal's own pilot gate (feasible-only completion must be 30–80% before the full study), the full D study was never green-lit.

The proposal explicitly supports this kind of outcome:
- "The immediate deliverable is a literature-grounded methodological course paper."
- §13: "Separate planned from completed work and report negative or inconclusive outcomes."

**Scope changes to state in the paper:** 8×8 instead of 16×16; no A stratum, S (SPMARL) or H; 3–10 seeds instead of 8–20; 0.2–2M steps instead of 5M; Teacher D not in the final comparison (explain why).

---

## 5. Rubric (research paper track, 5 × 20%)

| Criterion | Where we stand / what to do |
|---|---|
| Presentation | Plenty of tables and figures. Pick 4–5 strong ones (§8). |
| Problem & motivation | The proposal covers it well. |
| **Novelty vs. literature** | Weakest spot. Pitch: certified feasible/infeasible matched rescue pairs, the finding that "RL fails by giving up, not by persisting" plus its exploration explanation, and demonstration-anchored RL that stays stable. |
| **Literature analysis + limitations** | Add learning-from-demonstrations work (DAgger, DQfD/DAPG-style BC + RL, self-imitation, Go-Explore / backward curricula from demonstrations) next to the proposal's curriculum refs. Tie Exp 1 to RLAAR [6] (abstention). |
| Ethics + AI disclosure | Easy points. Disclose the AI coding agents (Claude, ChatGPT) used for code, experiments and text, and state that results were independently re-verified. Ethics: a false "infeasible" call abandons a rescuable person; game rewards are not triage values; there is a single patient; the scripted safety overrides are not real-world guarantees. |

---

## 6. Exp 1: feasible-only training (proposal condition F)

**Question:** does seeing impossible missions teach MAPPO to give up?

**Setup:** `configs/mappo_8x8_feasible_only.yaml` is the hard config with `p_infeasible: 0.0`. Seeds 0–2; scored at about 500k steps, the proposal's pilot budget. A matched U (50/50) replication ran to about 25k steps; its long-run outcome is already covered by T17 (2M) and the publication 2M controls. Laptop CPU.

| Condition | Rescue (hard suite) | Salvage | Rescues during training | Locked into evacuation at |
|---|---:|---:|---:|---|
| F, feasible only (3 seeds) | 0 / 0 / 0% | 100% | 0 | 8.2k / 9.2k / 9.8k steps |
| U, 50/50 mix (3 seeds) | 0 / 0 / 0% | 100% | 0 | 10.8k / 9.2k / 9.2k steps |

**Exploration baseline:** 600 episodes per policy on feasible `hard` worlds.

| Policy | Kit pickup | Treatment started | Patient carried | Sheltered |
|---|---:|---:|---:|---:|
| Untrained MAPPO actor (3 init seeds) | 38% | **0%** | 0% | 0% |
| Uniform random actions | 40% | **0%** | 0% | 0% |

**Conclusion:** over-abandonment is an **exploration failure**. Treatment needs two agents on distinct cells next to the patient, one holding the kit, both choosing RESCUE for 3 consecutive ticks, and undirected exploration never produces that. PPO never sees the rescue reward, so evacuation wins. This also explains why every curriculum teacher failed: reweighting scenarios can't raise the probability of an outcome the student never reaches.

Details: [`docs/exp1-feasible-only/README.md`](https://github.com/AswaanthK/Cooperative-RL/blob/bhargav-rl-experiments/docs/exp1-feasible-only/README.md), figure [`curves.png`](https://github.com/AswaanthK/Cooperative-RL/blob/bhargav-rl-experiments/docs/exp1-feasible-only/at-500k/curves.png).

---

## 7. Exp 2: RL fine-tuning from imitation

**Question:** can MAPPO fine-tune the imitation policy without erasing its rescues? (Devang's T49 warm start went 21/15/25 to 0/0/1.)

**Why start from the faster-scout actors:** the hard-suite imitation actor earns a *lower* return than always-evacuate (about 17 vs 29.7), so RL is "right" to drop its rescues. The faster-scout actor earns *more* (33.3 vs 29.7), so keeping rescues pays off.

**Setup:**
- **Start:** the publication study's faster-scout imitation actors, seeds 200–204.
- **Training:** the publication PPO config (held-out test starts excluded, 1/3 infeasible worlds), learning rate 1e-4, fixed reward.
- **Scoring:** the publication protocol (held-out nominal and shifted suites, 216 worlds × 3 draws).
- **New opt-in options in `mappo/train.py`, both off by default:** `critic_warmup_steps` (critic-only updates first) and `demonstrations` (a cross-entropy loss to the scout's own demonstrations on the training worlds, decaying 1.0 to 0.1). The demonstrations are the same ones the starting actor was fit on, so no new expert data is used.

**200k steps, 5 seeds, held-out nominal suite:**

| Policy | Rescue per seed (%) | Mean rescue | Salvage | Return |
|---|---|---:|---:|---:|
| Start (imitation) | 69.0 / 68.5 / 69.4 / 72.7 / 73.1 | 70.6% | 98.9% | 33.31 |
| Plain RL | 64.1 / 69.0 / **0.0** / 66.9 / 69.0 | 53.8% | 98.6% | 31.85 |
| Warm-up only | 66.0 / 59.0 / **46.1** / 68.8 / 71.1 | 62.2% | 98.1% | 32.18 |
| **Demo loss only** | 70.1 / 66.7 / 72.0 / 71.8 / 72.7 | **70.6%** | **99.0%** | **33.33** |
| Warm-up + demo loss | 68.8 / 59.3 / 70.6 / 67.6 / 72.7 | 67.8% | 98.6% | 32.65 |

During training, every plain-RL seed dipped sharply once PPO updates started (to 7–43% by about 60k steps), and one never recovered. The demonstration loss is the ingredient that prevents this. The warm-up alone helps only partly.

**Demo loss only, 1M steps, 5 seeds, held-out nominal:**

| Policy | Mean rescue | Salvage (worst seed) | Deaths / ep | Return |
|---|---:|---:|---:|---:|
| Start | 70.6% | 98.9% (97.7%) | 0.20 | 33.31 |
| 500k | 68.8% | 98.2% (96.6%) | 0.20 | 32.69 |
| **1M** | 70.0% | **99.4% (98.6%)** | **0.15** | **34.17** |

Paired over seeds, 1M minus start:
- **Rescue:** −0.6 [−3.1, +1.6]
- **Salvage:** **+0.56 [+0.28, +0.83]**, up in all 5 seeds
- **Return:** +0.86 [−0.17, +1.98]

Shifted suite: rescue 6.9% to 12.5%, but the seeds are inconsistent. Late Gate A rescue stays at about 46%.

**Conclusion:** demonstration-anchored RL is stable and yields a small but consistent **RL-driven safety improvement**. It does not yet improve rescue or transfer.

Details: [`docs/exp2-demo-regularized-rl/README.md`](https://github.com/AswaanthK/Cooperative-RL/blob/bhargav-rl-experiments/docs/exp2-demo-regularized-rl/README.md). Code: `scripts/exp2.py`, `mappo/train.py`, `tests/test_exp2_options.py`. Configs: `configs/exp2/`.

---

## 8. Paper story and figures

**Story:** "We built the certified benchmark we proposed. RL agents failed in an unexpected way: they learned to fail *too* safely and never attempted rescue. Exp 1 shows this is an exploration failure, not an effect of impossible missions. Copying an actor-visible rule unlocks rescue (0% to 70%), and direct supervision of the RESCUE action is essential (0% without it). Plain RL fine-tuning can erase that skill; anchoring it with a demonstration loss keeps it stable and makes agents measurably safer. Under layout shift, learned agents *do* fail unsafely: they see fire and wait to die. That is the failure the proposal predicted."

**Figures:**
1. Exp 1 learning curves: F vs U collapse at about 10k steps (already exists).
2. Rescue vs. salvage bar chart for all methods: MAPPO, Teacher P, curricula, imitation variants, Exp 2 conditions, rules, oracle.
3. Exp 2 training curves: plain-RL dip and collapse vs. demo-anchored stability.
4. The "waits in fire" replay case study (Devang).
5. Optional: shifted-layout transfer table.

---

## 9. Plan for the next 9 days

**Weak spots to target:**
1. Moved kit/patient layouts: 7–13% rescue, about 70% salvage. This is the largest gap.
2. The late Gate A timing limit (about 46%), copied from the rule. The oracle shows earlier positioning can do better.
3. RL cannot discover rescue on its own (Exp 1).

The ground rules forbid reward changes, so all of these change how the agents *learn*:

| # | Method | Targets | Rationale | Est. coding / runtime (laptop) |
|---|---|---|---|---|
| 1 | **Online teacher-anchored PPO (DAgger-style):** the scout labels the correct action on the *student's own* states during RL | Moved layouts | Shifted failures are covariate shift. Coach the states the student actually reaches. | ~2 h / ~1 h |
| 2 | **Layout randomization in RL training** (kit/patient positions varied; test layouts held out) | Moved layouts | Varied *demonstrations* added about 12 points in Devang's follow-up | ~1 h / with #1 |
| 3 | **Teacher D on top of the anchored policy** | The proposal's main question | Agents now rescue, so D finally has signal | ~3 h / ~1–2 h |
| 4 | **Self-imitation learning** (replay the student's own better-than-expected episodes) | Late Gate A; exceeding the teacher | Lets RL lock in strategies the rule never used | ~2–3 h / ~1 h |

**Schedule:**

| Day | Work |
|---|---|
| Tue Nov 24 | #1 + #2, 5 seeds, held-out layouts |
| Wed Nov 25 | #3 Teacher D on the best version |
| Thu Nov 26 (Thanksgiving) | Long runs overnight |
| Fri Nov 27 | #4, then a combined comparison |
| **Sat Nov 28** | Final runs with 5–10 seeds (CURC via Devang if large). **Experiment freeze.** |
| Sun Nov 29 – Tue Dec 1 | Paper + slides |
| Wed Dec 2 | Final review and submit |

**Writing should start now, in parallel.** Intro, related work, simulator, method and ethics/AI do not depend on new results. Suggested split:
- **Devang:** results sections for his studies.
- **Aswaanth:** simulator, method and baseline sections.
- **Bhargav:** intro, ethics/AI, and the Exp 1/2 sections.

---

## 10. Compute and timing notes

- **Bhargav's laptop** (AMD 16-thread CPU, CPU-only PyTorch): benchmark 1,354 joint steps/s, about 13 min per 1M steps on the default config.
  - **Caveat:** once a policy evacuates immediately, episodes are about 5 ticks, a PPO round's fixed cost dominates, and throughput drops to about 120–170 steps/s per run. A from-scratch MAPPO run that collapses therefore takes about 3–4 h for 2M steps.
  - Rescue-attempting policies (Exp 2) run far faster: a batch of 6 × 200k-step runs took about 20 min, and 5 × 1M about 35 min.
  - Scoring on the publication suites takes about 1–1.5 min per checkpoint.
- **GPU (RTX 3060):** not worth it. The bottleneck is the Python simulator, and the network is tiny. The best case would be about 25 to 10 min per 2M run, at the cost of setup time and non-deterministic results. Running seeds in parallel on CPU gives a similar benefit for free.
- **CURC:** only Devang can submit. It's worth it only for many parallel runs (e.g. 40 runs) or long runs (2M+). The laptop is faster end-to-end for batches of ≤ 6–10 runs.

---

## 11. Open questions / action items

- [ ] **Confirm the deadline date:** Dec 3, 2026 is a **Thursday**, not a Wednesday.
- [ ] **Devang:** where does "0/180 → 90/180" come from?
- [ ] **Team:** review and merge PRs **#25 → #24 → #26**, then `bhargav-rl-experiments` (or cherry-pick).
- [ ] **Everyone:** use Python ≥ 3.11 (README: 3.12).
- [ ] **Team:** decide the method framing for the paper (demonstration-anchored RL) and who writes which section.
- [ ] **Team:** draft the AI-use disclosure covering all coding agents used.
- [ ] Update AGENTS.md Status/Results once the branches are merged.
