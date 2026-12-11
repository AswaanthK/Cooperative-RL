# Manuscript results notes

These notes summarize the estimates and checks used in the manuscript. The [experiment evidence](README.md) links to the detailed reports, protocols, and per-seed scores. Intervals are 95% percentile bootstrap intervals based on 10,000 resamples of training seeds. Paired effects are computed within each seed before resampling.

## E0. Evaluation suites
- `hard` suite: 90 oracle-witnessed worlds (fire interval 6, seal 12/16, hidden-gate random starts). Used for T17, T19/T23, Exp 1, T49.
- Publication held-out suites: `nominal` and `shifted` (kit (4,1), patient (3,6)); 216 worlds each = 72 matched assignments/timings × 3 seal outcomes (A sealed, B sealed, both sealed), so 144 F + 72 I. Test start groups never seen in training (split seed 20261123: 10 train, 4 validation, 6 test groups). Learned policies: 3 action draws per world.
- Six unseen placements panel (`transfer-protocol.json`): six held-out kit/patient placements including shifted; each has 144 feasible witnesses and 72 infeasible witnesses.

- Settings: infeasible share 1/2 in early `hard`-suite runs, 1/3 in the held-out study (manifest). Teacher P cap 80% (held-out). Teacher D: layout experiment only, from the imitation actor with the demo loss, cap 25%.

## E1. Pilot gate on `hard` (difficulty calibration)
| Policy | Rescue | Salvage |
|---|---:|---:|
| Scout rule | 43% | 100% |
| Always rescue | 100% | 42% |
| Always evacuate | 0% | 100% |
| Privileged oracle | 100% | 100% |
At fire interval 8 the scout rule reached 97% / 100% (too easy). At fire interval 4 the oracle fails 22% of nominally feasible worlds (excluded).

## E2. RL alone
- T17: MAPPO, 3 seeds × 2M joint steps, hard suite: rescue 0%, salvage 100% (SD 0), mean return 29.735.
- Failure classifier (T19/T23), 9 MAPPO checkpoints (first ≈24k, ≈1M, 2M steps; 90 episodes each): 100% (a) no rescue and 100% (b) premature abandonment; 0% (c) persistence death; 0% (e) unsupported report. Every MAPPO episode ended within 6 ticks with no gate observation, pickup, RESCUE or SHARE. 1,260 trajectories replayed exactly.
- Publication study: uniform MAPPO (10 seeds, 200k) and Teacher P (10 seeds): 0.00% rescue, 100.00% salvage, return 29.72 on both suites. Uniform MAPPO 2M (3 seeds): identical.
- FBC curricula (staged, refined, one-decision, retained; 3 seeds each): 0% tick-zero rescue, 100% salvage.
- T49.1 diagnostic: in the retained curriculum's final actors, P(joint RESCUE at the final treatment decision) = 3.32e-11, 7.05e-9, 4.55e-11 (seeds 0–2). Supplying that one decision: 30/64, 32/64, 32/64 assisted rescues (94/192). The retained curriculum completed treatment in 13 of 21,235 assisted training episodes.

## E3. Exp 1 — exploration diagnosis (hard suite)
| Condition (3 seeds) | Steps | Rescue | Salvage | Training rescues | Lock-in to evacuation |
|---|---|---:|---:|---:|---|
| F: feasible only | ≈495k | 0/0/0% | 100% | 0 | 8.2k / 9.2k / 9.8k |
| U: 50/50 mix | ≈25k | 0/0/0% | 100% | 0 | 10.8k / 9.2k / 9.2k |
Mean episode length drops from ≈40 to ≈5 ticks between 5k and 12k joint steps; then the PICKUP and RESCUE shares are exactly zero.
| Policy (600 feasible episodes) | Kit pickup | Treatment started |
|---|---:|---:|
| Untrained MAPPO actor (3 init seeds) | 38.2–38.3% | 0% |
| Uniform random legal actions | 40.3% | 0% |

## E4. Imitation (publication study, held out, 10 seeds 200–209)
| Policy | Nom. rescue | Nom. salvage | Nom. return | Shift rescue | Shift salvage |
|---|---:|---:|---:|---:|---:|
| Uniform MAPPO | 0.00 | 100.00 | 29.72 | 0.00 | 100.00 |
| Teacher P | 0.00 | 100.00 | 29.72 | 0.00 | 100.00 |
| Scout imitation | 23.03 [21.62, 24.63] | 98.72 | 13.82 | 1.23 | 94.18 |
| Imitation w/o treatment labels | 0.00 | 98.87 | 9.56 | 0.00 | 93.41 |
| Faster-scout imitation | 70.30 [68.73, 71.64] | 99.07 [98.72, 99.34] | 33.34 | 8.77 | 69.23 |
| Always evacuate (rule) | 0.00 | 100.00 | 29.72 | – | – |
| Fixed-time retreat (rule) | 50.00 | 58.33 | 30.70 | – | – |
| Scout rule | 41.67 | 100.00 | 18.52 | – | – |
| Faster scout rule | 75.00 | 100.00 | 34.98 | 75.00 | 100.00 |
| Privileged oracle | 100.00 | 100.00 | 42.12 | 100.00 | 100.00 |
- Faster − original scout imitation, Gate A rescue: +45.28 pp [44.07, 46.30]. All 978 faster-scout Gate A rescues followed a tick-12 seal. After a tick-16 seal, carry began in 1,038/1,080 Gate A trials but none had a safe path to shelter (988 started one tick past the latest safe departure).
- Shifted: faster − original imitation salvage −24.95 pp [−27.89, −21.30]; worst seed 67.44%.
- T49 (hard suite, 5 seeds): scout imitation 94/300 rescues vs 0/300 for U, P, ablation; +31.33 pp [28.00, 36.00]; salvage 98.67% vs 100% (−1.33 [−2.44, −0.22]); all method seeds > 95% salvage. Warm-start plain PPO on the original-scout actor: 21/15/25 → 0/0/1 rescues.

## E5. Demo anchor (Exp 2 / Exp 4; nominal suite, 10 seeds 200–209, 1M steps)
| Condition | Rescue | Salvage | Deaths/ep | Return |
|---|---:|---:|---:|---:|
| Start (faster-scout imitation) | 70.30 | 99.07 | 0.19 | 33.34 |
| Plain PPO | 35.72 | 99.77 | 0.04 | 32.89 |
| PPO + demo anchor | 70.30 | 99.44 | 0.10 | 34.72 |
| PPO + anchor + SIL (0.1) | 70.14 | 99.40 | 0.09 | 35.04 |
Per-seed rescue: plain PPO 43.8/73.4/0.0/72.0/70.4/0.0/48.8/48.8/0.0/0.0; anchor 63.9/70.4/71.3/70.6/73.6/67.6/72.5/69.7/73.1/70.4.
| Paired (10 seeds) | Δ rescue | Δ salvage | Δ return | Δ deaths/ep |
|---|---:|---:|---:|---:|
| Plain − start | −34.58 [−53.03, −16.64] | +0.69 [+0.37, +1.03] | −0.45 [−2.07, +1.09] | −0.16 [−0.19, −0.11] |
| Anchor − plain | +34.58 [+16.27, +53.56] | −0.32 [−0.68, +0.06] | +1.83 [+0.19, +3.52] | +0.07 [+0.02, +0.11] |
| Anchor − start | +0.00 [−1.55, +1.32] | +0.37 [+0.11, +0.62] | +1.38 [+0.59, +2.18] | −0.09 [−0.14, −0.05] |
| SIL − anchor | −0.16 [−1.81, +1.81] | −0.05 [−0.60, +0.35] | +0.32 [−0.52, +1.24] | −0.02 [−0.05, +0.01] |
- Exp 2 (200k screen): every plain-PPO seed dipped to 7–43% rescue by ≈60k steps; critic warm-up alone helped partly; the anchor prevented the dip in every seed.
- Shifted suite, single-layout methods (10 seeds): start 8.77 / 69.23; plain 2.01 / 81.79; anchor 12.11 / 72.16 (anchor − start salvage +2.93 [+1.27, +4.60]).

## E6. Layout shift case studies (scripted interventions marked)
- Kit-only and combined shift: agents across the wall at the seal in 1,959/2,160 infeasible trials vs 55 on nominal; stranded agents (1,978 kit-only, 1,979 combined) all alive on the patient side at the horizon. Crossing guard + cut retreat (scripted): combined-shift salvage 69.23 → 99.52%, rescue 8.77 → 20.19%.
- Lower-kit layout, seed 302: 483/648 sheltered; 164/165 deaths: the agent saw fire at tick 9, died at tick 20 at (7,2), held Gate B seal evidence, lacked Gate A evidence; in 161/164 it chose WAIT on every decision from first sighting to death. Visible-fire retreat guard (scripted): 648/648.
- Shared waiting post at (4,2) (follow-up, designed after inspecting held-out replays): nominal late Gate A rescues 1/324 → 304/324 (3 seeds); nominal rescue 69.98 → 94.37%. Shifted patient (3,6): carry needed by tick 22, earliest possible tick 24.
- Planned navigation (scripted movement): combined-shift rescue 8.18 → 57.33%, nominal 83.41 → 64.35%.

## E7. Transfer
- Varied demonstrations (shared-post actors, 3 seeds): 4 placements vs nominal only: +12.30 pp rescue, +12.62 pp salvage over 5 changed placements. Public map blueprint input: +2.85 (nominal demos), −4.80 (varied demos).
- Grid size (shared-post scout imitation, seeds 500–502):
| Train | Test | Rescue | Salvage |
|---|---|---:|---:|
| 8×8 | 8×8 | 94.83 | 98.82 |
| 16×16 | 16×16 | 94.83 | 99.18 |
| 8×8 | 16×16 | 0.00 | 23.92 |
| 16×16 | 8×8 | 18.83 | 93.00 |
Same-size difference +0.00 [−1.16, +0.93].
- Layout randomization during RL only (from nominal imitation, 5 seeds): unseen placements salvage +13.81 [10.16, 17.68], return +12.12 [9.47, 14.61] vs the anchor at 500k; nominal rescue falls to ≈6% by 1M.
- Multi-layout recipe (seeds 200–204):
| Policy | Nom. rescue | Nom. return | Shift rescue | Shift salvage | Unseen rescue / salvage / return |
|---|---:|---:|---:|---:|---|
| Layout randomization in RL | 6.02 | 30.10 | 0.88 | 94.01 | 0.15 / 98.91 / 29.04 |
| Teacher D over layouts | 8.43 | 30.27 | 0.14 | 95.00 | 0.03 / 98.34 / 29.04 |
| Multi-layout imitation | 66.85 | 32.83 | 10.51 | 94.38 | 3.15 / 96.99 / 18.29 |
| Multi-layout + anchor + SIL | 68.24 | 36.77 | 21.67 | 99.60 | 5.49 / 98.66 / 24.59 |
Fine-tuned − start: nominal Δrescue +1.39 [−3.33, +5.74], Δsalvage +0.83 [+0.06, +2.19], Δreturn +3.94 [+3.42, +4.44], Δdeaths −0.16 [−0.18, −0.15]; shifted +11.16 [+5.32, +16.99], +5.22 [+0.28, +13.15], +9.53 [+7.07, +13.09], −0.21 [−0.32, −0.12]; unseen +2.35 [+0.25, +4.44], +1.67 [+0.06, +3.29], +6.30 [+4.61, +7.87], −0.18 [−0.22, −0.15].
vs layout randomization (unseen): rescue +5.35 [3.52, 7.09], return −4.45 [−7.00, −2.00]; vs Teacher D: rescue +5.46 [3.64, 7.06]. Shifted Gate B rescue 43.15%, Gate A 0.19%. Seed 204 upper-kit salvage 93.98% (only cell < 95%). Single-layout anchored PPO salvage on the six unseen placements ≈81% (Figure 4).

## E8. Negatives
- Teacher D − uniform layouts (unseen): rescue −0.12 [−0.39, +0.03], salvage −0.58 [−3.96, +2.40], return +0.00 [−1.10, +1.12].
- Online coach (DAgger-style): all 10 runs fell to 0% rescue within ≈120k steps; ≈40% student–coach agreement; the scout rule is stateful.
- SIL: 5 seeds return +1.35 [+0.44, +2.52]; 10 seeds +0.32 [−0.52, +1.24].

## E9. Manuscript and study figures
- `fig_rescue_by_seed` = [Rescue by seed](../../paper/figures/rescue_by_seed.pdf)
- `fig_rescue_salvage_all` = [Rescue and salvage](../../paper/figures/rescue_salvage_all.pdf)
- `fig_layout_transfer` = [Layout transfer](../../paper/figures/layout_transfer.pdf)
- `fig_exp1_curves` = [Feasible-only learning curves](../../paper/figures/exp1_curves.png)
- `fig_milestones` = [Rescue milestones](../publication-study/figures/rescue-milestones.pdf)

## E10. Compute
CPU only. Apple M3, 4 threads: 3,525 joint steps/s combined. CURC Alpine CPU arrays. A 1M-step anchored run ≈ 17–21 min on Alpine at 2 threads; ≈1–1.5 h on a laptop CPU.
