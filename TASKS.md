# TASKS.md

Small tasks you can each take on one branch. To claim a task, put your name in **Owner** and commit that on `main` before you start, so two people don't take the same one. Branch name: `t<ID>-short-name`. Every task is done only when `pytest -q` passes and the "Done when" condition holds. Rules and shared interfaces are in [AGENTS.md](AGENTS.md).

Size: **S** ≈ under 2 h with an agent, **M** ≈ half a day. **Deps** must be merged first. ⚠ = touches `coop_rescue/env.py` and needs a second reviewer.

**Start now (no deps):** T01, T02, T03, T05, T07, T09, T18, T19, T20, T21, T24, T27, T28, T29, T30, T34, T35, T37, T51, T52, T53.
**Highest priority first:** T03 → T04 → T17 (get MAPPO training), T05 → T06/T07 → T10–T12 → T16 (the "too easy" verdict), T19 → T23 (failure types).

## 0. Setup and infrastructure
| ID | Task | Files | Done when | Deps | Size | Owner |
|---|---|---|---|---|---|---|
| T01 | Verify setup on Windows/Mac/Linux; document CPU-only torch install | README.md | Fresh clone → `pytest -q` passes following README alone | – | S || Aswaanth |
| T02 | GitHub Actions CI running `pytest -q` on push and PR | .github/workflows/ | Green check on a PR | – | S || Aswaanth |
| T03 | Throughput benchmark: joint steps/sec for collect, update, and both | scripts/benchmark.py | Prints steps/sec; numbers recorded in AGENTS.md Results | – | S || Aswaanth |
| T04 | Budget training by `total_joint_steps` instead of `iterations` | mappo/train.py, configs/ | `--total-steps 2e6` stops at ~2M; old flag still works | T03 | S | Bhargav |
| T05 | `Policy` interface (see AGENTS.md) + `RandomPolicy` + `MappoPolicy` wrapper around a checkpoint | eval/policy.py | Both run a full episode through one loop | – | S | Bhargav |
| T06 | Generic evaluator: any `Policy` × frozen worlds → JSON of `summarize()` metrics | eval/run.py | `python -m eval.run --policy random` and `--policy mappo --ckpt …` both work | T05, T07 | M | Bhargav |
| T07 | Frozen eval world set: fixed list of scenarios + seeds (F-A, F-B, I, with commander rotation), saved to a file | eval/worlds.py | Same worlds every call; test asserts determinism | – | S | |
| T08 | Seed aggregation: across runs, mean ± std and bootstrap 95% CI for every metric | analysis/aggregate.py | Table for ≥2 run dirs | T06 | S | |
| T09 | Learning-curve plots from `metrics.jsonl` (multiple seeds overlaid, mean band) | analysis/plot_curves.py | PNG per metric | – | S | |

## 1. Rule baselines (is the task too easy?)
| ID | Task | Files | Done when | Deps | Size | Owner |
|---|---|---|---|---|---|---|
| T10 | Always-evacuate policy | baselines/evacuate.py | Runs via `Policy`; I-salvage ≈ 1, F-completion = 0 | T05 | S || Devang |
| T11 | Always-rescue policy (ignores evidence; BFS to kit → patient → shelter, two agents coordinate RESCUE) | baselines/always_rescue.py | Completes fixture F worlds | T05 | M || Devang |
| T12 | Scout → SHARE → rescue-if-open-else-evacuate rule (uses only actor-visible info) | baselines/scout_rule.py | Reproduces sensible behaviour on all 3 fixture worlds | T11 | M || Devang |
| T13 | Fixed retreat-time rule: rescue until tick k, then evacuate; tune k on validation seeds | baselines/retreat_time.py | Best k reported | T11 | S | Bhargav |
| T14 | Always-UNCERTAIN reporter (report baseline that wraps any policy) | baselines/reporters.py | Unsupported-INF = 0 by construction | T05 | S | Bhargav |
| T15 | Privileged oracle policy (knows `cfg.seals`; upper bound only, never a fair baseline) | baselines/oracle_policy.py | F-completion and I-salvage near max | T11 | S || Aswaanth |
| T16 | **Pilot-gate report**: run T10–T15 on T07 worlds, write verdict (rules ≥95% F and I, ≤2% unsupported ⇒ too easy) | analysis/pilot_gate.md | Verdict in AGENTS.md Results | T06, T10–T15 | S || Aswaanth |

## 2. MAPPO baseline
| ID | Task | Files | Done when | Deps | Size | Owner |
|---|---|---|---|---|---|---|
| T17 | Run 3 baseline seeds (0, 1, 2) | runs/ | Runs finish; run names + final metrics in Results | T04 | S | |
| T18 | Keep periodic checkpoints (`checkpoint_<steps>.pt`) instead of overwriting | mappo/train.py | Multiple checkpoints per run | – | S || Aswaanth |
| T19 | Per-tick trajectory logging for eval episodes (positions, actions, packets, reports+audits, fire, deaths) to JSONL. Logging only, no rule changes | eval/trajectory.py | One JSONL line per tick; replays match `episode_summary()` | – | M | |
| T20 | Unit tests for `compute_gae` and `ppo_update` (shapes, masking of inactive agents, terminal handling) | tests/test_mappo.py | Tests pass | – | S || Aswaanth |
| T21 | Action-usage metrics per iteration (fraction of PICKUP, RESCUE, SHARE, INTENT, WAIT) | mappo/rollout.py | New fields in `metrics.jsonl` | – | S || Aswaanth |
| T22 | Hyperparameter mini-sweep: lr {1e-4, 3e-4} × entropy {0.01, 0.03}, 1 seed each, short budget | configs/, runs/ | Table in Results | T04 | S | Devang |

## 3. Failure analysis
| ID | Task | Files | Done when | Deps | Size | Owner |
|---|---|---|---|---|---|---|
| T23 | Failure classifier: label each episode (a) no rescue completed, (b) premature abandonment in F, (c) persistence death in I, (d) evidence seen but not shared/used, (e) unsupported report | analysis/failures.py | % table per policy | T19 | M | |
| T24 | Evidence-time metrics: diagnosis delay, sharing delay, censored fractions (proposal §10) | analysis/evidence_times.py | Metrics from `episode_summary()` fields | – | S | |
| T25 | Avoidable harm + salvage decomposition (deaths before vs after diagnosis) | analysis/harm.py | Metrics per policy | T19 | S | |
| T26 | Case-study renderer: trajectory JSONL → annotated text (or GIF) | analysis/render.py | 3 case studies in docs/ | T19 | S | |

## 3b. Env hardening (opt-in, default off; feeds the "too easy" decision)
| ID | Task | Files | Done when | Deps | Size | Owner |
|---|---|---|---|---|---|---|
| T27 | ⚠ Env option: randomized starts with both gates out of initial view (default off) | coop_rescue/config.py | Test: no agent sees a gate at t=0; fixtures unchanged | – | S || Aswaanth |
| T28 | Enable seal tick 16 in sampler config + test bound > 16 | configs/, tests/ | Test passes | – | S || Aswaanth |
| T29 | Fire intervals {4, 6} + check mobile evacuation stays achievable | tests/ | Scripted evacuate survives in every sampled scenario | – | S || Aswaanth |
| T30 | Evaluator-only evidence-distance label (min steps for two agents to observe both gates) | coop_rescue/oracle.py | Function + test; never in obs | – | S | Aswaanth |
| T55 | Randomized frozen eval suite: per-trial hidden-gate starts (T27), oracle-witnessed (F rescue + I salvage), `--worlds fixture|random|all` in eval and pilot gate | eval/make_random_worlds.py, eval/worlds_random.json, eval/worlds.py | 30 unique start sets × F-A/F-B/I; generator reproduces the file | T15, T27 | S | Aswaanth |
| T56 | Hard eval suite + training config: fire interval 6, seal tick 12/16, hidden-gate random starts; oracle-witnessed; default `--worlds hard` | eval/make_random_worlds.py, eval/worlds_hard.json, configs/mappo_8x8.yaml | Pilot gate on `hard` not tripped (scout 43% F) | T28, T29, T55 | S | Aswaanth |

## 4. Env correctness and certificates
| ID | Task | Files | Done when | Deps | Size | Owner |
|---|---|---|---|---|---|---|
| T31 | Mobile-salvage witness: for any scenario, a scripted plan sheltering all 3 mobile agents | coop_rescue/oracle.py | Sampler rejects scenarios without one | T29 | M | |
| T32 | Feasible-rescue witness: scripted plan that completes the full rescue in F scenarios (replayed) | coop_rescue/oracle.py | Sampler rejects F scenarios without one | T11 | M | |
| T33 | Pre-seal observation equality test across paired F/I worlds under randomized starts | tests/ | Test passes for 100 sampled pairs | T27 | S | |
| T34 | Leak test: actor obs identical when only `stratum`/`pair_id`/`seals` differ before the seal tick | tests/ | Test passes | – | S | |
| T35 | ⚠ Env snapshot/clone (`env.snapshot()` / `env.restore()`), needed for checkpoint starts and matched-checkpoint tests | coop_rescue/env.py | Restored env continues identically to original | – | M | |
| T36 | Exhaustive tiny-grid oracle cross-check (proposal week 1), optional | tests/ | Zero disagreements on 6×6 instances | T32 | M | |

## 5. Curriculum / teachers
| ID | Task | Files | Done when | Deps | Size | Owner |
|---|---|---|---|---|---|---|
| T37 | `Sampler` interface + `UniformSampler` + `--sampler` flag in train | curriculum/, mappo/train.py | Default training unchanged | – | S | |
| T38 | `FeasibleOnlySampler` (condition F) | curriculum/ | Only F scenarios sampled | T37 | S | |
| T39 | Context bins (stratum × seal tick × fire interval × evidence band) + occupancy report | curriculum/bins.py | Prints bin counts | T28–T30, T37 | S | Aswaanth |
| T40 | Probe runner: fixed probe episodes per bin, steps charged to budget, no student update | curriculum/probes.py | Returns per-bin summaries | T37, T39 | M | Bhargav |
| T41 | Priority machinery: EMA(0.3), positive learning progress + 0.02, 20/80 uniform/priority, 25% bin cap | curriculum/priority.py | Unit test on toy loss sequence | T39 | S | Aswaanth |
| T42 | Teacher P (return-progress score) | curriculum/teachers.py | Trains end to end | T40, T41 | S | Devang |
| T43 | Teacher D (diagnostic error E + salvage H score) | curriculum/teachers.py | Trains end to end | T40, T41 | S | Bhargav |
| T44 | Checkpoint start states from scripted plans at their true tick | curriculum/checkpoints.py | Starts restore correctly; eval still from t=0 | T35 | M | |
| T45 | FBC teacher (checkpoint bins + L = 0.5·(1−F-completion) + 0.3·E + 0.2·H) | curriculum/teachers.py | Trains end to end | T43, T44 | S | Devang |

## 6. Alternative methods (only if failure analysis points here)
| ID | Task | Files | Done when | Deps | Size | Owner |
|---|---|---|---|---|---|---|
| T46 | Learned SHARE selection head (replace fixed rule; keep rule as option) | mappo/, coop_rescue/env.py ⚠ | Trains; rule mode unchanged | T23 | M | |
| T47 | Learned evidence pointer head + pointer loss (weight 0.05) | mappo/ | Trains; auto-citation still available | T23 | M | |
| T48 | Matched-checkpoint evidence interventions: mask, delay 4 ticks, or remove gate tokens at eval | eval/interventions.py | Metric deltas per intervention | T35 | M | |

## 7. Experiments
| ID | Task | Files | Done when | Deps | Size | Owner |
|---|---|---|---|---|---|---|
| T49 | Final comparison: U vs P vs method vs method ablation, 5 matched seeds | runs/ | All runs finished | method chosen | M | |
| T50 | Results tables + CIs + guardrail check (F-completion within 5 points) | analysis/ | Tables in docs/ | T08, T49 | S | |

## 8. Write-up
| ID | Task | Files | Done when | Deps | Size | Owner |
|---|---|---|---|---|---|---|
| T51 | Literature check: reverse/start-state curricula (Florensa 2017, Backplay), LP teachers (TSCL, ALP-GMM), PLR/ACCEL, infeasibility detection in MARL; verify proposal's 2026 citations | docs/related_work.md | Closest-work list with how each differs | – | M | |
| T52 | Map + mechanics figure | docs/figures/ | Figure exported | – | S | |
| T53 | Methods section (env, MVP deviations, MAPPO, metrics) | docs/ | Draft | – | M | |
| T54 | Results + limitations + scope cuts section | docs/ | Draft | T50 | M | |
