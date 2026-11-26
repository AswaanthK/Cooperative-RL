# AGENTS.md

Context for anyone (human or coding agent) working in this repo. Setup, layout and MVP deviations are in [README.md](README.md).

## Project goal
Neural networks course project. Train recurrent MAPPO on the 8x8 cooperative rescue task, find where it fails, then design our own cooperative RL method that targets the observed failure. The proposal PDF ("Learning to Fail Safely Together", 10 Oct 2026) is the reference design. Its full 6-teacher, ~400M-step study is out of scope.

## Ground rules
- `pytest -q` must pass before any commit. The six fixture rewards in `tests/test_reference_trajectories.py` (47.78, 28.98, 47.58, 28.78, 7.94, 28.79) are the regression anchor for env changes.
- Never feed evaluator-only fields (`cfg.seals`, `stratum`, `pair_id`, `episode_summary()`) into actor observations. Only the critic's `env.state()` may be privileged.
- Keep the physical reward fixed across all conditions; reports earn no scalar reward.
- Only certifiable event times: on the 8x8 map the earliest-patient-exit bound is 18, so `seal_ticks` must be < 18 (12 is the default).
- Seeds are the unit of comparison: run >= 3 seeds per condition and report means with spread.

## Status
- [x] Simulator + report audit; six report fixtures reproduce exactly
- [x] Recurrent MAPPO code, evaluator (T05–T07), seed aggregation + plots (T08–T09)
- [x] Rule baselines T10–T14, privileged oracle T15, pilot gate T16
- [x] Task made harder (T27–T29, T55–T56): pilot gate **NOT TOO EASY** on the `hard` suite
- [x] Pre-training: periodic checkpoints (T18), GAE/PPO tests (T20), action-usage metrics (T21)
- [x] **Phase 1:** MAPPO baseline runs (T17) + failure-analysis tooling (T19, T23)
- [x] **Phase 2:** failure analysis selected feasibility-boundary curriculum for early rescue abandonment
- [x] **Phase 3:** retained curriculum and demonstration candidates piloted, standalone scout imitation qualified
- [x] **Phase 4:** T49 five-seed comparison and T50 paired analysis
- [ ] **Phase 5:** write-up

## Plan of action (from 2026-11-13)
Names: fill in who is Partner 1 / Partner 2. Claim the task IDs in TASKS.md as usual; one branch per task.

### Phase 1: baseline + analysis tooling (now, all in parallel)
| Who | Tasks | Done when |
|---|---|---|
| **Aswaanth** | **T17** MAPPO baseline: 3 seeds × 2M steps on the hard config (`python -m mappo.train --run-name baseline_s{0,1,2} --seed {0,1,2} --total-steps 2e6 --threads 4`), then `python -m eval.run --policy mappo --ckpt runs/baseline_s{N}/checkpoint.pt` for each. Use the Mac if possible (~10–20 min/seed; ~1.3 h/seed on the Windows laptop). Optional first: **T22** lr × entropy mini-sweep. | Final metrics per seed + mean ± spread (T08 `analysis.aggregate`) and learning curves (T09) in Results |
| **Partner 1** | **T19** per-tick trajectory logging for eval episodes (positions, actions, packets, reports + audits, fire, deaths) to JSONL; then **T26** case-study renderer | Replays match `episode_summary()`; 3 case studies in `docs/` |
| **Partner 2** | **T23** failure classifier: label each episode (a) no rescue completed, (b) premature abandonment in F, (c) persistence death in I, (d) evidence seen but not shared/used, (e) unsupported report. Build on T19's logs; test on rule baselines + scripted fixtures first (Scenario D = (c)). Then **T24** evidence-time metrics and **T25** avoidable harm | % table per policy (rules, oracle, MAPPO) |

**Phase 1 ends when:** T17, T19 and T23 are merged and the classifier has been run on the MAPPO checkpoints (final and a few periodic `checkpoint_<steps>.pt`).

### Phase 2: decision meeting (all three, ~1 hour)
Look at: MAPPO vs rules vs oracle on `hard` (F-completion, I-salvage, deaths, unsupported INF), learning curves, `act_*` usage, failure-type percentages, 2–3 case studies. Pick the method with the rule in "End-of-Phase-0 decision meeting" below:
- mostly (a) never completes the rescue → feasibility-boundary curriculum (FBC: T35 → T44 → T45)
- mostly (c) persistence deaths in I → teacher D (T37 → T39–T41 → T43)
- mostly (d) evidence unused → learned SHARE / pointer head (T46–T47)
- MAPPO already near the oracle → the task is still too easy for learning; harden further (kit position, seal timing) before any method work

Write the decision + reasons in Results.

### Phase 3: own method (split by the chosen path)
Typical split: one person on the core method, one on its supporting infrastructure (e.g. T35 env snapshot, T37 sampler interface), one on the method ablation + evaluation interventions (T48). Prototype on short budgets first; only the final config gets full seeds.

### Phase 4: final comparison
**T49:** U (baseline MAPPO) vs P (return-progress teacher) vs our method vs method ablation, 5 matched seeds each, identical eval worlds. **T50:** tables with CIs; primary = I-salvage, guardrail = F-completion within 5 points of U.

### Phase 5: write-up
**T51** related work (can start any time), **T52** figures, **T53** methods (can start any time), **T54** results + limitations.

## Team plan: Phase 0
Three people, each with an AI agent, on this one repo. **Work is picked from [TASKS.md](TASKS.md)**: claim a task, branch `t<ID>-short-name`, and edit only the files that task lists. If you need a change outside them (especially in `coop_rescue/env.py`), stop and describe it in your summary instead of making it. A silent env change invalidates baseline runs that are already training. The track table below is a coarse grouping of those tasks.

### Shared interfaces (agree before coding; change only with all three people)
```python
# Policy: rules and MAPPO run through the same evaluator.
class Policy:
    def reset(self, env: RescueParallelEnv) -> None: ...
    def act(self, env: RescueParallelEnv, obs: dict) -> tuple[dict[str, int], dict | None]:
        """Returns (actions per agent, commander report or None). Rule policies may
        read only what the actor may see: obs, the agent's own memory via
        env.accessible(agent), and public map facts. No cfg.seals/stratum/pair_id."""

# Sampler: teachers plug into training here.
class Sampler:
    def sample(self, rng: np.random.Generator) -> ScenarioConfig: ...
    def update(self, probe_summaries: list[dict]) -> None: ...  # no-op for static samplers
```

### Tracks and file ownership
| Track | Owns | Delivers |
|---|---|---|
| **1. Rule baseline + eval harness**: is the task too easy? | `baselines/`, `eval/` (generalizes `mappo/evaluate.py` to any `Policy`) | Scout-gate → SHARE → rescue-if-open-else-evacuate rule; validation-tuned fixed retreat-time rule; one eval script over frozen worlds reporting `summarize()` metrics; pilot-gate verdict (rules ≥95% F-completion and I-salvage with ≤2% unsupported INF ⇒ task too easy) |
| **2. MAPPO runs + failure analysis**: where does MAPPO fail? | `mappo/`, `analysis/`, `runs/` | Venv + throughput measurement (set `iterations` to a sensible wall-clock budget); 3 seeds in the background; classifier for failure types (a)–(e) below; `render_text()` trajectory dumps; learning curves, failure-type percentages, 2–3 case studies |
| **3. Env hardening + sampler scaffolding**: prepares the method | new options in `coop_rescue/config.py`, `curriculum/`, new tests | Opt-in, certifiable options: randomized starts with gates out of initial view, seal tick {12, 16}, fire interval {4, 8}, evaluator-only evidence-distance label; tests for the timing bound and pre-seal obs equality across paired worlds; `UniformSampler` (today's behaviour) plus shared bin/probe/EMA-priority machinery; `--sampler` flag in `mappo/train.py` (coordinate with track 2). **No teacher score function yet.** |

### Rules for all tracks
- One branch per person; merge to `main` only with `pytest -q` passing.
- New env/config options **default off**: the six fixture rewards must never change.
- `coop_rescue/env.py` changes need review by one other person before merge.
- Tick your box in Status when done; record results (numbers + run names) under Results below.

### End-of-Phase-0 decision meeting
1. **Is the task hard enough?** If rules pass the "too easy" gate, make track 3's harder settings the default and re-run tracks 1–2 on them.
2. **Which failure dominates?** Pick the method:
   - (a) never completes the rescue → **feasibility-boundary curriculum (FBC)**: teacher over start checkpoints cloned from scripted reference plans at their true tick (keeps the timing bound valid), priority L = 0.5·(1 − F-completion) + 0.3·E + 0.2·H with the proposal's EMA learning-progress rule; evaluate from t=0 only.
   - (c) persistence deaths in I worlds → pure proposal teacher **D**.
   - (d) evidence acquired but unused → learned SHARE / pointer head.
3. **Phase 3 comparison:** U vs P (return-progress teacher, same sampler) vs our method vs method ablation; 5 matched seeds each; primary = I-salvage, guardrail = F-completion within 5 points. S (SPMARL), H, and the A stratum are deliberate scope cuts.

### Results
_(append per track: date, run names, key numbers)_

**T03 throughput.** `python -m scripts.benchmark --iterations 10 --warmup 1 --threads 4` measures the default 8×8 training config, with 32 episodes per rollout and seed 0. The actor starts from fresh weights and updates after each rollout.

| Date | Host | PyTorch | Threads | Collect (steps/s) | PPO update (steps/s) | Combined (steps/s) |
|---|---|---|---:|---:|---:|---:|
| 2026-11-13 | macOS, Apple M3 | 2.15.0 | 4 | 9,915 | 5,470 | 3,525 |
| 2026-11-11 | Windows, Intel Raptor Lake mobile | 2.15 CPU | 1 | 396 | 147 | 107 |
| 2026-11-11 | Windows, Intel Raptor Lake mobile | 2.15 CPU | 4 | 522 | 218 | 154 |
| 2026-11-11 | Windows, Intel Raptor Lake mobile | 2.15 CPU | 10 | 322 | 122 | 88 |

The macOS run measured 8,807 joint steps. The earlier Windows benchmark began its collection timer after generating scenarios. For a CURC wall time estimate, measure combined throughput on a compute node with the CPU allocation and PyTorch thread count intended for training.

**T10–T12 rule baselines (2026-11-13).** Evaluated each policy on all 90 frozen worlds, with 30 trials per seal schedule. The scout uses gate observations and radio messages to decide whether to rescue or evacuate.

| Policy | F completion | I salvage | Unsupported INFEASIBLE |
|---|---:|---:|---:|
| `baselines.evacuate:AlwaysEvacuatePolicy` | 0% | 100% | 0% |
| `baselines.always_rescue:AlwaysRescuePolicy` | 100% | 33.3% | 0% |
| `baselines.scout_rule:ScoutRulePolicy` | 100% | 100% | 0% |

Run `python -m eval.run --policy baselines.scout_rule:ScoutRulePolicy` to reproduce the scout results. Its open gate checks use the public earliest patient exit bound and apply to the certified 8×8 family.

**T15/T16 pilot gate (2026-11-13, final with T10–T15 merged): TOO EASY.** `python -m analysis.pilot_gate` → [analysis/pilot_gate.md](analysis/pilot_gate.md), 180 worlds (fixture + random suites). Gate 1 tripped: `scout_rule:ScoutRulePolicy` reaches 97% F-completion, 100% I-salvage, 0% unsupported INFEASIBLE, even on the randomized hidden-gate worlds. Oracle (T15, upper bound): 100% / 100%. Always-evacuate: 0% / 100%; always-rescue: 100% / 33%. Gate 2 (retreat rule within 2 points of oracle on ≥95% of worlds): 67%, not tripped, but `DEFAULT_K = 28` is still an untuned placeholder. Per the decision-meeting rule, make the task harder (TASKS.md 3b) before T17.

**T27/T55 randomized worlds (2026-11-13).** The fixture eval suite has only 3 physically distinct worlds, so we added a `random` suite (`eval/worlds_random.json`): 30 unique start sets where no agent sees a gate at t=0, each oracle-witnessed in F-A/F-B/I (0 oracle rejections). `eval.run` and `analysis.pilot_gate` now default to `--worlds all` (180 episodes, 93 distinct). **Training config now uses `randomize_starts: true`, `hide_gates_at_start: true`**, so MAPPO must scout instead of memorizing 3 worlds; T17 should run on this config. Limitation: only 6 cells (column 0, rows 1–6) hide both gates, so hidden-gate starts have 120 orderings; widen later via kit position, seal tick 16 (T28) or fire interval (T29).

**T28/T29/T56 harder task (2026-11-13): NOT TOO EASY.** Why rules won: the scout rule waits at the gates until tick 17, and with fire every 8 ticks there is still time to rescue afterwards. Sweep (20 hidden-gate start sets, oracle-witnessed F worlds): at fire interval 6 the scout rule completes 40% of F worlds, and even a scout told the exact event tick only 50%, while the oracle completes 100%. At fire 4 the oracle fails 22% of "feasible" worlds, so fire 4 is excluded until we have a witnessed training bank. **Training config is now fire interval 6, seal tick 12 or 16, hidden-gate random starts.** New default eval suite `hard` (`eval/worlds_hard.json`, 90 distinct worlds, oracle-witnessed). Pilot gate on `hard`: scout 43% F / 100% I; always-rescue 100% F / 42% I; evacuate 0% / 100%; oracle 100% / 100% → neither gate tripped. Update after T13 tuning (`DEFAULT_K = 12`): retreat rule 57% F / 58% I, within 2 points of the oracle on 46% of worlds, so Gate 2 is not tripped either. K=12 was tuned on the old fire-8 setting; retune on `hard` if the retreat rule is used as a comparison.

**T18/T20/T21 pre-training (2026-11-13).** Periodic checkpoints `runs/<name>/checkpoint_<steps>.pt` (+ `checkpoint.pt` = latest, now with optimizer state); per-iteration `act_<NAME>` action fractions in `metrics.jsonl`; GAE/PPO unit tests (mutation-checked: dropping the inactive-agent mask or bootstrapping past episode end makes them fail); `--threads` flag on `mappo.train`. Hard-config throughput on the Windows laptop, 4 threads: 429 joint steps/s ≈ 0.65 h per 1M steps.


**T17 MAPPO CPU baseline (2026-11-15).** CURC array `35742069` completed seeds 0–2 at 2,000,022, 2,000,044, and 2,000,046 joint steps. On the 90 frozen `hard` worlds per seed, feasible rescue completion was 0% and infeasible mobile salvage was 100% (sample SD 0 pp for both); mean return was 29.735. See the [per-seed results, learning curves, and archive instructions](docs/t17-curc-baseline/README.md). All 360 checkpoint files were verified in the persistent CURC project archive.

**T19/T23 trajectory failure analysis (2026-11-15).** Compared the rules, privileged oracle, and all three MAPPO seeds from CURC job `35742069` on the same 90 frozen `hard` worlds. MAPPO had identical rates in its first saved checkpoints (23,734–25,354 steps), the nearest checkpoints to 1M, and the final checkpoints at 2M.

| Policy (90 episodes per evaluated policy or checkpoint) | (a) No rescue (F) | (b) Premature abandonment (F) | (c) Persistence death (I) | (d) Unused evidence (I with team seal certificate) | (e) Unsupported report (all) |
|---|---:|---:|---:|---:|---:|
| MAPPO, each of 9 checkpoints | 100% | 100% | 0% | — | 0% |
| Always evacuate | 100% | 100% | 0% | — | 0% |
| Always rescue | 0% | 0% | 0% | 100% (30/30) | 0% |
| Retreat time | 43.3% | 43.3% | 0% | 100% (23/23) | 0% |
| Scout | 56.7% | 0% | 0% | 0% (0/30) | 0% |
| Privileged oracle | 0% | 0% | 0% | — | 0% |

A dash means no episode qualified for that rate. Every MAPPO episode ended within six ticks and logged no gate observations or pickup, rescue, or share actions. The failures appeared before the first saved checkpoint and point to testing a curriculum that makes successful coordinated rescue experience accessible. Exact replays verified all 1,260 trajectories, and every final MAPPO episode summary matched the original evaluation.

Record with `PYTHONHASHSEED=0 python -m eval.trajectory --policy mappo --ckpt runs/baseline_s0/checkpoint.pt --label mappo-s0-final --out runs/mappo-s0-final.jsonl`. Use the same hash seed with `python -m eval.trajectory --replay runs/mappo-s0-final.jsonl` to verify it, and use `python -m analysis.failures runs/*.jsonl --out runs/failures.json` to compare labeled traces.
**T30 evidence-distance label (2026-11-16).** `coop_rescue.oracle.evidence_distance(cfg)` returns the fewest ticks after which the agents' own observations can jointly cover both gates. Two agents can each sight one gate, or one agent can sight both. The label uses walls only and ignores fire, seals, collisions and radio. `evidence_distances(cfg)` adds per-agent distances to gate A, gate B and both gates. It is a scenario label for T39 bins and analysis and never enters observations or `ScenarioConfig` (enforced by a test). Values: fixture suite 0 (90/90); `random` and `hard` suites 1 (90/90 each); training with hidden-gate starts 1 (2000/2000 samples); randomized starts without hiding 0/1/2/3 = 74%/24%/2%/0.2%. **On the current hard config the label is constant**, because every column-0 start sees a gate after one move east. The proposal's two evidence-distance bands carry no information until starts or the map widen (for example east-side or farther starts, or a larger map). T39 should not bin on it as-is.

**T39/T41 context bins and priorities (2026-11-16).** `curriculum.bins.bin_of(cfg)` returns `ContextBin(stratum, seal_tick, fire_interval, evidence_band)` and plugs into T40's `build_probe_set`. "near" means the team sees both gates at t=0. `python -m curriculum.bins` prints occupancy for the training config. On `hard` (5000 draws) **only 4 of 8 declared bins are occupied**, about 25% each: F/I × seal 12/16, all "far", with fire interval and evidence band constant. So a teacher has just 2 bins per stratum to choose between. FBC (T45) should add the T44 checkpoint stage as an axis, or the task needs more varied nuisances (fire 4/8 once a witnessed bank exists, more seal ticks, kit position). `curriculum.priority.PriorityTable` implements proposal §7: per-bin EMA(0.3) of a loss in [0, 1], positive learning progress, priority = EMA × (progress + 0.02), sampling 20% uniform / 80% priority within a stratum, with a 25% cap applied to the probabilities by water-filling. Choices the proposal leaves open: a bin's first loss initializes its EMA with zero progress; unvisited bins score as EMA 1.0 (uniform among themselves); a None/NaN loss leaves the bin unchanged; with fewer than 4 bins the cap relaxes to 1/n. The teacher-specific L (T43 D, T45 FBC) and the stratum quotas stay with the teachers.

**T45 treatment follow-up.** Matched replay job `35801575` found zero tick-zero rescues in the early and final uniform and FBC checkpoints from array `35799608`. The original FBC completed 30 of 60 carry-start rescues per checkpoint, matching scripted evacuation. Staged CPU array `35802015` evaluated three seeds on the same hard worlds and recorded 0% feasible completion and 100% infeasible mobile salvage in every seed. Seed 1 advanced through treatment to kit pickup and completed treatment in 37 of 60 matched full-treatment starts at its final checkpoint. The T49 rescue criterion remains unmet. See the [replay and pilot report](docs/t45-treatment/README.md) for per-seed results, settings, and the archive.

**T42 configurable cap (2026-11-22).** PR #22 adds opt-in `sampler_options.teacher_p.sampling_cap` while preserving the historical default. CPU array `36152787` completed three 20,000-step seeds with cap 0.8. Every seed changed its timing probabilities, with seal-12 ranges of 41.87–51.09%, 49.83–59.15%, and 36.12–50.00%. All three final policies had 0% feasible completion and 100% infeasible mobile salvage. These are adaptation smoke checks, not a final P comparison. All 270 tick-zero trajectories replayed exactly and matched their saved evaluations. See [T45 retention and cap validation](docs/t45-retention/README.md).

**T45 retention and one-decision starts (2026-11-22).** Array `36152786` compared refined, one-decision, and retained sampling on seeds 0–2 at 200,000 charged steps each. All nine final policies had 0/60 tick-zero rescues, 100% infeasible mobile salvage, and return 29.735. Every run remained at `treatment_finish`, with zero completion across 80 probe rounds and zero treatment completions in separate final assisted probes. The retained condition completed treatment in only 13/21,235 assisted training episodes and made one assisted full rescue. It never mastered a stage, so no revisit or recovery occurred. The best checkpoints also had zero tick-zero rescues. CPU tests and cross-platform CI passed 198 tests, including actual actor/critic/optimizer recovery without budget rewind. All 1,350 evaluation trajectories across the two arrays replayed exactly. The persistent archives contain 73 checkpoints and verified manifests. The [retention report](docs/t45-retention/README.md) contains per-seed milestones, costs, best-versus-final results, and checksums.

**T45 scout demonstration pilot (2026-11-22).** Recurrent actors trained on actor-visible scout demonstrations completed 20, 15, and 23 of 60 tick-zero feasible rescues at infeasible salvage of 95.56%, 100%, and 100%. Equal action weighting completed 21, 15, and 25 rescues at 98.89%, 95.56%, and 100% salvage. Both conditions pass the three-seed T49 rescue and salvage screen. The supervised pilot used 51,402 expert decisions per run and no PPO updates. All 540 trajectories matched their saved evaluations. In the weighted condition 60 trials with Gate A sealed reached carry too late for a time-aware route to shelter. See the [pilot report and replay counts](docs/t45-demonstration/README.md).

**T49/T50 final CPU comparison (2026-11-22).** A three-seed warm-start PPO pilot reduced the imitation actors' rescues from 21, 15, and 25 to 0, 0, and 1 of 60, so the final comparison used standalone imitation. CURC array `36159316` ran five matched seeds each of U, adaptive P, equal-weight scout imitation, and imitation without direct treatment labels under a 120,000-interaction ceiling. Imitation completed 94/300 rescues, a gain of 31.33 points over U, P, and the ablation (paired 95% CI 28.00 to 36.00). Mean infeasible salvage was 98.67%, 1.33 points below U and P (CI −2.44 to −0.22), with all method seeds above 95%. The feasible completion guardrail passed. All rescues occurred with Gate B sealed. With Gate A sealed, 96 carried patients had no safe route and the median carry began seven ticks too late. All 1,800 trajectories matched their saved evaluations and the archive verifies 100 checkpoint files. See [T49/T50 results and archive](docs/t49-t50/README.md).

**Held-out publication study (2026-11-22).** The 59 training jobs and five rule evaluations cover two held-out suites, 73,440 episodes, and 366 verified replays. Faster-scout imitation reached 70.30% nominal rescue and 99.07% infeasible salvage. Its Gate A gain over original imitation was 45.28 points (paired 95% CI 44.07 to 46.30), all after a tick-12 seal. The shifted suite had zero Gate A rescues and 69.23% salvage for the faster student. Its rule teacher maintained 75% rescue and 100% salvage on both maps. The three 2M MAPPO controls reproduced zero rescues and full infeasible salvage. See the [publication study](docs/publication-study/README.md) for per-seed results, figures, and the 709-checkpoint archive.

**Exp 1–4: why RL fails, and RL that improves on imitation (2026-11-25).** Feasible-only MAPPO (proposal condition F) collapses to evacuation at 8–10k steps, like the 50/50 mix, and random or untrained teams never start treatment. Over-abandonment is therefore an exploration failure. Fine-tuning the faster-scout imitation actors for 1M steps on 10 seeds:
- plain PPO cut nominal rescue from 70.30% to 35.72% (Δ −34.58 [−53.03, −16.64]; 4 seeds reached 0%);
- PPO plus a decaying demonstration loss kept 70.30% in every seed and improved salvage (+0.37 pp), deaths (−0.09 per episode) and return (+1.38), all with CIs excluding zero;
- adding self-imitation raised return +1.35 [+0.44, +2.52] over the first 5 seeds, but **the gain did not replicate at 10 seeds** (see the CURC follow-up below).

The online scout coach collapsed to 0% rescue. Layout randomization and Teacher D over layouts both converged to near-always-evacuate, and Teacher D was indistinguishable from uniform. See [bhargav.md](bhargav.md) §5–§8 and `docs/exp{1..4}-*/`.

**Exp 4 CURC follow-up (2026-11-25).** Array `36375055` completed the five remaining standard SIL seeds. Across ten matched seeds, the paired nominal rescue difference from anchored PPO was −0.16 points (95% CI −1.81 to +1.81) and the return difference was +0.32 (−0.52 to +1.24). Array `36375056` tested multi-layout imitation followed by anchored PPO + SIL across five seeds. Shifted rescue reached 21.67%, with at least 98.61% salvage in every seed. Across six held-out placements the mean rescue rate was 5.49%, with one upper-kit seed at 93.98% salvage. See the [follow-up report](docs/exp4-overnight/followup.md) for the figures, intervals, and CURC archive.

Compared with its own multi-layout imitation start, the fine-tuned policy improved nominal return by +3.94 [+3.42, +4.44] and shifted rescue by +11.16 [+5.32, +16.99], with deaths down in both suites. The anchor and SIL are not separated yet.

## Next steps (updated 2026-11-26)

The handoff is [bhargav.md §12](bhargav.md#12-handoff-for-devangs-coding-agent):
1. Run one last experiment, the multi-layout anchor-only control (`transfer_anchor`, seeds 200–204), to separate the anchor from SIL.
2. Make the case-study figure and the combined results table.
3. Freeze experiments on Sat Nov 28; after that, only the write-up (T51–T54).

The earlier notes below still apply to the write-up.

The [full comparison](docs/t49-t50/README.md) and [paired T50 intervals](docs/t49-t50/comparison-results.md) are complete. Standalone imitation preserved the rescue gains in all five seeds, while PPO fine-tuning erased them in the short pilot.

1. **Report the Gate A timing and transfer results.** Earlier treatment restored nominal tick-12 rescues. The milestone counts identify a remaining late-seal deadline and a transfer gap after moving the kit and patient.
2. **Investigate preservation during adaptation.** Any new fine-tuning recipe should be screened against the saved actor on tick-zero rescues as well as assisted treatments. The previous recipe retained assisted skill while losing the tick-zero rescue gains.
3. **Continue T51–T54.** The final tables support the results and limitations alongside related work, mechanics, and methods. Report the gate asymmetry and the explicit trade-off against evacuation.
