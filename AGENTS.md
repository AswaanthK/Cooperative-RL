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
- [x] Simulator + report audit + 22 tests (all six report fixtures reproduce exactly)
- [x] Recurrent MAPPO baseline (`mappo/`), eval script, smoke-tested for 3 iterations (no real runs yet)
- [ ] Track 1: rule baseline + eval harness + pilot-gate verdict
- [ ] Track 2: MAPPO baseline runs (3 seeds) + failure analysis
- [ ] Track 3: env hardening options + sampler interface
- [ ] Phase 0 decision meeting (task difficulty, dominant failure, method choice)
- [ ] Own method
- [ ] Write-up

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

## Next steps (detail)
1. **MAPPO baseline runs.** `python -m mappo.train --run-name baseline_s{0,1,2} --seed {0,1,2}`. Note: the config's 2000 iters × 32 episodes × ≤60 ticks is ~2–4M joint steps, not 1M; measure throughput first. Track `metrics.jsonl`: feasible_completion, infeasible_salvage, mobile_deaths, unsupported_infeasible, diagnosis_recall_I.
2. **Rule-based baseline** (`baselines/`): scout gate, SHARE, then rescue if a gate is open else evacuate; plus a fixed retreat-time rule. Needed for the proposal's pilot gates: if rules already hit ≥95% completion and salvage, the task is too easy and must be made harder.
3. **Failure analysis.** Classify MAPPO failures: (a) never completes the coordinated rescue (pickup, 3-tick joint RESCUE, carry); (b) premature abandonment in F worlds; (c) persistence deaths in I worlds; (d) evidence acquired but not shared/used; (e) unsupported reports. Add trajectory rendering (`env.render_text()`) for case studies. Expect (a) to dominate at first.
4. **Own method.** Pick it based on step 3 (candidates: credit assignment for the joint rescue, a learned communication/pointer head, belief-conditioned fallback, diagnosis-progress curriculum like the proposal's teacher D). Compare vs MAPPO with matched seeds and identical eval worlds.
5. **Open simplifications to revisit:** learned SHARE selection and pointer head (currently rule-based), a full planner oracle for feasibility labels, randomized start positions (`randomize_starts`), harder fire intervals.
