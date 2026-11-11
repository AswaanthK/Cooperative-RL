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
- [ ] Baseline experiments
- [ ] Rule-based baseline
- [ ] Failure analysis
- [ ] Own method
- [ ] Write-up

## Next steps
1. **MAPPO baseline runs.** `python -m mappo.train --run-name baseline_s{0,1,2} --seed {0,1,2}` (~1M joint steps ≈ 30 min CPU each). Track `metrics.jsonl`: feasible_completion, infeasible_salvage, mobile_deaths, unsupported_infeasible, diagnosis_recall_I.
2. **Rule-based baseline** (`baselines/`): scout gate, SHARE, then rescue if a gate is open else evacuate; plus a fixed retreat-time rule. Needed for the proposal's pilot gates: if rules already hit ≥95% completion and salvage, the task is too easy and must be made harder.
3. **Failure analysis.** Classify MAPPO failures: (a) never completes the coordinated rescue (pickup, 3-tick joint RESCUE, carry); (b) premature abandonment in F worlds; (c) persistence deaths in I worlds; (d) evidence acquired but not shared/used; (e) unsupported reports. Add trajectory rendering (`env.render_text()`) for case studies. Expect (a) to dominate at first.
4. **Own method.** Pick it based on step 3 (candidates: credit assignment for the joint rescue, a learned communication/pointer head, belief-conditioned fallback, diagnosis-progress curriculum like the proposal's teacher D). Compare vs MAPPO with matched seeds and identical eval worlds.
5. **Open simplifications to revisit:** learned SHARE selection and pointer head (currently rule-based), a full planner oracle for feasibility labels, randomized start positions (`randomize_starts`), harder fire intervals.
