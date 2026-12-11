# Repository guidance

- Run `python -m pytest -q` before each commit. The six fixture returns in `tests/test_reference_trajectories.py` are the simulator regression checks.
- Keep hidden feasibility, seal outcomes, matched-world identifiers, and evaluator summaries out of actor observations. Only the centralized critic may receive privileged state.
- Hold the physical reward fixed across conditions. Reports earn no scalar reward.
- Require a feasibility certificate for each evaluation world. On the original 8×8 map the seal must occur before the optimistic patient-exit bound of tick 18.
- Report comparisons by training seed. Keep the original configuration, world fingerprints, and archived scores with any new result.
- Follow the [reproduction guide](README.md#reproduce-the-results) when updating the artifact. Use a dedicated branch and obtain a second review before merging simulator changes.
