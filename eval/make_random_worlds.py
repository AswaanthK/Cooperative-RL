"""T55/T56: generate the randomized frozen evaluation suites.

  random  eval/worlds_random.json  fire every 8 ticks, seal tick 12 (T55)
  hard    eval/worlds_hard.json    fire every 6 ticks, seal tick 12 or 16 per trial (T56):
                                   waiting for gate evidence is too slow here, so the
                                   rule baselines stop solving the task

Each trial gets its own agent start cells, sampled with the T27 option
(randomized starts, no gate visible from any start), and a fixed env seed and
commander (rotating). A trial is kept only if it passes every check in all
three matched worlds:

  - public timing bound > seal tick (the two-seal cut is a valid certificate)
  - F-A and F-B: the privileged oracle (T15) completes the full rescue
    (feasible witness, cf. T32)
  - I: the oracle shelters all three mobile agents (mobile-salvage witness, cf. T31)

Start triples are unique across trials. The output stores explicit coordinates,
so the suite never changes unless this script is rerun with different options.

  python -m eval.make_random_worlds --suite random   # rewrites eval/worlds_random.json
  python -m eval.make_random_worlds --suite hard     # rewrites eval/worlds_hard.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from baselines.oracle_policy import OraclePolicy
from coop_rescue import ScenarioConfig
from coop_rescue.config import sample_starts, start_cells
from coop_rescue.oracle import earliest_patient_exit_bound
from eval.policy import run_episode
from eval.worlds import DEFAULT_WORLDS_PATH, HARD_WORLDS_PATH, RANDOM_WORLDS_PATH

PRESETS = {
    "random": dict(prefix="R", fire_interval=8, seal_ticks=(12,), generator_seed=2026,
                   first_env_seed=22345, out=RANDOM_WORLDS_PATH, task="T55"),
    "hard": dict(prefix="H", fire_interval=6, seal_ticks=(12, 16), generator_seed=2027,
                 first_env_seed=32345, out=HARD_WORLDS_PATH, task="T56"),
}


def scenarios_for(prefix: str) -> list:
    return [
        {"name": f"{prefix}-F-A", "stratum": "F", "seals": ["A"]},
        {"name": f"{prefix}-F-B", "stratum": "F", "seals": ["B"]},
        {"name": f"{prefix}-I", "stratum": "I", "seals": ["A", "B"]},
    ]


SCENARIOS = scenarios_for("R")


def base_scenario_from_fixture() -> dict:
    """Reuse the T07 base scenario so both suites share map, kit, fire and seal tick."""
    return json.loads(Path(DEFAULT_WORLDS_PATH).read_text(encoding="utf-8"))["base_scenario"]


def check_trial(base: ScenarioConfig, starts, seed: int, commander: int, scenarios=SCENARIOS,
                seal_tick: int | None = None) -> str | None:
    """Return None if the trial passes every witness check, else the reason."""
    for entry in scenarios:
        cfg = replace(base, name=entry["name"], seals=tuple(entry["seals"]), stratum=entry["stratum"],
                      agent_starts=starts, commander=commander,
                      seal_tick=base.seal_tick if seal_tick is None else seal_tick)
        if earliest_patient_exit_bound(cfg) <= cfg.seal_tick:
            return "timing bound"
        s = run_episode(OraclePolicy(), cfg, seed).episode_summary()
        if entry["stratum"] == "F" and not s["full_completion"]:
            return f"no feasible witness in {entry['name']}"
        if entry["stratum"] == "I" and s["mobile_safe"] < 3:
            return "no mobile-salvage witness"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=sorted(PRESETS), default="random")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--out", default=None, help="override the preset's output path")
    args = ap.parse_args(argv)
    preset = PRESETS[args.suite]
    out = args.out or str(preset["out"])
    scenarios = scenarios_for(preset["prefix"])
    seal_ticks = preset["seal_ticks"]

    base_json = base_scenario_from_fixture()
    base_json["fire_interval"] = preset["fire_interval"]
    cfg_kwargs = dict(base_json)
    cfg_kwargs["walls"] = frozenset(tuple(p) for p in cfg_kwargs["walls"])
    cfg_kwargs["gates"] = tuple((n, tuple(p)) for n, p in cfg_kwargs["gates"])
    for f in ("shelter", "patient", "kit"):
        cfg_kwargs[f] = tuple(cfg_kwargs[f])
    for f in ("agent_starts", "fire_ignition"):
        cfg_kwargs[f] = tuple(tuple(p) for p in cfg_kwargs[f])
    base = ScenarioConfig(**cfg_kwargs)

    n_cells = len(start_cells(base, hide_gates=True))
    max_unique = n_cells * (n_cells - 1) * (n_cells - 2)
    if args.trials > max_unique:
        raise SystemExit(f"only {max_unique} distinct hidden-gate start triples exist")

    rng = np.random.default_rng(preset["generator_seed"])
    trials, seen, rejected = [], set(), {}
    attempts = 0
    while len(trials) < args.trials:
        attempts += 1
        if attempts > 100 * args.trials:
            raise SystemExit(f"too many rejections: {rejected}")
        starts = sample_starts(rng, base, hide_gates=True)
        if starts in seen:
            rejected["duplicate"] = rejected.get("duplicate", 0) + 1
            continue
        k = len(trials)
        seed, commander = preset["first_env_seed"] + k, k % 3
        seal_tick = seal_ticks[k % len(seal_ticks)]  # balanced across trials
        reason = check_trial(base, starts, seed, commander, scenarios, seal_tick)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        seen.add(starts)
        trial = {"seed": seed, "commander": commander, "agent_starts": [list(p) for p in starts]}
        if len(seal_ticks) > 1:
            trial["seal_tick"] = seal_tick
        trials.append(trial)

    manifest = {
        "description": f"{preset['task']} randomized evaluation suite ({args.suite}): per-trial hidden-gate "
                       f"starts (T27), fire every {preset['fire_interval']} ticks, seal tick {list(seal_ticks)}, "
                       f"oracle-witnessed. Generated by `python -m eval.make_random_worlds --suite {args.suite}`; "
                       "do not edit by hand.",
        "generator": {"generator_seed": preset["generator_seed"], "attempts": attempts, "rejected": rejected,
                      "hidden_gate_start_cells": [list(p) for p in start_cells(base, hide_gates=True)]},
        "base_scenario": base_json,
        "scenarios": scenarios,
        "trials": trials,
    }
    # One trial per line keeps diffs readable.
    text = json.dumps(manifest, indent=2)
    Path(out).write_text(text + "\n", encoding="utf-8")
    print(f"wrote {len(trials)} trials x {len(scenarios)} scenarios to {out} "
          f"({attempts} attempts, rejected: {rejected or 'none'})")


if __name__ == "__main__":
    main()
