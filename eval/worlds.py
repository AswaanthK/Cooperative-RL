"""Load a frozen evaluation suite.

Each trial fixes an environment seed and commander, and may fix its own
`agent_starts` (T55). The same trials are replayed in F-A (A seals), F-B
(B seals), and I (both gates seal), so worlds stay matched across strata.

Suites:
  fixture  worlds.json         the report's fixed start positions (T07)
  random   worlds_random.json  randomized hidden-gate starts, oracle-checked (T55)
  hard     worlds_hard.json    as random, plus fire every 6 ticks and seal tick 12 or
                               16 per trial (T56). Matches training; the default.
  all      all three
Regenerate random/hard with `python -m eval.make_random_worlds --suite <name>`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from coop_rescue import ScenarioConfig

DEFAULT_WORLDS_PATH = Path(__file__).with_name("worlds.json")
RANDOM_WORLDS_PATH = Path(__file__).with_name("worlds_random.json")
HARD_WORLDS_PATH = Path(__file__).with_name("worlds_hard.json")
SUITES = {"fixture": (DEFAULT_WORLDS_PATH,), "random": (RANDOM_WORLDS_PATH,), "hard": (HARD_WORLDS_PATH,),
          "all": (DEFAULT_WORLDS_PATH, RANDOM_WORLDS_PATH, HARD_WORLDS_PATH)}
TRIAL_OVERRIDES = ("seal_tick", "fire_interval")  # optional per-trial scalar fields


@dataclass(frozen=True)
class EvalWorld:
    scenario: ScenarioConfig
    seed: int


def load_worlds(path: str | Path = DEFAULT_WORLDS_PATH) -> tuple[EvalWorld, ...]:
    """Expand the saved scenarios and trials in file order."""
    with Path(path).open(encoding="utf-8") as stream:
        manifest = json.load(stream)

    config = manifest["base_scenario"]
    config["walls"] = frozenset(tuple(pos) for pos in config["walls"])
    config["gates"] = tuple((name, tuple(pos)) for name, pos in config["gates"])
    for field in ("shelter", "patient", "kit"):
        config[field] = tuple(config[field])
    for field in ("agent_starts", "fire_ignition"):
        config[field] = tuple(tuple(pos) for pos in config[field])
    base = ScenarioConfig(**config)

    worlds = []
    for entry in manifest["scenarios"]:
        scenario = replace(base, name=entry["name"], seals=tuple(entry["seals"]), stratum=entry["stratum"])
        for trial in manifest["trials"]:
            seed = trial["seed"]
            extra = {}
            if "agent_starts" in trial:
                extra["agent_starts"] = tuple(tuple(pos) for pos in trial["agent_starts"])
            extra.update({k: trial[k] for k in TRIAL_OVERRIDES if k in trial})
            trial_scenario = replace(scenario, commander=trial["commander"], pair_id=f"eval-{seed}", **extra)
            worlds.append(EvalWorld(scenario=trial_scenario, seed=seed))
    return tuple(worlds)


def load_suite(suite: str = "hard") -> tuple[EvalWorld, ...]:
    """Load a named suite (see module docstring)."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choose from {sorted(SUITES)}")
    return tuple(w for path in SUITES[suite] for w in load_worlds(path))
