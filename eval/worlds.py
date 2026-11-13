"""Load the frozen evaluation suite from worlds.json.

Each trial fixes an environment seed and commander. The same trials are
replayed in F-A (A seals), F-B (B seals), and I (both gates seal).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from coop_rescue import ScenarioConfig

DEFAULT_WORLDS_PATH = Path(__file__).with_name("worlds.json")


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
            trial_scenario = replace(scenario, commander=trial["commander"], pair_id=f"eval-{seed}")
            worlds.append(EvalWorld(scenario=trial_scenario, seed=seed))
    return tuple(worlds)
