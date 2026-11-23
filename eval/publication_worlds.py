"""Freeze the publication study's matched world families and start groups."""

from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
from itertools import combinations, permutations
import json
from random import Random

from baselines.oracle_policy import OraclePolicy
from coop_rescue import AGENT_IDS, ScenarioConfig
from coop_rescue.config import start_cells
from coop_rescue.oracle import earliest_patient_exit_bound
from eval.policy import run_episode
from eval.worlds import EvalWorld

SPLIT_SEED = 20261123
BASE = ScenarioConfig(fire_interval=6)
SHIFTED = replace(BASE, kit=(4, 1), patient=(3, 6))
SEAL_TICKS = (12, 16)
SEALS = {"A": ("A",), "B": ("B",), "both": ("A", "B")}
SUITES = {"training": "train", "validation": "validation", "nominal": "test", "shifted": "test"}
ALL_GROUPS = tuple(combinations(sorted(start_cells(BASE, hide_gates=True)), len(AGENT_IDS)))


def start_groups() -> dict:
    groups = list(ALL_GROUPS)
    Random(SPLIT_SEED).shuffle(groups)
    return json.loads(json.dumps({"train": groups[:10], "validation": groups[10:14], "test": groups[14:]}))


def suite_worlds(groups: dict, suite: str) -> tuple[EvalWorld, ...]:
    split = SUITES[suite]
    base = SHIFTED if suite == "shifted" else BASE
    worlds = []
    for group in groups[split]:
        group = tuple(map(tuple, group))
        group_id = ALL_GROUPS.index(group)
        for assignment, starts in enumerate(permutations(group)):
            commanders = range(len(AGENT_IDS)) if split == "train" else (assignment % len(AGENT_IDS),)
            for timing, seal_tick in enumerate(SEAL_TICKS):
                for commander in commanders:
                    pair_id = f"start-{group_id:02d}-{assignment}-s{seal_tick}-c{commander}"
                    seed = 91_000 + group_id * 36 + assignment * 6 + timing * 3 + commander
                    for label, seals in SEALS.items():
                        scenario = replace(
                            base, name=f"{suite}-{label}", stratum="I" if label == "both" else "F",
                            agent_starts=starts, commander=commander, seal_tick=seal_tick, seals=seals,
                            pair_id=pair_id,
                        )
                        worlds.append(EvalWorld(scenario, seed))
    return tuple(worlds)


def excluded_layouts(groups: dict) -> list:
    """Exclude every agent permutation of each nontraining start group."""
    return [[list(cell) for cell in order]
            for split in ("validation", "test")
            for group in groups[split]
            for order in permutations(group)]


def fingerprint(worlds: tuple[EvalWorld, ...]) -> str:
    payload = []
    for world in worlds:
        scenario = asdict(world.scenario)
        scenario["walls"] = sorted(scenario["walls"])
        payload.append({"scenario": scenario, "seed": world.seed})
    return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def certify_worlds(worlds: tuple[EvalWorld, ...]) -> dict:
    """Verify the cut certificate and replay feasible and salvage witnesses."""
    feasible = 0
    for world in worlds:
        cfg = world.scenario
        if cfg.seal_tick >= earliest_patient_exit_bound(cfg):
            raise ValueError(f"{cfg.pair_id} {cfg.name}: timing fails the cut certificate")
        summary = run_episode(OraclePolicy(), cfg, world.seed).episode_summary()
        if cfg.feasible_by_construction:
            if not summary["full_completion"]:
                raise ValueError(f"{cfg.pair_id} {cfg.name}: oracle rescue witness failed")
            feasible += 1
        elif summary["mobile_safe"] != len(AGENT_IDS):
            raise ValueError(f"{cfg.pair_id} {cfg.name}: oracle salvage witness failed")
    return {"feasible_rescues": feasible, "infeasible_all_mobile_safe": len(worlds) - feasible}
