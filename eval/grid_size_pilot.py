"""Matched 8×8 and 16×16 rescue worlds with a certified two-gate cut."""

from __future__ import annotations

from dataclasses import replace

from coop_rescue.config import Pos
from coop_rescue.oracle import bfs, earliest_patient_exit_bound
from eval.publication_worlds import start_groups, suite_worlds
from eval.worlds import EvalWorld

GRID_SIZES = (8, 16)
SPLITS = {"train": "training", "validation": "validation", "test": "nominal"}
SEED_OFFSET = 32_000


def _translate(cell: Pos, *, south: int = 0, east: int = 0) -> Pos:
    row, col = cell
    return row + 4 + south, col + 4 + east


def grid_worlds(size: int, split: str) -> tuple[EvalWorld, ...]:
    """Keep starts and gates paired, and lengthen the patient-side route."""
    if size not in GRID_SIZES:
        raise ValueError(f"grid size must be one of {GRID_SIZES}")
    worlds = []
    for world in suite_worlds(start_groups(), SPLITS[split]):
        cfg = world.scenario
        if size == 16:
            gates = tuple((gate, _translate(cell)) for gate, cell in cfg.gates)
            barrier_col = gates[0][1][1]
            barrier = {(row, barrier_col) for row in range(size)} - set(dict(gates).values())
            cfg = replace(
                cfg, size=size, walls=frozenset(barrier), gates=gates,
                shelter=_translate(cfg.shelter), kit=_translate(cfg.kit), patient=_translate(cfg.patient, east=4),
                agent_starts=tuple(_translate(cell) for cell in cfg.agent_starts),
                fire_ignition=tuple(_translate(cell, south=2) for cell in cfg.fire_ignition),
            )
        worlds.append(EvalWorld(replace(cfg, name=f"grid{size}-{cfg.name}"), world.seed + SEED_OFFSET))
    return tuple(worlds)


def certify_cut(worlds: tuple[EvalWorld, ...]) -> int:
    """Check disconnection and the optimistic earliest gate-entry decision."""
    entries = []
    for world in worlds:
        cfg = world.scenario
        home = bfs(cfg, [cfg.shelter], set(cfg.gate_map.values()))
        if cfg.patient in home or any(cell not in home for cell in (*cfg.agent_starts, cfg.kit)):
            raise ValueError(f"{cfg.pair_id}: closing both gates must isolate the patient from the team and kit")
        # The carrier moves every other tick. It enters the gate at least two
        # ticks before it can step off on the shelter side in the optimistic plan.
        earliest_entry = earliest_patient_exit_bound(cfg) - 2
        if cfg.seal_tick > earliest_entry:
            raise ValueError(f"{cfg.pair_id}: the patient might enter a gate before both gates seal")
        entries.append(earliest_entry)
    return min(entries)
