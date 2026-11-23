"""Fresh matched placements and a timing bound for rescue after a seal."""

from __future__ import annotations

from itertools import permutations

from analysis.carry_timing import last_safe_start
from baselines.oracle_policy import burn_times
from coop_rescue.env import DELTAS, TREATMENT_TICKS
from coop_rescue.oracle import bfs
from eval.publication_worlds import start_groups, suite_worlds
from eval.rescue_followup import TEST_LAYOUTS, with_layout
from eval.worlds import EvalWorld

REFERENCE_LAYOUTS = {name: TEST_LAYOUTS[name] for name in ("nominal", "shifted", "lower_kit")}
FRESH_LAYOUTS = {
    "upper_kit_far_patient": ((1, 2), (3, 7)),
    "lower_kit_north_patient": ((6, 2), (2, 7)),
    "center_kit_south_patient": ((4, 2), (6, 7)),
}
LAYOUTS = {**REFERENCE_LAYOUTS, **FRESH_LAYOUTS}
EVAL_SEED_OFFSET = 27_000


def confirmation_worlds(layout: str) -> tuple[EvalWorld, ...]:
    worlds = (with_layout(world, layout, LAYOUTS[layout]) for world in suite_worlds(start_groups(), "nominal"))
    return tuple(EvalWorld(world.scenario, world.seed + EVAL_SEED_OFFSET) for world in worlds)


def postseal_carry_bound(cfg, *, staging: tuple | None = None) -> dict:
    """Optimistic approach from the shelter side with the kit ready at the seal.

    Both rescuers can start anywhere permitted, know the open gate immediately,
    and ignore fire on approach. The carry deadline uses the actual fire and
    the carrier's movement cadence. This calculation is evaluator-only.
    """
    gate_cells = cfg.gate_map
    closed = {gate_cells[gate] for gate in cfg.seals}
    side = bfs(cfg, [cfg.shelter], set(gate_cells.values()))
    sources = staging if staging is not None else tuple(side.keys() - {cfg.shelter})
    distance = bfs(cfg, sources, closed | {cfg.shelter})
    row, col = cfg.patient
    adjacent = [(row + dr, col + dc) for dr, dc in DELTAS.values()]
    burns = burn_times(cfg)
    deadlines = {cell: last_safe_start(cfg, burns, cell) for cell in adjacent if cell in distance}
    candidates = []
    for carrier, helper in permutations(deadlines, 2):
        deadline = deadlines[carrier]
        if deadline is not None:
            earliest = cfg.seal_tick + max(distance[carrier], distance[helper]) + TREATMENT_TICKS
            candidates.append((earliest - deadline, earliest, deadline, carrier, helper))
    if not candidates:
        return {"possible_by_bound": False, "first_carry": None, "last_safe_carry": None}
    gap, earliest, deadline, carrier, helper = min(candidates)
    return {"possible_by_bound": gap <= 0, "first_carry": earliest, "last_safe_carry": deadline,
            "ticks_late": gap, "carrier_cell": carrier, "helper_cell": helper}
