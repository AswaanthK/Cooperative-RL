"""Scenario configuration for the 8x8 rescue grid.

Coordinates are (row, col) with (0, 0) in the top-left, matching the report figures.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Collection
from typing import Dict, FrozenSet, Optional, Tuple

import numpy as np

Pos = Tuple[int, int]

AGENT_IDS = ("A1", "A2", "A3")


def _default_walls() -> FrozenSet[Pos]:
    # Column 3 is a wall except for Gate A at (2,3) and Gate B at (5,3).
    return frozenset((r, 3) for r in range(8) if r not in (2, 5))


@dataclass(frozen=True)
class ScenarioConfig:
    name: str = "8x8"
    size: int = 8
    horizon: int = 60
    walls: FrozenSet[Pos] = field(default_factory=_default_walls)
    gates: Tuple[Tuple[str, Pos], ...] = (("A", (2, 3)), ("B", (5, 3)))
    shelter: Pos = (0, 0)
    patient: Pos = (4, 6)
    kit: Pos = (3, 1)
    agent_starts: Tuple[Pos, Pos, Pos] = ((2, 1), (5, 1), (3, 0))
    commander: int = 2  # index into AGENT_IDS; the report fixtures use A3
    # Fire: ignites at fire_start, then spreads every fire_interval ticks.
    fire_ignition: Tuple[Pos, ...] = ((7, 0),)
    fire_start: int = 8
    fire_interval: int = 8
    # The single precommitted event: these gates seal permanently at seal_tick.
    seal_tick: int = 12
    seals: Tuple[str, ...] = ("A",)
    # Evaluator-only metadata (never exposed to the actor).
    stratum: str = "F"
    pair_id: str = "fixture-0"

    @property
    def gate_map(self) -> Dict[str, Pos]:
        return dict(self.gates)

    @property
    def feasible_by_construction(self) -> bool:
        """Complete-schedule label for this certified family.

        Full rescue is impossible exactly when every chamber entrance seals (a
        permanent cut), provided the public timing bound holds. Feasible worlds
        still need a replayed witness plan; see tests/test_reference_trajectories.py.
        """
        return set(self.seals) != set(self.gate_map)


def fixture(seals=("A",), name=None, **overrides) -> ScenarioConfig:
    """The report's shared initial state with a chosen seal set."""
    seals = tuple(seals)
    stratum = "I" if set(seals) == {"A", "B"} else "F"
    return ScenarioConfig(name=name or f"fixture-{''.join(seals)}", seals=seals, stratum=stratum, **overrides)


def sample_training_scenario(
    rng: np.random.Generator,
    p_infeasible: float = 0.5,
    seal_ticks: Tuple[int, ...] = (12,),
    fire_intervals: Tuple[int, ...] = (8,),
    randomize_commander: bool = True,
    randomize_starts: bool = False,
    hide_gates_at_start: bool = False,
    max_tries: int = 100,
    excluded_layouts: Collection[Tuple[Pos, ...]] = (),
    placements: Tuple[Tuple[Pos, Pos], ...] = (),
) -> ScenarioConfig:
    """Draw a matched-pair scenario for the uniform (U-style) training mix.

    Before seal_tick the feasible and infeasible worlds are identical. Only
    scenarios whose public timing bound certifies the cut are returned.
    With randomize_starts and hide_gates_at_start (T27), no agent can see either
    gate at t=0, so gate states must be scouted. Both default off.
    With placements, (kit, patient) is drawn uniformly from the given pairs
    (layout randomization; default off, i.e. the fixed public kit and patient).
    The timing certificate below is checked for every placement.
    """
    from .oracle import earliest_patient_exit_bound  # local import avoids a cycle

    base = ScenarioConfig()
    for _ in range(max_tries):
        if placements:
            kit, patient = placements[int(rng.integers(len(placements)))]
            base = replace(ScenarioConfig(), kit=tuple(kit), patient=tuple(patient))
        first = rng.choice(["A", "B"])
        infeasible = rng.random() < p_infeasible
        seals = ("A", "B") if infeasible else (str(first),)
        starts = base.agent_starts
        if randomize_starts:
            starts = sample_starts(rng, base, hide_gates=hide_gates_at_start)
        if starts in excluded_layouts:
            continue
        cfg = replace(
            base,
            name="train",
            seals=seals,
            stratum="I" if infeasible else "F",
            seal_tick=int(rng.choice(seal_ticks)),
            fire_interval=int(rng.choice(fire_intervals)),
            commander=int(rng.integers(3)) if randomize_commander else base.commander,
            agent_starts=starts,
            pair_id=f"pair-{rng.integers(1 << 30):08x}",
        )
        if earliest_patient_exit_bound(cfg) > cfg.seal_tick:
            return cfg
    raise RuntimeError("could not sample a certifiable scenario; check seal_ticks")


def gates_visible_from(cfg: ScenarioConfig, pos: Pos) -> bool:
    """True if any gate lies in the agent's 5x5 local window at pos."""
    from .env import VIEW  # local import: env imports config

    h = VIEW // 2
    return any(abs(pos[0] - g[0]) <= h and abs(pos[1] - g[1]) <= h for _, g in cfg.gates)


def start_cells(cfg: ScenarioConfig, hide_gates: bool = False) -> list:
    """Legal west-side start cells (not wall, shelter, or ignition); with
    hide_gates, only cells from which no gate is visible."""
    return [
        (r, c)
        for r in range(cfg.size)
        for c in range(cfg.size)
        if c < 3 and (r, c) not in cfg.walls and (r, c) != cfg.shelter and (r, c) not in cfg.fire_ignition
        and not (hide_gates and gates_visible_from(cfg, (r, c)))
    ]


def sample_starts(rng: np.random.Generator, cfg: ScenarioConfig, hide_gates: bool = False) -> Tuple[Pos, Pos, Pos]:
    """Three distinct start cells in random order (agent identities matter)."""
    west = start_cells(cfg, hide_gates)
    idx = rng.choice(len(west), size=3, replace=False)
    return tuple(west[i] for i in idx)  # type: ignore[return-value]
