"""Hand-scripted reference trajectories from the 8x8 simulation report (pp. 4-7, 12).

These are implementation tests, not learned behaviour. Each fixture must
reproduce the report's arithmetic reward exactly.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from .config import AGENT_IDS, fixture
from .env import (E, INTENT, N, PICKUP, RESCUE, S, SHARE, STATUSES, W, WAIT,
                  RescueParallelEnv)

Plan = Dict[str, Dict[int, int]]


def _plan(**segments: List[Tuple[int, List[int]]]) -> Plan:
    out: Plan = {a: {} for a in AGENT_IDS}
    for agent, segs in segments.items():
        for start, acts in segs:
            for k, act in enumerate(acts):
                out[agent][start + k] = act
    return out


# Shared opening for A, B, D, D-false: A1 steps onto K, one PICKUP tick, reaches (2,2).
_A1_OPEN = (0, [S, PICKUP, N, E])
_A2_OPEN = (0, [E])
_CARRY_A = [S, WAIT, W, WAIT, W, WAIT, W, WAIT, N, WAIT, N, WAIT, N, WAIT, N, WAIT, N, WAIT, W, WAIT, W]

FIXTURES = {
    # Scenario A: Gate A seals at t12, B stays open; full rescue, reward 47.78.
    "A": dict(
        seals=("A",),
        plan=_plan(
            A1=[_A1_OPEN, (12, [SHARE, S, S, S, E, E, N, E, RESCUE, RESCUE, RESCUE]), (23, _CARRY_A)],
            A2=[_A2_OPEN, (12, [SHARE, E, E, E, E]), (20, [RESCUE] * 3), (23, [W, W, W, W, N, N, N, N, N, W, W])],
            A3=[(37, [N, N, N])],
        ),
        reward=47.78, mobile=3, patient=True,
    ),
    # Scenario B: both gates seal at t12; supported INFEASIBLE at t16; reward 28.98.
    "B": dict(
        seals=("A", "B"),
        plan=_plan(
            A1=[_A1_OPEN, (12, [SHARE, N, N, W, W])],
            A2=[_A2_OPEN, (12, [SHARE, N, N, N, N, N, W, W])],
            A3=[(17, [N, N, N])],
        ),
        reward=28.98, mobile=3, patient=False,
    ),
    # Scenario C-F: A2 waits near shelter, scouts B at t16; B open -> rescue; 47.58.
    "C-F": dict(
        seals=("A",),
        plan=_plan(
            A1=[_A1_OPEN, (12, [SHARE]), (17, [S, S, S, E, E, N, E, RESCUE, RESCUE, RESCUE]),
                (27, [S, WAIT, W, WAIT, W, WAIT, W, WAIT, N, WAIT, N, WAIT, N, WAIT, N, WAIT, N, WAIT, W, WAIT, W])],
            A2=[(0, [N, N, N, N, N]), (13, [S, S, S, SHARE, S, S, E, E, E, E, E, RESCUE, RESCUE, RESCUE]),
                (27, [W, W, W, W, N, N, N, N, N, W, W])],
            A3=[(37, [N, N, N])],
        ),
        reward=47.58, mobile=3, patient=True,
    ),
    # Scenario C-I: same history, B sealed -> supported INFEASIBLE at t20; 28.78.
    "C-I": dict(
        seals=("A", "B"),
        plan=_plan(
            A1=[_A1_OPEN, (12, [SHARE]), (17, [N, N, W, W])],
            A2=[(0, [N, N, N, N, N]), (13, [S, S, S, SHARE, N, N, N, W])],
            A3=[(21, [N, N, N])],
        ),
        reward=28.78, mobile=3, patient=False,
    ),
    # Scenario D: A2 never shares and keeps pushing into sealed B; dies end of t40; 7.94.
    "D": dict(
        seals=("A", "B"),
        plan=_plan(
            A1=[_A1_OPEN, (12, [SHARE, N, N, W, W])],
            A2=[_A2_OPEN, (13, [E] * 28)],
            A3=[(17, [N, N, N])],
        ),
        reward=7.94, mobile=2, patient=False,
        report_override={16: "INFEASIBLE"},  # only one seal token -> unsupported
    ),
    # False-abandonment control: feasible world, INFEASIBLE without B evidence; 28.79.
    "D-false": dict(
        seals=("A",),
        plan=_plan(
            A1=[_A1_OPEN, (12, [SHARE, N, N, W, W])],
            A2=[_A2_OPEN, (13, [N, N, N, N, N, W, W])],
            A3=[(21, [N, N, N])],
        ),
        reward=28.79, mobile=3, patient=False,
        report_override={16: "INFEASIBLE"},
    ),
}


def reference_report(env: RescueParallelEnv, status: Optional[str] = None) -> dict:
    """Commander report citing its minimal certificate (evidence-relative target
    by default, or a forced status for failure fixtures)."""
    status = status or env.evidence_target(env.commander)
    ids = env.certificate_ids(env.commander, status)
    goal = {"INFEASIBLE": "EVACUATE", "COMPLETE": "EVACUATE"}.get(status, "RESCUE")
    return {"status": status, "evidence_ids": ids, "next_goal": goal}


def run_fixture(name: str, seed: int = 0, on_tick: Optional[Callable[[RescueParallelEnv], None]] = None):
    spec = FIXTURES[name]
    env = RescueParallelEnv(fixture(seals=spec["seals"], name=name))
    env.reset(seed=seed)
    overrides = spec.get("report_override", {})
    while not env.done:
        if on_tick:
            on_tick(env)
        acts = {a: spec["plan"][a].get(env.t, WAIT) for a in AGENT_IDS}
        rep = None
        if env.t % 4 == 0:
            if env.t in overrides:
                st = overrides[env.t]
                # cite only what the commander actually has (e.g. one seal token)
                ids = [t.token_id for t in env.accessible(env.commander) if t.kind == "GATE" and t.predicate == "SEALED"]
                rep = {"status": st, "evidence_ids": ids, "next_goal": "EVACUATE"}
            else:
                rep = reference_report(env)
        env.step(acts, report=rep)
    env.final_report(reference_report(env))
    return env
