"""Public timing bound and simple reachability helpers.

This is NOT the full certifying planner the proposal asks for (that is a TODO);
it provides the public earliest-patient-exit lower bound used by the cut
certificate, and BFS utilities shared by the env and scripted baselines.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, Optional, Set

from .config import Pos, ScenarioConfig

MOVES = ((-1, 0), (1, 0), (0, 1), (0, -1))


def bfs(cfg: ScenarioConfig, sources: Iterable[Pos], blocked: Optional[Set[Pos]] = None) -> Dict[Pos, int]:
    blocked = set(cfg.walls) | (blocked or set())
    dist: Dict[Pos, int] = {}
    q = deque()
    for s in sources:
        if s not in blocked:
            dist[s] = 0
            q.append(s)
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES:
            n = (r + dr, c + dc)
            if 0 <= n[0] < cfg.size and 0 <= n[1] < cfg.size and n not in blocked and n not in dist:
                dist[n] = dist[(r, c)] + 1
                q.append(n)
    return dist


def earliest_patient_exit_bound(cfg: ScenarioConfig) -> int:
    """Lower bound on the tick at which the patient could first cross a gate.

    Assumes all gates open, ignores fire and the second rescuer. With moves at
    ticks 0..dk-1, pickup at dk, travel to an adjacent cell c, three treatment
    ticks, then carrier moves on alternating ticks, the k-th carry move happens at
    dk + d(kit,c) + 4 + 2(k-1). The patient exits on the move off the gate cell.
    If this bound is <= seal_tick the two-seal cut is not a valid certificate.
    """
    from_kit = bfs(cfg, [cfg.kit])
    dk = min(bfs(cfg, [s]).get(cfg.kit, 10**6) for s in cfg.agent_starts)
    gates = list(cfg.gate_map.values())
    from_gates = bfs(cfg, gates)
    best = 10**6
    pr, pc = cfg.patient
    for dr, dc in MOVES:
        c = (pr + dr, pc + dc)
        if c not in from_kit or c not in from_gates:
            continue
        k = from_gates[c] + 1  # reach a gate cell, then step off it to the far side
        best = min(best, dk + from_kit[c] + 4 + 2 * (k - 1))
    return best
