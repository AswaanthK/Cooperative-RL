"""Public timing bound and simple reachability helpers.

This is NOT the full certifying planner the proposal asks for (that is a TODO);
it provides the public earliest-patient-exit lower bound used by the cut
certificate, and BFS utilities shared by the env and scripted baselines.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, FrozenSet, Iterable, Optional, Set, Tuple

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


def gate_view_cells(cfg: ScenarioConfig, gate: str) -> FrozenSet[Pos]:
    """Non-wall cells whose local window contains the given gate."""
    from .env import VIEW  # local import: env imports oracle

    h = VIEW // 2
    gr, gc = cfg.gate_map[gate]
    return frozenset(
        (r, c)
        for r in range(max(0, gr - h), min(cfg.size, gr + h + 1))
        for c in range(max(0, gc - h), min(cfg.size, gc + h + 1))
        if (r, c) not in cfg.walls
    )


def _sequential_view_distance(cfg: ScenarioConfig, start: Pos, views: Tuple[FrozenSet[Pos], ...]) -> Optional[int]:
    """Fewest moves for one agent from start to have stood in every view set (any order)."""
    full = (1 << len(views)) - 1

    def seen(p: Pos, mask: int) -> int:
        return mask | sum(1 << i for i, v in enumerate(views) if p in v)

    s0 = (start, seen(start, 0))
    dist = {s0: 0}
    q = deque([s0])
    while q:
        (r, c), mask = q.popleft()
        if mask == full:
            return dist[((r, c), mask)]
        for dr, dc in MOVES:
            n = (r + dr, c + dc)
            if not (0 <= n[0] < cfg.size and 0 <= n[1] < cfg.size) or n in cfg.walls:
                continue
            key = (n, seen(n, mask))
            if key not in dist:
                dist[key] = dist[((r, c), mask)] + 1
                q.append(key)
    return None


def evidence_distances(cfg: ScenarioConfig) -> Dict[str, object]:
    """T30: evaluator-only evidence-distance label and its per-agent breakdown.

    ``team`` is the fewest ticks after which the union of the agents' own
    observations can contain every gate: either two different agents each
    sight one gate (the slower one sets the time) or one agent sights all
    gates on its own, possibly one after another. An agent observes at tick k
    the gates in its window after k moves, so moves equal ticks.

    The label is geometric: it ignores fire, seals, collisions, radio delay,
    and what the gates will show. It reads only public layout and starts, but
    it is a scenario label for curriculum bins and analysis. Never put it in
    actor observations.
    """
    gates = tuple(cfg.gate_map)
    views = {g: gate_view_cells(cfg, g) for g in gates}
    per_agent: Dict[int, Dict[str, Optional[int]]] = {}
    for i, start in enumerate(cfg.agent_starts):
        d = bfs(cfg, [start])
        row: Dict[str, Optional[int]] = {g: min((d[p] for p in views[g] if p in d), default=None) for g in gates}
        row["all"] = _sequential_view_distance(cfg, start, tuple(views[g] for g in gates))
        per_agent[i] = row

    candidates = [r["all"] for r in per_agent.values() if r["all"] is not None]
    if len(gates) == 2:
        a, b = gates
        for i, ri in per_agent.items():
            for j, rj in per_agent.items():
                if i != j and ri[a] is not None and rj[b] is not None:
                    candidates.append(max(ri[a], rj[b]))
    if not candidates:
        raise ValueError(f"no agent can observe every gate in scenario {cfg.name!r}")
    return {"team": min(candidates), "per_agent": per_agent}


def evidence_distance(cfg: ScenarioConfig) -> int:
    """T30: fewest ticks for the team to observe every gate (see evidence_distances)."""
    return int(evidence_distances(cfg)["team"])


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
