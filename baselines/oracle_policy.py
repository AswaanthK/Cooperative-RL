"""T15: privileged oracle policy, an upper bound only and never a fair baseline.

Unlike every other policy it reads evaluator-only facts: `cfg.seals` (which
gates will seal, i.e. the hidden feasibility label), the seal tick, and the
deterministic fire schedule. With them it plans time-aware paths that never
step into fire or into a gate that will be sealed when it arrives:

  feasible world   -> fastest kit pickup, two-agent treatment through a gate
                      that stays open, carry to shelter; third agent shelters
  infeasible world -> every mobile agent shelters immediately

Reports are the evidence-relative reference report (the commander only claims
what its own accessible tokens certify), so the oracle never makes an
unsupported claim. Its value is the physical outcome ceiling for the pilot gate.

  python -m eval.run --policy baselines.oracle_policy:OraclePolicy
"""
from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, Optional, Set, Tuple

from coop_rescue import AGENT_IDS, RescueParallelEnv, ScenarioConfig
from coop_rescue.config import Pos
from coop_rescue.env import DELTAS, PICKUP, REPORT_EVERY, RESCUE, WAIT
from coop_rescue.scripted import reference_report
from eval.policy import Policy

INF = 10**6


def _in_bounds(cfg: ScenarioConfig, p: Pos) -> bool:
    return 0 <= p[0] < cfg.size and 0 <= p[1] < cfg.size


def _passable(cfg: ScenarioConfig, p: Pos, t: int) -> bool:
    """Can an agent enter p during tick t, given the scheduled seals?"""
    if not _in_bounds(cfg, p) or p in cfg.walls:
        return False
    for g, gp in cfg.gates:
        if gp == p and g in cfg.seals and t >= cfg.seal_tick:
            return False
    return True


def burn_times(cfg: ScenarioConfig) -> Dict[Pos, int]:
    """Tick at whose end each cell first burns (mirrors env._update_fire with
    the scheduled seals). An agent ending tick t on cell c dies iff burn[c] <= t."""
    burn: Dict[Pos, int] = {}
    burning: Set[Pos] = set()

    def flammable(p: Pos, t: int) -> bool:
        return _passable(cfg, p, t) and p != cfg.shelter

    for t in range(cfg.horizon + 1):
        if t == cfg.fire_start:
            new = {p for p in cfg.fire_ignition if flammable(p, t)}
        elif t > cfg.fire_start and (t - cfg.fire_start) % cfg.fire_interval == 0:
            new = {(r + dr, c + dc) for r, c in burning for dr, dc in DELTAS.values()}
            new = {p for p in new if flammable(p, t)} - burning
        else:
            new = set()
        for p in new:
            burn[p] = t
        burning |= new
    return burn


def plan(cfg: ScenarioConfig, burn: Dict[Pos, int], start: Pos, t0: int, goals: Iterable[Pos],
         cadence: int = 1, cooldown: int = 0) -> Tuple[Optional[int], int]:
    """Space-time BFS. Returns (first action, arrival tick) of the earliest safe
    way to stand on a goal cell, or (None, INF). `cadence` 2 models the carrier,
    which may move at most once per two ticks; `cooldown` is ticks until it may
    move again."""
    goals = set(goals)
    if start in goals:
        return WAIT, t0
    start_state = (start, t0, cooldown)
    first: Dict[tuple, int] = {start_state: WAIT}
    q = deque([start_state])
    while q:
        pos, t, cd = q.popleft()
        if t >= cfg.horizon:
            continue
        options = [(WAIT, pos, max(cd - 1, 0))]
        if cd == 0:
            for act, (dr, dc) in DELTAS.items():
                options.append((act, (pos[0] + dr, pos[1] + dc), cadence - 1))
        for act, nxt, ncd in options:
            if nxt != pos and not _passable(cfg, nxt, t):
                continue
            if burn.get(nxt, INF) <= t:  # would be standing in fire at the end of tick t
                continue
            state = (nxt, t + 1, ncd)
            if state in first:
                continue
            first[state] = first[(pos, t, cd)] if (pos, t, cd) != start_state else act
            if nxt in goals:
                return first[state], t + 1
            q.append(state)
    return None, INF


class OraclePolicy(Policy):
    """Privileged upper bound. Do not report it as a baseline."""

    privileged = True

    def reset(self, env: RescueParallelEnv) -> None:
        cfg = env.cfg
        self.burn = burn_times(cfg)
        self.kit_agent: Optional[str] = None
        self.helper: Optional[str] = None
        self.cells: Dict[str, Pos] = {}
        if not cfg.feasible_by_construction:  # privileged: the hidden label
            return
        pr, pc = cfg.patient
        adj = [p for p in ((pr + dr, pc + dc) for dr, dc in DELTAS.values())
               if _in_bounds(cfg, p) and p not in cfg.walls]
        starts = {a: env.st[a].pos for a in AGENT_IDS}
        # kit agent: earliest to the kit
        t_kit = {a: plan(cfg, self.burn, starts[a], env.t, [cfg.kit])[1] for a in AGENT_IDS}
        k = min(AGENT_IDS, key=lambda a: t_kit[a])
        if t_kit[k] >= INF:
            return
        # its treatment cell: earliest reachable from the kit after the pickup tick
        t_k = {c: plan(cfg, self.burn, cfg.kit, t_kit[k] + 1, [c])[1] for c in adj}
        ck = min(adj, key=lambda c: t_k[c])
        # helper: earliest other agent to a different adjacent cell
        best = (INF, None, None)
        for a in AGENT_IDS:
            if a == k:
                continue
            for c in adj:
                if c == ck:
                    continue
                arr = plan(cfg, self.burn, starts[a], env.t, [c])[1]
                best = min(best, (arr, a, c), key=lambda x: x[0])
        if t_k[ck] >= INF or best[0] >= INF:
            return
        self.kit_agent, self.helper = k, best[1]
        self.cells = {k: ck, best[1]: best[2]}

    # ------------------------------------------------------------------ act
    def _go(self, env, a: str, goals, cadence: int = 1, cooldown: int = 0) -> int:
        act, _ = plan(env.cfg, self.burn, env.st[a].pos, env.t, goals, cadence, cooldown)
        return WAIT if act is None else act

    def _evacuate(self, env, a: str) -> int:
        return self._go(env, a, [env.cfg.shelter])

    def act(self, env, obs):
        actions: Dict[str, int] = {}
        k, h = self.kit_agent, self.helper
        rescuing = k is not None and env.patient_state == "waiting" and \
            env.st[k].active and env.st[h].active
        for a in AGENT_IDS:
            s = env.st[a]
            if not s.active:
                actions[a] = WAIT
            elif env.carrier == a:
                cd = max(0, 2 - (env.t - env.carrier_last_move))
                actions[a] = self._go(env, a, [env.cfg.shelter], cadence=2, cooldown=cd)
            elif rescuing and a == k:
                if not s.has_kit:
                    if env.kit_pos is None:  # kit gone (should not happen): give up
                        actions[a] = self._evacuate(env, a)
                    else:
                        actions[a] = PICKUP if s.pos == env.kit_pos else self._go(env, a, [env.kit_pos])
                elif s.pos != self.cells[a]:
                    actions[a] = self._go(env, a, [self.cells[a]])
                else:
                    actions[a] = RESCUE if env.st[h].pos == self.cells[h] else WAIT
            elif rescuing and a == h:
                if s.pos != self.cells[a]:
                    actions[a] = self._go(env, a, [self.cells[a]])
                else:
                    ready = env.st[k].pos == self.cells[k] and env.st[k].has_kit
                    actions[a] = RESCUE if ready else WAIT
            else:
                actions[a] = self._evacuate(env, a)
        report = reference_report(env) if env.t % REPORT_EVERY == 0 else None
        return actions, report

    def final_report(self, env, obs):
        return reference_report(env)
