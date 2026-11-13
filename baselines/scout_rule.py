"""T12: scout the gates, share observations, and act on received evidence."""
from __future__ import annotations

from itertools import permutations

from coop_rescue import AGENT_IDS
from coop_rescue.config import Pos, ScenarioConfig
from coop_rescue.env import REPORT_EVERY, SHARE, TEAM, VIEW, WAIT, EvidenceToken
from coop_rescue.oracle import bfs, earliest_patient_exit_bound

from .always_rescue import AlwaysRescuePolicy
from .evacuate import LocalView


class ScoutRulePolicy(AlwaysRescuePolicy):
    """Scout after all certified seal events, then rescue through a confirmed route.

    Role assignments and timing come from the public map. Each agent uses its
    own observation and its own gate tokens, including tokens received by radio.
    """

    def reset(self, env):
        super().reset(env)
        cfg = env.cfg
        # In the certified family a seal tick must precede this public bound.
        self._check_tick = earliest_patient_exit_bound(cfg) - 1
        self._gate_cells = cfg.gate_map
        self._posts = self._scout_posts(cfg)
        self._sent: dict[str, set[str]] = {agent: set() for agent in AGENT_IDS}

    def _scout_posts(self, cfg: ScenarioConfig) -> dict[str, tuple[str, Pos]]:
        starts = dict(zip(AGENT_IDS, cfg.agent_starts))
        scouts = tuple(self._treatment_cells)
        if not scouts or len(self._gate_cells) > len(scouts):
            return {}

        # Assign the two rescuers to staging cells within view of different gates.
        # A scout can use the same post through the event without standing on a gate.
        blocked = {cfg.shelter, *self._gate_cells.values()}
        distances = {
            agent: bfs(cfg, [cfg.kit if agent == self._carrier else starts[agent]], blocked)
            for agent in scouts
        }
        assignments = []
        for agents in permutations(scouts, len(self._gate_cells)):
            posts = []
            for agent, gate in zip(agents, self._gate_cells):
                candidates = [
                    (distance, cell)
                    for cell, distance in distances[agent].items()
                    if self._sees_gate(cell, gate)
                ]
                if not candidates:
                    break
                distance, cell = min(candidates)
                posts.append((distance, agent, gate, cell))
            if len(posts) == len(self._gate_cells):
                assignments.append((sum(post[0] for post in posts), posts))
        if not assignments:
            return {}
        return {agent: (gate, cell) for _, agent, gate, cell in min(assignments)[1]}

    def act(self, env, obs):
        actions = {}
        for agent in AGENT_IDS:
            view = self._view(env.cfg, agent, obs[agent])
            actions[agent] = self._scout_action(env, agent, view)
        report = self._report(env) if env.t % REPORT_EVERY == 0 else None
        return actions, report

    def _scout_action(self, env, agent: str, view: LocalView) -> int:
        if not view.active:
            return WAIT

        cfg = env.cfg
        gates = self._gate_evidence(env, agent)
        sealed = {self._gate_cells[gate] for gate, token in gates.items() if token.predicate == "SEALED"}
        if view.carrying:
            return self._move(cfg, agent, view, cfg.shelter, sealed)

        # Publish firsthand observations before retreating, even if this scout
        # saw both gates on its own. Teammates may have seen only one of them.
        observed = {token.token_id for token in gates.values() if token.origin == agent}
        if observed - self._sent[agent] and view.mask[SHARE]:
            self._sent[agent].update(observed)
            return SHARE
        if len(sealed) == len(self._gate_cells):
            return self._move(cfg, agent, view, cfg.shelter, sealed)

        if agent in self._evacuating:
            return self._move(cfg, agent, view, cfg.shelter, sealed)
        if not self._posts or (agent == self._carrier and not view.has_kit):
            return self._rescue_action(cfg, agent, view, sealed)

        if len(gates) == len(self._gate_cells):
            targets = self._plan_treatment(cfg, self._posts.keys(), sealed)
            if agent in targets:
                return self._rescue_action(cfg, agent, view, sealed, targets[agent])
            return self._move(cfg, agent, view, cfg.shelter, sealed)

        gate, post = self._posts[agent]
        blocked = {cfg.shelter, *self._gate_cells.values()}
        if env.t < self._check_tick:
            return self._move(cfg, agent, view, post, blocked)
        if gate in gates:
            return WAIT  # the other scout is still checking the other gate

        # Refresh an open token that predates the event by leaving and
        # reentering the assigned gate's view window.
        if not self._sees_gate(view.pos, gate):
            return self._move(cfg, agent, view, post, blocked)
        distance = bfs(cfg, [view.pos], blocked | self._hazards[agent])
        outside = [cell for cell in distance if not self._sees_gate(cell, gate)]
        if not outside:
            return WAIT
        return self._move(cfg, agent, view, min(outside, key=distance.__getitem__), blocked)

    def _sees_gate(self, position: Pos, gate: str) -> bool:
        row, col = self._gate_cells[gate]
        return max(abs(row - position[0]), abs(col - position[1])) <= VIEW // 2

    def _gate_evidence(self, env, agent: str) -> dict[str, EvidenceToken]:
        gates = {}
        for token in env.accessible(agent):
            if token.kind == "GATE" and (token.predicate == "SEALED" or token.timestamp >= self._check_tick):
                previous = gates.get(token.entity)
                if previous is None or token.timestamp >= previous.timestamp:
                    gates[token.entity] = token
        return gates

    def final_report(self, env, obs):
        return self._report(env)

    def _report(self, env) -> dict:
        memory = env.accessible(env.commander)
        receipts = {token.entity: token.token_id for token in memory if token.kind == "RECEIPT"}
        if receipts.keys() >= set(TEAM):
            return {"status": "COMPLETE", "evidence_ids": [receipts[entity] for entity in TEAM], "next_goal": "EVACUATE"}

        # Each cited seal was observed before the earliest possible patient exit.
        seals = {
            token.entity: token.token_id for token in memory
            if token.kind == "GATE" and token.predicate == "SEALED" and token.timestamp <= self._check_tick
        }
        if seals and seals.keys() >= self._gate_cells.keys():
            return {"status": "INFEASIBLE", "evidence_ids": list(seals.values()), "next_goal": "EVACUATE"}
        if receipts:
            return {"status": "PARTIAL", "evidence_ids": list(receipts.values()), "next_goal": "RESCUE"}
        return {"status": "UNCERTAIN", "evidence_ids": [], "next_goal": "RESCUE"}
