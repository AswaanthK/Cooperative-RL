"""T11: attempt the same rescue in every world using the public blueprint."""
from __future__ import annotations

from collections.abc import Collection

from coop_rescue import AGENT_IDS, ScenarioConfig
from coop_rescue.config import Pos
from coop_rescue.env import DELTAS, PICKUP, RESCUE, WAIT
from coop_rescue.oracle import bfs
from eval.policy import Policy

from .evacuate import LocalView, move_toward


class AlwaysRescuePolicy(Policy):
    """Assign two agents distinct treatment cells and evacuate the third."""

    def reset(self, env):
        cfg = env.cfg
        starts = dict(zip(AGENT_IDS, cfg.agent_starts))
        from_kit = bfs(cfg, [cfg.kit], {cfg.shelter})
        self._carrier = min(AGENT_IDS, key=lambda agent: from_kit.get(starts[agent], float("inf")))
        self._treatment_cells = self._plan_treatment(cfg, AGENT_IDS)
        self._evacuating = set(AGENT_IDS) - self._treatment_cells.keys()
        self._hazards: dict[str, set[Pos]] = {agent: set() for agent in AGENT_IDS}

    def _plan_treatment(
        self, cfg: ScenarioConfig, rescuers: Collection[str], closed_gates: Collection[Pos] = (),
    ) -> dict[str, Pos]:
        starts = dict(zip(AGENT_IDS, cfg.agent_starts))
        blocked = {cfg.shelter, *closed_gates}
        from_kit = bfs(cfg, [cfg.kit], blocked)
        to_shelter = bfs(cfg, [cfg.shelter], set(closed_gates))
        if starts[self._carrier] not in from_kit:
            return {}
        row, col = cfg.patient
        adjacent = [(row + dr, col + dc) for dr, dc in DELTAS.values()]
        targets = [cell for cell in adjacent if cell in from_kit and cell in to_shelter]
        if len(targets) < 2:
            return {}

        carrier_cell = min(targets, key=lambda cell: from_kit[cell] + 2 * to_shelter[cell])
        helpers = []
        for cell in targets:
            if cell == carrier_cell:
                continue
            distance = bfs(cfg, [cell], blocked)
            for agent in rescuers:
                if agent != self._carrier and starts[agent] in distance:
                    helpers.append((distance[starts[agent]], agent, cell))
        if not helpers:
            return {}
        _, helper, helper_cell = min(helpers)
        return {self._carrier: carrier_cell, helper: helper_cell}

    def act(self, env, obs):
        return {
            agent: self._rescue_action(env.cfg, agent, self._view(env.cfg, agent, obs[agent]))
            for agent in AGENT_IDS
        }, None

    def _view(self, cfg: ScenarioConfig, agent: str, observation: dict) -> LocalView:
        view = LocalView(cfg, observation)
        # Fire and sealed gates persist. Retain hazards this agent has seen.
        self._hazards[agent].update(view.hazards)
        return view

    def _move(
        self, cfg: ScenarioConfig, agent: str, view: LocalView, goal: Pos,
        blocked: Collection[Pos] = (),
    ) -> int:
        return move_toward(cfg, view, goal, self._hazards[agent].union(blocked))

    def _rescue_action(
        self, cfg: ScenarioConfig, agent: str, view: LocalView,
        closed_gates: Collection[Pos] = (),
        treatment_cell: Pos | None = None,
    ) -> int:
        if not view.active:
            return WAIT
        if agent in self._evacuating or view.carrying:
            return self._move(cfg, agent, view, cfg.shelter, closed_gates)

        blocked = {cfg.shelter, *closed_gates}
        if agent == self._carrier and not view.has_kit:
            if view.mask[PICKUP]:
                return PICKUP
            return self._move(cfg, agent, view, cfg.kit, blocked)

        target = self._treatment_cells[agent] if treatment_cell is None else treatment_cell
        if view.pos != target:
            return self._move(cfg, agent, view, target, blocked)
        if view.mask[RESCUE]:
            return RESCUE  # both assigned rescuers repeat until treatment completes

        # The patient can no longer be treated from the assigned adjacent cell.
        self._evacuating.add(agent)
        return self._move(cfg, agent, view, cfg.shelter, closed_gates)
