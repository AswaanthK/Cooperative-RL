"""Scout from two shelter-side positions with a direct view of both gates."""
from __future__ import annotations

from itertools import permutations

from coop_rescue import AGENT_IDS, ScenarioConfig
from coop_rescue.config import Pos
from coop_rescue.env import SHARE, WAIT
from coop_rescue.oracle import bfs

from .evacuate import LocalView
from .scout_rule import ScoutRulePolicy


class FasterScoutRulePolicy(ScoutRulePolicy):
    """Stage the rescuers during the wait for the single observed seal event."""

    def reset(self, env):
        super().reset(env)
        self._staging = self._staging_posts(env.cfg)
        self._detected_seals: dict[str, frozenset[Pos]] = {}
        self._targets: dict[str, Pos] = {}
        self._shared_cut: set[str] = set()

    def _staging_posts(self, cfg: ScenarioConfig) -> dict[str, Pos]:
        scouts = tuple(self._treatment_cells)
        if len(scouts) != 2:
            return {}
        gates = set(self._gate_cells.values())
        west = bfs(cfg, [cfg.shelter], gates)
        posts = [
            cell for cell in west
            if cell != cfg.shelter and all(self._sees_gate(cell, gate) for gate in self._gate_cells)
        ]
        starts = dict(zip(AGENT_IDS, cfg.agent_starts))
        starts[self._carrier] = cfg.kit
        distances = {agent: bfs(cfg, [starts[agent]], gates | {cfg.shelter}) for agent in scouts}
        gate_distances = {
            cell: sum(abs(cell[0] - row) + abs(cell[1] - col) for row, col in gates)
            for cell in posts
        }
        assignments = []
        for cells in permutations(posts, len(scouts)):
            assigned = tuple(zip(scouts, cells))
            if all(cell in distances[agent] for agent, cell in assigned):
                assignments.append((
                    sum(gate_distances[cell] for cell in cells),
                    sum(distances[agent][cell] for agent, cell in assigned),
                    cells,
                ))
        if not assignments:
            return {}
        return dict(zip(scouts, min(assignments)[2]))

    def _scout_action(self, env, agent: str, view: LocalView) -> int:
        if not self._staging:
            return super()._scout_action(env, agent, view)
        if not view.active:
            return WAIT

        cfg = env.cfg
        gate_cells = self._gate_cells.values()
        sealed = self._detected_seals.get(agent)
        if sealed is None:
            if agent in self._evacuating:
                return self._move(cfg, agent, view, cfg.shelter, gate_cells)
            if agent == self._carrier and not view.has_kit:
                return self._rescue_action(cfg, agent, view, gate_cells)
            post = self._staging[agent]
            if view.pos != post:
                return self._move(cfg, agent, view, post, (*gate_cells, cfg.shelter))

            # Both gates are visible here. A firsthand closure means the single
            # event has occurred, even if an open gate has no newly minted token.
            sealed = frozenset(
                self._gate_cells[token.entity] for token in env.accessible(agent)
                if token.kind == "GATE" and token.predicate == "SEALED" and token.origin == agent
            )
            if not sealed:
                return WAIT
            self._detected_seals[agent] = sealed
            target = self._plan_treatment(cfg, self._staging, sealed).get(agent)
            if target is not None:
                self._targets[agent] = target

        if len(sealed) == len(self._gate_cells) and agent not in self._shared_cut and view.mask[SHARE]:
            self._shared_cut.add(agent)
            return SHARE
        if agent not in self._targets:
            return self._move(cfg, agent, view, cfg.shelter, sealed)
        return self._rescue_action(cfg, agent, view, sealed, self._targets[agent])


class SharedStagingScoutPolicy(FasterScoutRulePolicy):
    """Use the nearer observation post for the gate with the longer trip home."""

    def _staging_posts(self, cfg: ScenarioConfig) -> dict[str, Pos]:
        posts = super()._staging_posts(cfg)
        if not posts:
            return posts
        to_shelter = bfs(cfg, [cfg.shelter])
        far_gate = max(self._gate_cells.values(), key=to_shelter.__getitem__)
        to_gate = bfs(cfg, [far_gate])
        # Staging can share a cell. The existing treatment planner still
        # sends the carrier and helper to distinct cells at the patient.
        post = min(posts.values(), key=to_gate.__getitem__)
        return dict.fromkeys(posts, post)
