"""T10: send each mobile agent to shelter by a shortest visible route."""
from __future__ import annotations

from collections.abc import Collection

from coop_rescue import AGENT_IDS, RescueParallelEnv, ScenarioConfig
from coop_rescue.config import Pos
from coop_rescue.env import DELTAS, INTENT, VIEW, WAIT
from coop_rescue.oracle import bfs
from eval.policy import Policy


class LocalView:
    """The position, movement constraints, and hazards in one actor observation."""

    def __init__(self, cfg: ScenarioConfig, observation: dict):
        self.mask = observation["action_mask"]
        self.active = bool(self.mask[INTENT])  # INTENT is available to every active agent
        channels = RescueParallelEnv.OBS_CHANNELS
        grid_size = len(channels) * VIEW * VIEW
        vector = observation["obs"]
        row, col, _, has_kit, carrying = vector[grid_size:grid_size + 5]
        self.pos = (round(float(row) * (cfg.size - 1)), round(float(col) * (cfg.size - 1)))
        self.has_kit = bool(has_kit)
        self.carrying = bool(carrying)

        grid = vector[:grid_size].reshape(len(channels), VIEW, VIEW)
        radius = VIEW // 2

        def visible_cells(channel: str) -> set[Pos]:
            return {(self.pos[0] + int(r) - radius, self.pos[1] + int(c) - radius)
                    for r, c in zip(*grid[channels.index(channel)].nonzero())}

        self.fire = visible_cells("fire")
        self.hazards = self.fire | visible_cells("gate_sealed")


def move_toward(
    cfg: ScenarioConfig, view: LocalView, goal: Pos, blocked: Collection[Pos] = ()
) -> int:
    """Take a legal first step on a shortest path to the goal, or wait."""
    if not view.active or view.pos == goal:
        return WAIT
    distance = bfs(cfg, [goal], set(blocked) | view.hazards)
    row, col = view.pos
    moves = []
    for action, (dr, dc) in DELTAS.items():
        neighbor = row + dr, col + dc
        if view.mask[action] and neighbor in distance:
            moves.append((distance[neighbor], action))
    return min(moves)[1] if moves else WAIT


class AlwaysEvacuatePolicy(Policy):
    """Move to shelter from the first tick, using no rescue actions."""

    def act(self, env, obs):
        actions = {
            agent: move_toward(env.cfg, LocalView(env.cfg, obs[agent]), env.cfg.shelter)
            for agent in AGENT_IDS
        }
        return actions, None
