"""Public-map treatment positioning and a navigation intervention for learned actors."""

from __future__ import annotations

from itertools import permutations

from coop_rescue.env import DELTAS, INTENT, PICKUP, RESCUE, SHARE, WAIT
from coop_rescue.oracle import bfs
from eval.policy import Policy

from .faster_scout import SharedStagingScoutPolicy


class CoordinatedStagingScout(SharedStagingScoutPolicy):
    """Choose the treatment cells for joint approach and the slow carry home."""

    def _plan_treatment(self, cfg, rescuers, closed_gates=()):
        if not closed_gates or not self._staging:
            return super()._plan_treatment(cfg, rescuers, closed_gates)

        helper = next(agent for agent in rescuers if agent != self._carrier)
        blocked = {*closed_gates, cfg.shelter}
        from_carrier = bfs(cfg, [self._staging[self._carrier]], blocked)
        from_helper = bfs(cfg, [self._staging[helper]], blocked)
        to_shelter = bfs(cfg, [cfg.shelter], closed_gates)
        row, col = cfg.patient
        adjacent = [(row + dr, col + dc) for dr, dc in DELTAS.values()]
        choices = []
        for carrier_cell, helper_cell in permutations(adjacent, 2):
            if carrier_cell in from_carrier and carrier_cell in to_shelter and helper_cell in from_helper:
                ready = max(from_carrier[carrier_cell], from_helper[helper_cell])
                carry = to_shelter[carrier_cell]
                choices.append((ready + 2 * carry, ready, carry, carrier_cell, helper_cell))
        if not choices:
            return {}
        _, _, _, carrier_cell, helper_cell = min(choices)
        return {self._carrier: carrier_cell, helper: helper_cell}


class PlannedNavigationPolicy(Policy):
    """Script the route and leave kit pickup and joint treatment to the actor."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.scout = CoordinatedStagingScout()

    def reset(self, env):
        self.policy.reset(env)
        self.scout.reset(env)

    def act(self, env, obs):
        actor_actions, report = self.policy.act(env, obs)
        routed_actions, _ = self.scout.act(env, obs)
        for agent, step in routed_actions.items():
            if step in (PICKUP, RESCUE):
                proposal = actor_actions[agent]
                routed_actions[agent] = proposal if proposal in (step, WAIT, SHARE, INTENT) else WAIT
        return routed_actions, report

    def final_report(self, env, obs):
        return self.policy.final_report(env, obs)
