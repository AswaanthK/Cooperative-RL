"""Keep the shelter-side gate entrances closed to a policy until it sees a seal."""

from __future__ import annotations

from coop_rescue import AGENT_IDS
from coop_rescue.env import DELTAS, WAIT
from coop_rescue.oracle import bfs
from eval.policy import Policy

from .evacuate import LocalView, move_toward


class GateCrossingGuard(Policy):
    """Use only the public cut, legal moves, and each agent's own gate evidence."""

    def __init__(self, policy: Policy, *, retreat_on_cut: bool = False):
        self.policy = policy
        self.retreat_on_cut = retreat_on_cut

    def reset(self, env):
        self.gates = env.cfg.gate_map
        self.shelter_side = bfs(env.cfg, [env.cfg.shelter], set(self.gates.values()))
        self.policy.reset(env)

    def act(self, env, obs):
        filtered = dict(obs)
        retreat = {}
        for agent in AGENT_IDS:
            view = LocalView(env.cfg, obs[agent])
            if not view.active:
                continue
            closures = {token.entity for token in env.accessible(agent)
                        if token.kind == "GATE" and token.predicate == "SEALED"}
            if closures:
                if self.retreat_on_cut and closures.issuperset(self.gates):
                    retreat[agent] = move_toward(env.cfg, view, env.cfg.shelter, self.gates.values())
                continue
            if view.pos in self.shelter_side:
                row, col = view.pos
                mask = view.mask.copy()
                for action, (dr, dc) in DELTAS.items():
                    if (row + dr, col + dc) in self.gates.values():
                        mask[action] = False
                filtered[agent] = {**obs[agent], "action_mask": mask}
        actions, report = self.policy.act(env, filtered)
        actions = {agent: action if filtered[agent]["action_mask"][action] else WAIT
                   for agent, action in actions.items()}
        return {**actions, **retreat}, report

    def final_report(self, env, obs):
        return self.policy.final_report(env, obs)


class FireRetreatGuard(GateCrossingGuard):
    """Retreat when a shelter-side action would linger next to observed fire."""

    def __init__(self, policy: Policy):
        super().__init__(policy, retreat_on_cut=True)

    def reset(self, env):
        super().reset(env)
        self.fire_seen = {agent: set() for agent in AGENT_IDS}
        self.retreating = set()

    def act(self, env, obs):
        actions, report = super().act(env, obs)
        for agent in AGENT_IDS:
            view = LocalView(env.cfg, obs[agent])
            fire = self.fire_seen[agent]
            fire.update(view.fire)
            if not view.active or view.carrying or view.pos not in self.shelter_side:
                continue
            row, col = view.pos
            dr, dc = DELTAS.get(actions.get(agent, WAIT), (0, 0))
            if any(abs(row + dr - r) + abs(col + dc - c) <= 1 for r, c in fire):
                self.retreating.add(agent)
            if agent in self.retreating:
                blocked = fire.union(self.gates.values())
                frontier = {(r + dr, c + dc) for r, c in fire for dr, dc in DELTAS.values()}
                frontier.discard(env.cfg.shelter)
                action = move_toward(env.cfg, view, env.cfg.shelter, blocked | frontier)
                actions[agent] = action if action != WAIT else move_toward(env.cfg, view, env.cfg.shelter, blocked)
        return actions, report
