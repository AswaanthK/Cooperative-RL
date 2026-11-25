"""T05: the shared `Policy` interface (AGENTS.md) and its first implementations.

A policy controls the whole team for one episode at a time:

    policy.reset(env)                      # after env.reset()
    actions, report = policy.act(env, obs) # every tick
    report = policy.final_report(env, obs) # once, after termination (optional)

Rule policies may read only what an actor may see: `obs`, each agent's own
memory via `env.accessible(agent)`, and public map facts. Never `cfg.seals`,
`cfg.stratum`, `cfg.pair_id`, `env.state()` or `episode_summary()`.

`run_episode` is the single loop every policy goes through.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch

from coop_rescue import AGENT_IDS, NUM_ACTIONS, STATUSES, RescueParallelEnv, ScenarioConfig
from coop_rescue.env import REPORT_EVERY, WAIT
from mappo.model import N_STATUS, Actor
from mappo.rollout import make_report

Actions = Dict[str, int]
Report = Optional[dict]


class Policy:
    """Base class. Subclasses implement `act`; the other hooks are optional."""

    def reset(self, env: RescueParallelEnv) -> None:
        pass

    def act(self, env: RescueParallelEnv, obs: dict) -> Tuple[Actions, Report]:
        raise NotImplementedError

    def final_report(self, env: RescueParallelEnv, obs: dict) -> Report:
        """Commander's post-termination report (env calls it only if the
        commander is alive). Return None to submit nothing."""
        return None


def uncertain_report(env: RescueParallelEnv) -> dict:
    """A report that asserts nothing (always supported)."""
    return {"status": "UNCERTAIN", "evidence_ids": [], "next_goal": "RESCUE"}


class RandomPolicy(Policy):
    """Uniform over each agent's legal actions; reports UNCERTAIN at cadence."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, env, obs):
        actions = {}
        for a in AGENT_IDS:
            legal = np.flatnonzero(obs[a]["action_mask"])
            actions[a] = int(self.rng.choice(legal)) if len(legal) else WAIT
        report = uncertain_report(env) if env.t % REPORT_EVERY == 0 else None
        return actions, report

    def final_report(self, env, obs):
        return uncertain_report(env)


class MappoPolicy(Policy):
    """Wraps the recurrent MAPPO actor exactly as `mappo.rollout.collect` runs it:
    one shared GRU, a hidden state per agent, the previous tick's status
    probabilities as an input feature, and the commander's status head
    deciding the report (with the MVP auto-citation in `make_report`)."""

    def __init__(self, actor: Actor, greedy: bool = False, device: str = "cpu"):
        self.actor = actor.to(device).eval()
        self.greedy = greedy
        self.device = device
        self.h = None
        self.prev_status = None

    @classmethod
    def from_checkpoint(cls, path: str, greedy: bool = False, device: str = "cpu") -> "MappoPolicy":
        ck = torch.load(path, map_location=device, weights_only=False)
        actor = cls._new_actor()
        actor.load_state_dict(ck["actor"])
        return cls(actor, greedy=greedy, device=device)

    @classmethod
    def untrained(cls, seed: int = 0, greedy: bool = False) -> "MappoPolicy":
        """Random-init network: the old `mappo.evaluate --random` reference."""
        torch.manual_seed(seed)
        return cls(cls._new_actor(), greedy=greedy)

    @staticmethod
    def _new_actor() -> Actor:
        probe = RescueParallelEnv()
        probe.reset()
        return Actor(probe.obs_dim, NUM_ACTIONS)

    def reset(self, env):
        n = len(AGENT_IDS)
        self.h = self.actor.initial_state(n, self.device)
        self.prev_status = torch.zeros(1, n, N_STATUS, device=self.device)
        self.prev_status[..., STATUSES.index("UNCERTAIN")] = 1.0

    def _tensors(self, obs):
        x = torch.as_tensor(np.stack([obs[a]["obs"] for a in AGENT_IDS])[None], device=self.device)
        m = torch.as_tensor(np.stack([obs[a]["action_mask"] for a in AGENT_IDS])[None], device=self.device)
        return x, m

    @torch.no_grad()
    def act(self, env, obs):
        x, m = self._tensors(obs)
        logits, status_logits, self.h = self.actor(x, self.prev_status, m, self.h)
        logits = logits[0]
        act = logits.argmax(-1) if self.greedy else torch.distributions.Categorical(logits=logits).sample()
        probs = torch.softmax(status_logits, -1)  # [1, NA, 4]
        self.prev_status = probs
        report = None
        if env.t % REPORT_EVERY == 0:
            ci = AGENT_IDS.index(env.commander)
            report = make_report(env, int(probs[0, ci].argmax()))
        return {a: int(act[i]) for i, a in enumerate(AGENT_IDS)}, report

    @torch.no_grad()
    def final_report(self, env, obs):
        ci = AGENT_IDS.index(env.commander)
        x, m = self._tensors(obs)
        hc = self.h[:, ci:ci + 1]
        _, status_logits, _ = self.actor(x[:, ci:ci + 1], self.prev_status[:, ci:ci + 1], m[:, ci:ci + 1], hc)
        return make_report(env, int(status_logits[0, 0].argmax()))


def run_episode(
    policy: Policy, scenario: ScenarioConfig, seed: int, *,
    observe_step: Callable[[RescueParallelEnv], None] | None = None,
) -> RescueParallelEnv:
    """Play one full episode (reset → ticks → final report) and return the
    finished env; read outcomes with `env.episode_summary()`."""
    env = RescueParallelEnv()
    obs, _ = env.reset(seed=seed, options={"scenario": scenario})
    policy.reset(env)
    while not env.done:
        actions, report = policy.act(env, obs)
        obs, *_ = env.step(actions, report=report)
        if observe_step is not None:
            observe_step(env)
    if env.st[env.commander].alive:
        rep = policy.final_report(env, obs)
        if rep is not None:
            env.final_report(rep)
    return env
