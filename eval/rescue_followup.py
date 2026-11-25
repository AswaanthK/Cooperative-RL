"""Matched layout counterfactuals and observable context for the rescue follow-up."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import torch

from coop_rescue import AGENT_IDS, ScenarioConfig
from coop_rescue.oracle import bfs
from eval.policy import Policy, run_episode
from eval.publication import Milestones
from eval.publication_worlds import BASE, SHIFTED, start_groups, suite_worlds
from eval.worlds import EvalWorld

TEST_LAYOUTS = {
    "nominal": (BASE.kit, BASE.patient),
    "kit_only": (SHIFTED.kit, BASE.patient),
    "patient_only": (BASE.kit, SHIFTED.patient),
    "shifted": (SHIFTED.kit, SHIFTED.patient),
    "upper_kit": ((1, 1), (5, 7)),
    "lower_kit": ((6, 1), (4, 7)),
}
DIAGNOSTIC_LAYOUTS = tuple(TEST_LAYOUTS)[:4]
TRAIN_LAYOUTS = (
    TEST_LAYOUTS["nominal"],
    ((2, 1), (4, 7)),
    ((5, 1), (3, 7)),
    ((3, 1), (5, 7)),
)
ACTION_DRAWS = (0, 1, 2)


def with_layout(world: EvalWorld, name: str, placement: tuple) -> EvalWorld:
    kit, patient = placement
    label = world.scenario.name.rsplit("-", 1)[-1]
    return EvalWorld(replace(world.scenario, name=f"{name}-{label}", kit=kit, patient=patient), world.seed)


def evaluation_worlds(suite: str, layout: str) -> tuple[EvalWorld, ...]:
    if suite not in ("nominal", "validation"):
        raise ValueError("use the nominal test split or the validation split")
    return tuple(with_layout(w, layout, TEST_LAYOUTS[layout]) for w in suite_worlds(start_groups(), suite))


def training_worlds(varied: bool) -> tuple[EvalWorld, ...]:
    worlds = suite_worlds(start_groups(), "training")
    if not varied:
        return worlds
    # Three consecutive worlds are the same case with different seals.
    return tuple(with_layout(w, "training", TRAIN_LAYOUTS[(i // 3) % len(TRAIN_LAYOUTS)])
                 for i, w in enumerate(worlds))


def blueprint(cfg: ScenarioConfig, reveal: bool) -> np.ndarray:
    """Static blueprint used at scout reset and for its route assignments."""
    walls = np.zeros((cfg.size, cfg.size), dtype=np.float32)
    for cell in cfg.walls:
        walls[cell] = 1
    positions = (cfg.kit, cfg.patient, cfg.shelter, *cfg.gate_map.values(), *cfg.agent_starts)
    coordinates = np.asarray(positions, dtype=np.float32).ravel() / (cfg.size - 1)
    features = np.concatenate((walls.ravel(), coordinates))
    return features if reveal else np.zeros_like(features)


class BlueprintPolicy(Policy):
    """Attach public blueprint features or the equal-width masked control."""

    def __init__(self, policy: Policy, *, reveal: bool):
        self.policy = policy
        self.reveal = reveal

    def reset(self, env):
        self.context = blueprint(env.cfg, self.reveal)
        self.policy.reset(env)

    def _observe(self, obs: dict) -> dict:
        return {agent: {**value, "obs": np.concatenate((value["obs"], self.context))}
                for agent, value in obs.items()}

    def act(self, env, obs):
        return self.policy.act(env, self._observe(obs))

    def final_report(self, env, obs):
        return self.policy.final_report(env, self._observe(obs))


def evaluate_layout(
    policy: Policy, worlds: Sequence[EvalWorld], draws: Sequence[int] = ACTION_DRAWS,
) -> list[dict]:
    """Evaluate matching action draws and observe occupancy when the cut occurs."""
    scores = []
    for world in worlds:
        cfg = world.scenario
        gates = set(cfg.gate_map.values())
        patient_side = bfs(cfg, [cfg.patient], gates)
        for draw in draws:
            torch.manual_seed(3 * world.seed + draw)
            milestones = Milestones()
            side_at_seal = []
            gate_at_seal = []

            def observe(env):
                milestones.observe(env)
                if env.t == cfg.seal_tick:
                    side_at_seal.extend(a for a in AGENT_IDS if env.st[a].active and env.st[a].pos in patient_side)
                    gate_at_seal.extend(a for a in AGENT_IDS if env.st[a].active and env.st[a].pos in gates)

            env = run_episode(policy, cfg, world.seed, observe_step=observe)
            scores.append({
                **env.episode_summary(), **vars(milestones), "pair_id": cfg.pair_id,
                "seal": cfg.seals[0] if len(cfg.seals) == 1 else "both", "action_seed": draw,
                "env_seed": world.seed, "patient_side_at_seal": side_at_seal, "on_gate_at_seal": gate_at_seal,
                "patient_side_at_horizon": [
                    a for a in AGENT_IDS if env.truncated and env.st[a].active and env.st[a].pos in patient_side
                ],
            })
    return scores
