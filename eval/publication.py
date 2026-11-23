"""Tick-zero scores and audited replay examples for the publication study."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch

from analysis.carry_timing import last_safe_start
from baselines.oracle_policy import burn_times, plan
from coop_rescue import RescueParallelEnv
from eval.policy import Policy, run_episode
from eval.publication_worlds import suite_worlds
from eval.trajectory import record_episode, replay_episode


@dataclass
class Milestones:
    kit_pickup_tick: int | None = None
    treatment_positions_tick: int | None = None
    treatment_start_tick: int | None = None
    carry_tick: int | None = None
    patient_shelter_tick: int | None = None
    last_safe_carry_tick: int | None = None
    safe_carry: bool = False

    def observe(self, env: RescueParallelEnv) -> None:
        if self.kit_pickup_tick is None and env.kit_pos is None:
            self.kit_pickup_tick = env.t
        if self.treatment_positions_tick is None and env.patient_state == "waiting":
            row, col = env.patient_pos
            adjacent = [agent for agent in env.st.values()
                        if agent.active and abs(agent.pos[0] - row) + abs(agent.pos[1] - col) == 1]
            if len({agent.pos for agent in adjacent}) >= 2 and any(agent.has_kit for agent in adjacent):
                self.treatment_positions_tick = env.t
        if self.treatment_start_tick is None and env.treatment > 0:
            self.treatment_start_tick = env.t
        if self.carry_tick is None and env.kit_consumed:
            self.carry_tick = env.t
            if env.cfg.feasible_by_construction:
                burns = burn_times(env.cfg)
                action, _ = plan(env.cfg, burns, env.patient_pos, env.t, [env.cfg.shelter], cadence=2)
                self.safe_carry = env.patient_state == "carried" and action is not None
                self.last_safe_carry_tick = last_safe_start(env.cfg, burns, env.patient_pos)
        if self.patient_shelter_tick is None and "P" in env.shelter_ticks:
            self.patient_shelter_tick = env.shelter_ticks["P"] + 1


def evaluate_study(
    policy: Policy, manifest: dict, suites: tuple[str, ...], draws: list[int], traces: Path,
) -> tuple[list[dict], int]:
    """Run tick-zero episodes with per-world matched action draws."""
    rows = []
    verified = 0
    with traces.open("x", encoding="utf-8") as stream:
        for suite in suites:
            worlds = suite_worlds(manifest["start_groups"], suite)
            if manifest["smoke"]:
                worlds = worlds[:3]
            example_pair = worlds[0].scenario.pair_id
            for world in worlds:
                cfg = world.scenario
                for draw in draws:
                    # Use the same random stream for the matched seal variants.
                    action_rng_seed = 3 * world.seed + draw
                    torch.manual_seed(action_rng_seed)
                    milestones = Milestones()
                    env = run_episode(policy, cfg, world.seed, observe_step=milestones.observe)
                    summary = env.episode_summary()
                    rows.append({
                        **summary, **vars(milestones), "suite": suite, "pair_id": cfg.pair_id,
                        "seal": cfg.seals[0] if len(cfg.seals) == 1 else "both",
                        "env_seed": world.seed, "action_seed": draw,
                    })
                    if cfg.pair_id == example_pair and draw == draws[0]:
                        torch.manual_seed(action_rng_seed)
                        trace = record_episode(policy, cfg, world.seed, episode=len(rows) - 1)
                        if replay_episode(trace) != summary:
                            raise ValueError(f"{cfg.pair_id} {cfg.name}: evaluation and replay differ")
                        stream.writelines(json.dumps(tick, allow_nan=False) + "\n" for tick in trace)
                        verified += 1
    return rows, verified
