"""Measure the last joint treatment decision on fixed curriculum probe starts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coop_rescue import AGENT_IDS, RescueParallelEnv
from coop_rescue.env import RESCUE, TREATMENT_TICKS, _adjacent
from curriculum.checkpoints import CheckpointStart
from curriculum.samplers import SAMPLERS
from eval.policy import MappoPolicy


def treatment_pair(env: RescueParallelEnv) -> tuple[str, list[str]]:
    adjacent = [agent for agent in AGENT_IDS
                if env.st[agent].active and _adjacent(env.st[agent].pos, env.patient_pos)]
    holders = [agent for agent in adjacent if env.st[agent].has_kit]
    if (len(holders) != 1 or env.patient_state != "waiting" or env.treatment != TREATMENT_TICKS - 1):
        raise ValueError("expected a treatment finish start with one adjacent kit holder")
    holder = holders[0]
    partners = [agent for agent in adjacent if env.st[agent].pos != env.st[holder].pos]
    if not partners:
        raise ValueError("treatment finish start has no partner in a distinct adjacent cell")
    return holder, partners


@torch.no_grad()
def decision_probability(policy: MappoPolicy, start: CheckpointStart) -> tuple[float, float, float]:
    env = RescueParallelEnv()
    obs, _ = start.restore(env)
    holder, partners = treatment_pair(env)
    policy.reset(env)
    inputs, masks = policy._tensors(obs)
    logits, _, _ = policy.actor(inputs, policy.prev_status, masks, policy.h)
    rescue = logits[0].double().softmax(-1)[:, RESCUE]
    holder_p = rescue[AGENT_IDS.index(holder)].item()
    partner_probs = rescue[[AGENT_IDS.index(agent) for agent in partners]]
    # At least one partner chooses RESCUE under the independent action draws.
    partner_p = -torch.expm1(torch.log1p(-partner_probs).sum()).item()
    return holder_p, partner_p, holder_p * partner_p


def rollout(policy: MappoPolicy, start: CheckpointStart, seed: int, gamma: float, *, intervene: bool) -> dict:
    env = RescueParallelEnv()
    obs, _ = start.restore(env)
    holder, partners = treatment_pair(env)
    torch.manual_seed(seed)
    policy.reset(env)
    discount, discounted_return = 1.0, 0.0
    completed_on_first_decision = False
    while not env.done:
        actions, report = policy.act(env, obs)
        if env.t == start.tick and intervene:
            actions[holder] = actions[partners[0]] = RESCUE
        obs, rewards, *_ = env.step(actions, report=report)
        if env.t == start.tick + 1:
            completed_on_first_decision = env.treatment >= TREATMENT_TICKS
        discounted_return += discount * rewards[AGENT_IDS[0]]
        discount *= gamma
    summary = env.episode_summary()
    return {"treatment_on_first_decision": int(completed_on_first_decision),
            "patient_sheltered": int(summary["patient_safe"]), "full_rescue": int(summary["full_completion"]),
            "mobile_sheltered": summary["mobile_safe"], "discounted_return": discounted_return}


def measure(path: Path, draws: int, seed: int) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["cfg"]
    name = config["sampler"]
    sampler = SAMPLERS[name](config["scenarios"], **config.get("sampler_options", {}).get(name, {}))
    starts = [start for cases in sampler.probes.values() for start in cases
              if isinstance(start, CheckpointStart) and start.stage == "treatment_finish"]
    if not starts:
        raise ValueError(f"{path}: no held-out treatment finish starts")
    actor = MappoPolicy._new_actor()
    actor.load_state_dict(checkpoint["actor"])
    policy = MappoPolicy(actor)
    rng = np.random.default_rng(seed)
    probabilities, sampled, forced = [], [], []
    for start in starts:
        probabilities.append(decision_probability(policy, start))
        for trial_seed in rng.integers(0, 2**32, size=draws):
            sampled.append(rollout(policy, start, int(trial_seed), config["gamma"], intervene=False))
            forced.append(rollout(policy, start, int(trial_seed), config["gamma"], intervene=True))

    def summarize(episodes: list[dict]) -> dict:
        result = {key: sum(episode[key] for episode in episodes)
                  for key in ("treatment_on_first_decision", "patient_sheltered", "full_rescue", "mobile_sheltered")}
        result["mean_discounted_return"] = float(np.mean([episode["discounted_return"] for episode in episodes]))
        return result

    names = ("kit_holder_rescue_probability", "partner_rescue_probability", "joint_rescue_probability")
    mean_probabilities = dict(zip(names, np.mean(probabilities, axis=0).tolist(), strict=True))
    natural, intervention = summarize(sampled), summarize(forced)
    return {"run": path.parent.name, "checkpoint": path.name, "steps": checkpoint["joint_steps"],
            "training_seed": config["seed"], "probe_starts": len(starts), "paired_draws": len(sampled),
            **mean_probabilities, "sampled": natural, "force_first_treatment": intervention,
            "forced_minus_sampled_discounted_return": (
                intervention["mean_discounted_return"] - natural["mean_discounted_return"]
            )}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--draws", type=int, default=8, help="Paired action-seed draws per held-out start")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.draws < 1:
        parser.error("draws must be positive")
    torch.set_num_threads(1)
    results = []
    for checkpoint in args.checkpoints:
        result = measure(checkpoint, args.draws, args.seed)
        results.append(result)
        print(f"{result['run']} {result['checkpoint']} "
              f"P(joint RESCUE)={result['joint_rescue_probability']:.3g} "
              f"forced full rescues={result['force_first_treatment']['full_rescue']}/{result['paired_draws']}",
              flush=True)
    output = {"draws_per_start": args.draws, "action_seed": args.seed, "results": results}
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
