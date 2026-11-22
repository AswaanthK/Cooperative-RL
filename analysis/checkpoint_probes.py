"""Measure the actual saved policy on its unlocked held-out curriculum stages."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from coop_rescue import NUM_ACTIONS, RescueParallelEnv
from curriculum.probes import run_probes
from curriculum.samplers import SAMPLERS
from curriculum.staged import TeacherRetainedFBC, TeacherStagedFBC
from mappo.model import Actor, Critic


def checkpoint_probe_report(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["cfg"]
    name = config["sampler"]
    teacher = SAMPLERS[name](config["scenarios"], **config.get("sampler_options", {}).get(name, {}))
    if not isinstance(teacher, TeacherStagedFBC):
        raise ValueError("saved stage probes require a staged curriculum")
    state = checkpoint["sampler_state"]
    teacher._stage_index = teacher.stages.index(state["curriculum_stage"])
    if isinstance(teacher, TeacherRetainedFBC):
        teacher._furthest_index = teacher.stages.index(state["furthest_stage"])
    env = RescueParallelEnv()
    env.reset()
    actor = Actor(env.obs_dim, NUM_ACTIONS)
    critic = Critic(env.state().shape[0])
    actor.load_state_dict(checkpoint["actor"])
    critic.load_state_dict(checkpoint["critic"])
    result = run_probes(actor, critic, teacher.probes, seed=config["seed"],
                        context_rng=config.get("probe_context_rng", False))
    contexts = []
    for summary in result.summaries:
        record = {key: summary[key] for key in ("episodes", "joint_steps", "milestones")}
        record["bin"] = repr(summary["bin"])
        for metric in ("feasible_completion", "infeasible_salvage"):
            value = summary[metric]
            record[metric] = value if math.isfinite(value) else None
        contexts.append(record)
    return {"checkpoint": path.name, "training_steps": checkpoint["joint_steps"],
            "sampler": name, "seed": config["seed"], "sampler_state": state,
            "evaluation_steps": result.joint_steps, "contexts": contexts}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    args.out.write_text(json.dumps(checkpoint_probe_report(args.checkpoint), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
