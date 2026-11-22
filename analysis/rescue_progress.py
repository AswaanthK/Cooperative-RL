"""Replay saved policies from tick zero and from matched rescue checkpoints."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from analysis.failures import classify_episode, summarize_failures
from baselines.always_rescue import AlwaysRescuePolicy
from baselines.evacuate import AlwaysEvacuatePolicy
from coop_rescue import RescueParallelEnv
from coop_rescue.env import TREATMENT_TICKS, _adjacent
from curriculum.checkpoints import checkpoints_from_policy
from eval.policy import MappoPolicy
from eval.run import default_worlds
from eval.trajectory import _state, record_episode, replay_episode

MILESTONES = ("kit_pickup", "treatment_started", "treatment_completed", "patient_sheltered", "treatment_positioned")


def treatment_positioned(state: dict) -> bool:
    agents = [agent for agent in state["agents"].values()
              if agent["alive"] and not agent["sheltered"]
              and _adjacent(agent["pos"], state["patient"]["pos"])]
    return (state["patient"]["state"] == "waiting" and len({tuple(agent["pos"]) for agent in agents}) >= 2
            and any(agent["has_kit"] for agent in agents))


def milestones(before: dict, after: dict) -> set[str]:
    """Count progress made by the evaluated actions, after any scripted prefix."""
    patient, next_patient = before["patient"], after["patient"]
    return {name for name, reached in zip(MILESTONES, (
        before["kit_pos"] is not None and after["kit_pos"] is None,
        patient["treatment"] == 0 < next_patient["treatment"],
        patient["treatment"] < TREATMENT_TICKS <= next_patient["treatment"],
        patient["state"] != "sheltered" and next_patient["state"] == "sheltered",
        not treatment_positioned(before) and treatment_positioned(after),
    )) if reached}


def count_episode(counts: Counter, summary: dict, events: set[str]) -> None:
    counts.update({name: int(name in events) for name in MILESTONES})
    counts.update(episodes=1, full_completion=int(summary["full_completion"]),
                  all_mobile_safe=int(summary["mobile_safe"] == 3),
                  gate_observed=int("gate_observed" in events))


def compare_tick_zero(policy, worlds, label: str, trace: Path, seed: int) -> dict:
    counts: dict[str, Counter] = defaultdict(Counter)
    summaries, failures = [], []
    torch.manual_seed(seed)
    with gzip.open(trace, "wt", encoding="utf-8") as stream:
        for i, world in enumerate(worlds):
            rows = record_episode(policy, world.scenario, world.seed, episode=i, label=label)
            summary = replay_episode(rows)
            events = set().union(*(milestones(row["before"], row["after"]) for row in rows))
            if any(row["gate_observations"] for row in rows):
                events.add("gate_observed")
            count_episode(counts[summary["stratum"]], summary, events)
            summaries.append({**summary, "eval_seed": world.seed})
            failures.append(classify_episode(rows))
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    return {"counts": dict(counts), "failures": summarize_failures(failures)[label],
            "episode_summaries": summaries}


def compare_checkpoints(policy, starts, seed: int) -> dict:
    counts: dict[str, Counter] = defaultdict(Counter)
    for index, start in enumerate(starts):
        env = RescueParallelEnv()
        obs, _ = start.restore(env)
        torch.manual_seed(seed + index)
        policy.reset(env)
        events = set()
        before = _state(env)
        while not env.done:
            actions, report = policy.act(env, obs)
            obs, *_ = env.step(actions, report=report)
            after = _state(env)
            events.update(milestones(before, after))
            before = after
        if env.st[env.commander].alive:
            report = policy.final_report(env, obs)
            if report is not None:
                env.final_report(report)
        key = f"{start.stage}_s{start.scenario.seal_tick}"
        count_episode(counts[key], env.episode_summary(), events)
    # Only the tick-zero trajectory recorder measures gate observations.
    for count in counts.values():
        del count["gate_observed"]
    return dict(counts)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)

    worlds = list(default_worlds("hard"))
    starts = [start for world in worlds if world.scenario.stratum == "F"
              for start in checkpoints_from_policy(AlwaysRescuePolicy(), world.scenario, world.seed)]
    policies = [("always_evacuate", None, None)]
    for run in args.runs:
        early = min(run.glob("checkpoint_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        policies.extend([(f"{run.name}_early", early, None),
                         (f"{run.name}_final", run / "checkpoint.pt", run / "eval.json")])

    report = {}
    for label, checkpoint, previous in policies:
        policy = MappoPolicy.from_checkpoint(str(checkpoint)) if checkpoint else AlwaysEvacuatePolicy()
        tick_zero = compare_tick_zero(policy, worlds, label, args.out / f"{label}.jsonl.gz", args.seed)
        episodes = tick_zero.pop("episode_summaries")
        if previous is not None:
            saved = json.loads(previous.read_text(encoding="utf-8"))
            if episodes != saved["episodes"]:
                raise ValueError(f"{label}: tick-zero replay disagrees with the saved evaluation")
        report[label] = {
            "checkpoint": str(checkpoint) if checkpoint else None,
            "tick_zero": tick_zero,
            "matched_checkpoints": compare_checkpoints(policy, starts, args.seed),
        }
        print(label, json.dumps(tick_zero["counts"]), flush=True)

    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
