"""Validate completed curriculum runs, aggregate milestones, and screen T49."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from curriculum.staged import TeacherRefinedFBC
from eval.worlds import load_suite
from eval.trajectory import read_episodes, replay_episode, scenario_from_row
from mappo.train import budget_reached
from .rescue_progress import count_episode, milestones


def trajectory_counts(path: Path, evaluation: dict, *, worlds=None) -> dict:
    """Count policy-produced milestones and reproduce the saved evaluation."""
    groups = defaultdict(Counter)
    summaries = []
    with path.open(encoding="utf-8") as stream:
        for index, rows in enumerate(read_episodes(stream)):
            if worlds is not None:
                if index >= len(worlds) or (scenario_from_row(rows[0]), rows[0]["world"]["seed"]) != (
                    worlds[index].scenario, worlds[index].seed,
                ):
                    raise ValueError(f"{path}: trajectory {index} differs from the frozen evaluation world")
            summary = replay_episode(rows)
            events = set().union(*(milestones(row["before"], row["after"]) for row in rows))
            if any(row["gate_observations"] for row in rows):
                events.add("gate_observed")
            count_episode(groups[summary["stratum"]], summary, events)
            summaries.append({**summary, "eval_seed": rows[0]["world"]["seed"]})
    if summaries != evaluation["episodes"]:
        raise ValueError(f"{path}: trajectories do not match the saved evaluation")
    if worlds is not None and len(summaries) != len(worlds):
        raise ValueError(f"{path}: trajectories do not cover the entire frozen suite")
    return dict(groups)


def summarize_run(run: Path) -> dict:
    evaluation = json.loads((run / "eval.json").read_text())
    episodes = evaluation["episodes"]
    expected = [(world.scenario.name, world.seed, world.scenario.seal_tick) for world in load_suite("hard")]
    actual = [(episode["scenario"], episode["eval_seed"], episode["seal_tick"]) for episode in episodes]
    if evaluation["worlds"] != "hard" or evaluation["seed"] != 0 or actual != expected:
        raise ValueError(f"{run.name}: evaluation does not match the fixed hard worlds")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    config = yaml.safe_load((run / "config.yaml").read_text())
    if not rows or not budget_reached(rows[-1]["iter"], rows[-1]["joint_steps"], config) or not (run / "checkpoint.pt").is_file():
        raise ValueError(f"{run.name}: training is incomplete")
    training = defaultdict(Counter)
    probes, previous = [], 0
    for row in rows:
        for stage, counts in row.get("by_start_stage", {}).items():
            training[stage].update(counts)
        if row["probe_steps"] != previous:
            probes.append({key: row.get(key) for key in ("joint_steps", "probed_stage", "curriculum_stage", "probe_completion")})
            previous = row["probe_steps"]
    feasible = [episode for episode in episodes if episode["feasible"]]
    infeasible = [episode for episode in episodes if not episode["feasible"]]
    completion = rows[-1].get("probe_completion", {})
    report = {
        "name": run.name, "seed": config["seed"], "sampler": config["sampler"],
        "source_revision": (run / "source-revision.txt").read_text().strip(),
        "lr": config["lr"], "entropy_coef": config["entropy_coef"],
        "steps": rows[-1]["joint_steps"], "probe_steps": previous,
        "stage": rows[-1].get("curriculum_stage", "tick_zero"), "probes": probes,
        "validation_completion": min(completion.values()) if completion else 0.0,
        "probe_retention": rows[-1].get("probe_retention", {}),
        "feasible_rescues": sum(episode["full_completion"] for episode in feasible),
        "feasible_episodes": len(feasible),
        "infeasible_all_safe": sum(episode["mobile_safe"] == 3 for episode in infeasible),
        "infeasible_episodes": len(infeasible), "evaluation": evaluation["overall"],
        "training_by_stage": dict(training),
    }
    if "furthest_stage" in rows[-1]:
        report.update(furthest_stage=rows[-1]["furthest_stage"],
                      stage_revisits=rows[-1]["stage_revisits"],
                      checkpoint_recoveries=sum(row.get("checkpoint_restored", False) for row in rows),
                      best_checkpoint_steps=max((row["joint_steps"] for row in rows if row.get("checkpoint_saved")), default=0))
    if (run / "final.jsonl").is_file():
        report["final_milestones"] = trajectory_counts(run / "final.jsonl", evaluation)
    for label in ("final", "best"):
        if (run / f"{label}-probes.json").is_file():
            report[f"{label}_probes"] = json.loads((run / f"{label}-probes.json").read_text())
    if (run / "eval_best.json").is_file():
        best = json.loads((run / "eval_best.json").read_text())
        report["best_evaluation"] = best["overall"]
        report["best_milestones"] = trajectory_counts(run / "best.jsonl", best)
    if config["sampler"] == "teacher_p":
        names = [name for name in rows[-1] if name.startswith("teacher_p_")]
        report["sampling_cap"] = rows[-1]["teacher_sampling_cap"]
        report["sampling_ranges"] = {name: [min(row[name] for row in rows), max(row[name] for row in rows)] for name in names}
        report["nonuniform_sampling"] = any(abs(row[name] - 1 / len(names)) > 1e-6 for row in rows for name in names)
    return report


def build_report(runs: list[dict], mode: str) -> dict:
    grouped = defaultdict(list)
    for run in runs:
        grouped[run["name"].rsplit("_s", 1)[0]].append(run)
    conditions = {}
    for name, records in grouped.items():
        seeds = [record["seed"] for record in records]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{name}: training seeds must be unique")
        ready = len(seeds) >= 3 and sum(record["feasible_rescues"] > 0 for record in records) >= 2
        ready = ready and all(record["evaluation"]["infeasible_salvage"] >= 0.95 for record in records)
        conditions[name] = {"seeds": seeds, "T49_ready": ready}
    report = {"mode": mode, "runs": runs, "conditions": conditions}
    if mode == "sweep":
        def validation_rank(record):
            return (TeacherRefinedFBC.stages.index(record["stage"]), record["validation_completion"],
                    record["entropy_coef"], -record["lr"])

        chosen = max(runs, key=validation_rank)
        report["selection"] = {key: chosen[key] for key in ("name", "lr", "entropy_coef", "stage", "validation_completion")}
        report["selection_rule"] = "furthest stage, current validation completion, higher entropy, lower learning rate"
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs_root", type=Path)
    parser.add_argument("--mode", choices=("matched", "sweep", "confirm", "retention", "p-smoke"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = sorted(path for path in args.runs_root.iterdir() if path.is_dir())
    expected = {"matched": 6, "sweep": 4, "confirm": 3, "retention": 9, "p-smoke": 3}[args.mode]
    if len(paths) != expected:
        parser.error(f"expected {expected} run directories, received {len(paths)}")
    report = build_report([summarize_run(path) for path in paths], args.mode)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for run in report["runs"]:
        print("PILOT", run["name"], run["steps"], run["stage"],
              f"F={run['feasible_rescues']}/{run['feasible_episodes']}",
              f"I={run['infeasible_all_safe']}/{run['infeasible_episodes']}")
    print("SCREEN", json.dumps(report["conditions"]))
    if "selection" in report:
        print("SELECTION", json.dumps(report["selection"]))


if __name__ == "__main__":
    main()
