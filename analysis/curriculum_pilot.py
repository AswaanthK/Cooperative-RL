"""Validate completed curriculum runs, aggregate milestones, and screen T49."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from curriculum.staged import TeacherRefinedFBC
from eval.worlds import load_suite


def summarize_run(run: Path) -> dict:
    evaluation = json.loads((run / "eval.json").read_text())
    episodes = evaluation["episodes"]
    expected = [(world.scenario.name, world.seed, world.scenario.seal_tick) for world in load_suite("hard")]
    actual = [(episode["scenario"], episode["eval_seed"], episode["seal_tick"]) for episode in episodes]
    if evaluation["worlds"] != "hard" or evaluation["seed"] != 0 or actual != expected:
        raise ValueError(f"{run.name}: evaluation does not match the fixed hard worlds")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    config = yaml.safe_load((run / "config.yaml").read_text())
    if not rows or rows[-1]["joint_steps"] < config["total_joint_steps"] or not (run / "checkpoint.pt").is_file():
        raise ValueError(f"{run.name}: training is incomplete")
    training = defaultdict(Counter)
    probes, previous = [], 0
    for row in rows:
        for stage, counts in row["by_start_stage"].items():
            training[stage].update(counts)
        if row["probe_steps"] != previous:
            probes.append({key: row[key] for key in ("joint_steps", "probed_stage", "curriculum_stage", "probe_completion")})
            previous = row["probe_steps"]
    feasible = [episode for episode in episodes if episode["feasible"]]
    infeasible = [episode for episode in episodes if not episode["feasible"]]
    completion = rows[-1]["probe_completion"]
    return {
        "name": run.name, "seed": config["seed"], "sampler": config["sampler"],
        "source_revision": (run / "source-revision.txt").read_text().strip(),
        "lr": config["lr"], "entropy_coef": config["entropy_coef"],
        "steps": rows[-1]["joint_steps"], "probe_steps": previous,
        "stage": rows[-1]["curriculum_stage"], "probes": probes,
        "validation_completion": min(completion.values()) if completion else 0.0,
        "probe_retention": rows[-1].get("probe_retention", {}),
        "feasible_rescues": sum(episode["full_completion"] for episode in feasible),
        "feasible_episodes": len(feasible),
        "infeasible_all_safe": sum(episode["mobile_safe"] == 3 for episode in infeasible),
        "infeasible_episodes": len(infeasible), "evaluation": evaluation["overall"],
        "training_by_stage": dict(training),
    }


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
    parser.add_argument("--mode", choices=("matched", "sweep", "confirm"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = sorted(path for path in args.runs_root.iterdir() if path.is_dir())
    expected = {"matched": 6, "sweep": 4, "confirm": 3}[args.mode]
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
