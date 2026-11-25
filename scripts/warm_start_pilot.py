"""Prepare the three warm runs and compare their final policies with their starting actors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import yaml

from analysis.curriculum_pilot import build_report, summarize_run
from scripts.comparison import digest

PILOT_STEPS = 100_000
PILOT_LR = 0.0001
RESCUE_MARGIN = 0.05
REPO = Path(__file__).resolve().parents[1]


def initial_actors(summary_path: Path) -> dict[int, dict]:
    rows = json.loads(summary_path.read_text(encoding="utf-8"))["runs"]
    actors = {row["seed"]: row for row in rows}
    if len(rows) != 3 or set(actors) != {0, 1, 2}:
        raise ValueError("expected a starting policy for seeds 0, 1, and 2")
    return actors


def initialization(record: dict, checkpoint: Path, *, charge: bool) -> dict:
    if digest(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError(f"{checkpoint}: checkpoint differs from the pilot evaluation")
    return {"checkpoint": str(checkpoint.resolve()), "sha256": record["checkpoint_sha256"],
            "expert_steps": record["demonstration_steps"], "validation_steps": record["validation_steps"],
            "charge_to_budget": charge}


def prepare(output: Path, init_runs: Path, original: dict[int, dict]) -> None:
    template = yaml.safe_load((REPO / "configs" / "mappo_8x8.yaml").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    for seed, record in sorted(original.items()):
        init = initialization(record, init_runs / record["name"] / "checkpoint.pt", charge=False)
        config = {**template, "seed": seed, "sampler": "teacher_fbc_retained",
                  "lr": PILOT_LR, "total_joint_steps": PILOT_STEPS, "probe_every": 2_500,
                  "probe_context_rng": True, "sampler_options": {"teacher_fbc_retained": {"probes_per_context": 4}},
                  "actor_initialization": init}
        (output / f"warm_s{seed}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def compare(runs: Path, original: dict[int, dict]) -> dict:
    records = []
    differences = []
    for seed, initial in sorted(original.items()):
        run = runs / f"warm_s{seed}"
        config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        initialization_config = config["actor_initialization"]
        if (config["seed"] != seed or config["total_joint_steps"] != PILOT_STEPS or
                initialization_config["sha256"] != initial["checkpoint_sha256"] or
                initialization_config["charge_to_budget"]):
            raise ValueError(f"{run.name}: run does not match the paired warm-start protocol")
        record = summarize_run(run)
        if "final_milestones" not in record:
            raise ValueError(f"{run.name}: a verified final replay is required")
        record["initial_evaluation"] = initial["evaluation"]
        record["initial_feasible_rescues"] = initial["feasible_rescues"]
        record["initial_checkpoint_sha256"] = initial["checkpoint_sha256"]
        record["expert_steps"] = initialization_config["expert_steps"]
        record["initial_validation_steps"] = initialization_config["validation_steps"]
        record["rollout_steps"] = record["steps"] - record["probe_steps"]
        difference = record["evaluation"]["feasible_completion"] - initial["evaluation"]["feasible_completion"]
        record["feasible_completion_delta"] = difference
        records.append(record)
        differences.append(difference)
    report = build_report(records, "warm-start")
    delta = mean(differences)
    report.update(mean_feasible_completion_delta=delta, feasible_completion_margin=-RESCUE_MARGIN,
                  gains_held=report["conditions"]["warm"]["T49_ready"] and delta >= -RESCUE_MARGIN - 1e-12)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("prepare")
    plan.add_argument("summary", type=Path)
    plan.add_argument("initial_runs", type=Path)
    plan.add_argument("configs", type=Path)
    report = commands.add_parser("report")
    report.add_argument("summary", type=Path)
    report.add_argument("runs", type=Path)
    report.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    original = initial_actors(args.summary)
    if args.command == "prepare":
        prepare(args.configs, args.initial_runs, original)
        return
    results = compare(args.runs, original)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for run in results["runs"]:
        print(run["name"], f"F {run['initial_feasible_rescues']} → {run['feasible_rescues']}/60",
              f"I {run['initial_evaluation']['infeasible_salvage']:.2%} → "
              f"{run['evaluation']['infeasible_salvage']:.2%}", f"{run['steps']} added steps")
    print(f"Mean rescue change {results['mean_feasible_completion_delta']:+.2%}. "
          f"Gains held {results['gains_held']}.")


if __name__ == "__main__":
    main()
