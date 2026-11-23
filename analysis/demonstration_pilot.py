"""Evaluate the three completed demonstration policies on the frozen hard suite."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import torch

from analysis.curriculum_pilot import build_report
from analysis.rescue_progress import compare_tick_zero
from eval.policy import MappoPolicy
from eval.run import evaluate
from eval.worlds import HARD_WORLDS_PATH, load_suite


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_run(run: Path, revision: str) -> dict:
    config = read_json(run / "config.json")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if [row["epoch"] for row in rows] != list(range(1, config["epochs"] + 1)):
        raise ValueError(f"{run.name}: training is incomplete")
    selected = [row for row in rows if row.get("checkpoint_selected")]
    path = run / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not selected or selected[-1]["epoch"] != checkpoint["epoch"] or checkpoint["cfg"] != config:
        raise ValueError(f"{run.name}: saved policy differs from the validation selection")
    worlds = load_suite("hard")
    policy = MappoPolicy.from_checkpoint(str(path))
    evaluation = {"worlds": "hard", "policy": "mappo", "seed": 0, "greedy": False, "reporter": "own",
                  "ckpt": str(path), **evaluate(policy, worlds, seed=0, keep_episodes=True)}
    trace = compare_tick_zero(policy, worlds, run.name, run / "hard-trajectories.jsonl.gz", seed=0)
    if trace.pop("episode_summaries") != evaluation["episodes"]:
        raise ValueError(f"{run.name}: replay changed the evaluation")
    write_json(run / "eval.json", evaluation)
    feasible = trace["counts"]["F"]
    infeasible = trace["counts"]["I"]
    return {
        "name": run.name, "seed": config["seed"], "sampler": "scout_demonstration",
        "source_revision": revision, "configuration": config, "chosen_epoch": checkpoint["epoch"],
        "demonstration_steps": config["demonstration_steps"], "validation_steps": rows[-1]["validation_steps"],
        "validation": checkpoint["validation"], "feasible_rescues": feasible["full_completion"],
        "feasible_episodes": feasible["episodes"], "infeasible_episodes": infeasible["episodes"],
        "infeasible_all_safe": infeasible["all_mobile_safe"], "evaluation": evaluation["overall"],
        "milestones": trace["counts"], "failures": trace["failures"],
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    params = [read_json(run / "config.json") for run in args.runs]
    if {cfg["seed"] for cfg in params} != {0, 1, 2}:
        parser.error("expected training seeds 0, 1, and 2")
    matched = [{key: value for key, value in cfg.items() if key != "seed"} for cfg in params]
    if matched[1:] != matched[:1] * 2:
        parser.error("expected matching training configurations")
    conditions = {run.name.rsplit("_s", 1)[0] for run in args.runs}
    if len(conditions) != 1:
        parser.error("name each run CONDITION_sSEED for a single matched condition")
    try:
        runs = [evaluate_run(run, revision) for run in sorted(args.runs)]
        report = build_report(runs, "demonstration")
        report["worlds_sha256"] = hashlib.sha256(HARD_WORLDS_PATH.read_bytes()).hexdigest()
        write_json(args.out, report)
        for run in runs:
            print(f"{run['name']} epoch {run['chosen_epoch']} "
                  f"rescues {run['feasible_rescues']}/{run['feasible_episodes']} "
                  f"infeasible salvage {run['evaluation']['infeasible_salvage']:.2%}")
        print(json.dumps(report["conditions"]))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
