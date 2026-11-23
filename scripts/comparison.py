"""Prepare the T49 experiment and run one condition and seed from its plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from curriculum.samplers import SAMPLERS
from eval.worlds import HARD_WORLDS_PATH, load_suite

REPO = Path(__file__).resolve().parents[1]
CONDITIONS = ("uniform", "p", "method", "ablation")
SEEDS = (0, 1, 2, 3, 4)
WORLD_SUITE = "hard"
EVAL_SEED = 0
DEFAULT_BUDGET = 2_000_000
IMITATION_BUDGET = 120_000
DEFAULT_PROBE_INTERVAL = 2_500
P_CAP = 0.8


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_revision() -> str:
    revision_file = REPO / "source-revision.txt"
    if revision_file.is_file():
        return revision_file.read_text(encoding="utf-8").strip()
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def require_pilot_screen(condition: str, rows: list[dict]) -> None:
    if len(rows) != 3 or len({row["seed"] for row in rows}) != 3:
        raise ValueError(f"{condition}: expected three distinct training seeds")
    rescued = sum(row["feasible_rescues"] > 0 for row in rows)
    safe = sum(0.95 <= row["infeasible_salvage"] <= 1 for row in rows)
    if rescued < 2 or safe != 3:
        raise ValueError(f"{condition}: {rescued}/3 seeds rescued from tick zero and {safe}/3 met 95% salvage. "
                         "T49 requires at least 2/3 rescue seeds and 3/3 salvage seeds.")


def pilot_screen(path: Path, condition: str) -> dict:
    """Use the verified pilot's final tick-zero evaluation, with training seed as the unit."""
    report = json.loads(path.read_text(encoding="utf-8"))
    if "worlds_sha256" in report and report["worlds_sha256"] != digest(HARD_WORLDS_PATH):
        raise ValueError("pilot report evaluated a different hard suite")
    runs = [run for run in report["runs"] if run["name"].rsplit("_s", 1)[0] == condition]
    samplers = {run["sampler"] for run in runs}
    if len(samplers) != 1:
        raise ValueError(f"{condition}: expected one sampler in the pilot results")

    worlds = load_suite(WORLD_SUITE)
    feasible_count = sum(world.scenario.feasible_by_construction for world in worlds)
    rows = []
    for run in sorted(runs, key=lambda item: item["seed"]):
        rescues = run["feasible_rescues"]
        metrics = run["evaluation"]
        salvage = metrics["infeasible_salvage"]
        if (run["feasible_episodes"] != feasible_count or
                run["infeasible_episodes"] != len(worlds) - feasible_count or
                not isinstance(rescues, int) or not 0 <= rescues <= feasible_count or
                not math.isclose(metrics["feasible_completion"], rescues / feasible_count) or
                not 0 <= salvage <= 1):
            raise ValueError(f"{run['name']}: invalid hard-suite pilot metrics")
        rows.append({"seed": run["seed"], "feasible_rescues": rescues,
                     "infeasible_salvage": salvage, "source_revision": run["source_revision"]})

    require_pilot_screen(condition, rows)
    screen = {"condition": condition, "summary_sha256": digest(path), "sampler": next(iter(samplers)),
              "seeds": rows}
    if screen["sampler"] == "scout_demonstration":
        weights = {run["configuration"]["rescue_weight"] for run in runs}
        if len(weights) != 1:
            raise ValueError("demonstration pilot must use matching action weights")
        screen["rescue_weight"] = next(iter(weights))
    return screen


def prepare_plan(config_path: Path, *, steps: int, probe_every: int, threads: int,
                 ablation: str, screen: dict | None, recipe: str = "samplers") -> dict:
    if min(steps, probe_every, threads) < 1:
        raise ValueError("steps, probe interval, and threads must be positive")
    method = screen["sampler"] if screen else "teacher_fbc_retained"
    if recipe == "imitation":
        if screen and (method != "scout_demonstration" or screen["rescue_weight"] != 1.0):
            raise ValueError("the imitation comparison requires the qualified equal-weight pilot")
        method, ablation = "scout_demonstration", "scout_without_treatment_labels"
    elif method not in SAMPLERS or ablation not in SAMPLERS:
        raise ValueError("method and ablation must be registered samplers")
    if len({"uniform", "teacher_p", method, ablation}) != len(CONDITIONS):
        raise ValueError("the comparison needs four distinct sampler conditions")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.pop("seed", None)
    config.pop("sampler", None)
    config.pop("actor_initialization", None)
    config.update(total_joint_steps=steps, probe_every=probe_every, probe_context_rng=True)
    options = config.setdefault("sampler_options", {})
    options.setdefault("teacher_p", {}).setdefault("sampling_cap", P_CAP)
    for name in (method, ablation):
        if name in ("teacher_fbc_refined", "teacher_fbc_onestep", "teacher_fbc_retained"):
            options.setdefault(name, {}).setdefault("probes_per_context", 4)
    plan = {
        "mode": "final" if screen else "smoke",
        "source_revision": source_revision(),
        "seeds": list(SEEDS),
        "conditions": dict(zip(CONDITIONS, ("uniform", "teacher_p", method, ablation), strict=True)),
        "config": config,
        "threads": threads,
        "evaluation": {"worlds": WORLD_SUITE, "worlds_sha256": digest(HARD_WORLDS_PATH),
                       "seed": EVAL_SEED, "greedy": False, "reporter": "own"},
        "pilot_screen": screen,
    }
    if recipe == "imitation":
        config["scenarios"]["holdout_hard_layouts"] = True
        plan["demonstrations"] = {"epochs": 36 if screen else 1, "validate_every": 4 if screen else 1,
                                  "batch_size": 32, "lr": 0.001}
    return plan


def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text(encoding="utf-8"))
    if set(plan["conditions"]) != set(CONDITIONS) or tuple(plan["seeds"]) != SEEDS:
        raise ValueError("plan must specify four conditions and training seeds 0 through 4")
    if plan["mode"] == "final":
        screen = plan["pilot_screen"]
        if not screen or screen["sampler"] != plan["conditions"]["method"]:
            raise ValueError("a final comparison needs a qualifying pilot for the selected method")
        require_pilot_screen(screen["condition"], screen["seeds"])
    elif plan["mode"] != "smoke" or plan["pilot_screen"] is not None:
        raise ValueError("plan mode must be final or smoke")
    if plan["evaluation"] != {"worlds": WORLD_SUITE, "worlds_sha256": digest(HARD_WORLDS_PATH),
                              "seed": EVAL_SEED, "greedy": False, "reporter": "own"}:
        raise ValueError("plan does not match the frozen hard worlds and evaluation settings")
    return plan


def assignments(plan: dict) -> list[tuple[str, int]]:
    return [(condition, seed) for condition in CONDITIONS for seed in plan["seeds"]]


def run_config(plan: dict, condition: str, seed: int) -> dict:
    return {**plan["config"], "sampler": plan["conditions"][condition], "seed": seed}


def demonstration_config(plan: dict, condition: str, seed: int) -> dict | None:
    if "demonstrations" not in plan or condition not in ("method", "ablation"):
        return None
    return {**plan["demonstrations"], "rescue_weight": 1.0 if condition == "method" else 0.0, "seed": seed}


def run_task(plan_path: Path, output: Path, task: int) -> Path:
    plan = load_plan(plan_path)
    if plan["source_revision"] != source_revision():
        raise ValueError("plan source revision differs from the checkout or source bundle")
    allocated_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated_cpus is not None and plan["threads"] > int(allocated_cpus):
        raise ValueError("plan requests more threads than the Slurm CPU allocation")
    tasks = assignments(plan)
    if not 0 <= task < len(tasks):
        raise ValueError(f"task must be between 0 and {len(tasks) - 1}")
    condition, seed = tasks[task]
    name = f"{condition}_s{seed}"
    output = output.resolve()
    run = output / "runs" / name
    run.mkdir(parents=True, exist_ok=False)
    threads = str(plan["threads"])
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": threads,
           "MKL_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads}

    def execute(module: str, args: list[str], log: str) -> None:
        log_path = run / log
        print(f"{name}: {module} output in {log_path}", flush=True)
        try:
            with log_path.open("w", encoding="utf-8") as stream:
                subprocess.run([sys.executable, "-u", "-m", module, *args], check=True,
                               cwd=output, env=env, stdout=stream, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as error:
            raise ValueError(f"{module} exited with status {error.returncode}. See {log_path}") from error

    checkpoint = run / "checkpoint.pt"
    demo = demonstration_config(plan, condition, seed)
    if demo is None:
        config_path = run / "planned-config.yaml"
        config_path.write_text(yaml.safe_dump(run_config(plan, condition, seed)), encoding="utf-8")
        execute("mappo.train", ["--config", str(config_path), "--run-name", name, "--threads", threads], "training.log")
        training_files = ["config.yaml", "metrics.jsonl"]
    else:
        demo_dir = run / "demonstration"
        flags = [arg for key, value in demo.items() for arg in (f"--{key.replace('_', '-')}", str(value))]
        execute("mappo.demonstration", [*flags, "--out", str(demo_dir), "--threads", threads], "training.log")
        shutil.copyfile(demo_dir / "checkpoint.pt", checkpoint)
        training_files = ["demonstration/config.json", "demonstration/metrics.jsonl"]
    eval_args = ["--policy", "mappo", "--ckpt", str(checkpoint), "--worlds", WORLD_SUITE, "--seed", str(EVAL_SEED)]
    evaluate_path = run / "eval.json"
    trace_path = run / "final.jsonl"
    execute("eval.run", [*eval_args, "--episodes", "--out", str(evaluate_path)], "evaluation.log")
    execute("eval.trajectory", [*eval_args, "--label", name, "--out", str(trace_path)], "trajectory.log")
    execute("analysis.final_comparison", ["verify-trajectory", str(run)], "replay.log")
    receipt = {"plan_sha256": digest(plan_path),
               "files": {name: digest(run / name) for name in
                         ["checkpoint.pt", "eval.json", "final.jsonl", *training_files]}}
    temporary = run / "complete.json.tmp"
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
    temporary.replace(run / "complete.json")
    return run


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="freeze the run design")
    mode = prepare.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot-summary", type=Path)
    prepare.add_argument("--pilot-condition")
    prepare.add_argument("--ablation", choices=tuple(SAMPLERS))
    prepare.add_argument("--recipe", choices=("samplers", "imitation"), default="samplers")
    prepare.add_argument("--config", type=Path, default=REPO / "configs" / "mappo_8x8.yaml")
    prepare.add_argument("--steps", type=int)
    prepare.add_argument("--probe-every", type=int)
    prepare.add_argument("--threads", type=int, default=4)
    prepare.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("run", help="train and evaluate one task index")
    run.add_argument("plan", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("task", type=int)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            print(f"Completed {run_task(args.plan, args.output, args.task)}")
            return
        if args.pilot_summary and args.pilot_condition is None:
            parser.error("a final plan requires --pilot-condition")
        if args.pilot_summary and args.recipe == "samplers" and args.ablation is None:
            parser.error("a sampler comparison requires --ablation")
        screen = pilot_screen(args.pilot_summary, args.pilot_condition) if args.pilot_summary else None
        default_steps = IMITATION_BUDGET if args.recipe == "imitation" else (2_000 if args.smoke else DEFAULT_BUDGET)
        steps = args.steps if args.steps is not None else default_steps
        probe_every = args.probe_every if args.probe_every is not None else (500 if args.smoke else DEFAULT_PROBE_INTERVAL)
        plan = prepare_plan(args.config, steps=steps, probe_every=probe_every, threads=args.threads,
                            ablation=args.ablation or "teacher_fbc_onestep", screen=screen, recipe=args.recipe)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"Prepared {len(assignments(plan))} {plan['mode']} tasks in {args.out}")
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
