"""Validate T49 runs and report seed-level estimates and paired T50 contrasts."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from analysis.aggregate import BOOTSTRAP_SAMPLES, _stats, aggregate_runs
from analysis.curriculum_pilot import trajectory_counts
from eval.worlds import load_suite
from scripts.comparison import (
    CONDITIONS, EVAL_SEED, WORLD_SUITE, assignments, demonstration_config, digest, load_plan, run_config,
)

GUARDRAIL = -0.05
METRICS = {
    "infeasible_salvage": ("Infeasible mobile salvage", True),
    "feasible_completion": ("Feasible rescue completion", True),
    "diagnosis_recall_I": ("Supported diagnosis in infeasible worlds", True),
    "unsupported_infeasible": ("Unsupported infeasible reports", True),
    "mobile_deaths": ("Mobile deaths per world", False),
    "return": ("Team return", False),
}
LABELS = {"uniform": "U", "p": "P", "method": "Method", "ablation": "Ablation"}
GATES = {"H-F-A": "Gate A sealed", "H-F-B": "Gate B sealed"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_trajectory(run: Path) -> int:
    evaluation = read_json(run / "eval.json")
    settings = {"worlds": WORLD_SUITE, "seed": EVAL_SEED, "greedy": False,
                "reporter": "own", "policy": "mappo"}
    if any(evaluation[key] != value for key, value in settings.items()):
        raise ValueError(f"{run.name}: evaluation settings differ from the protocol")
    checkpoint = Path(evaluation["ckpt"])
    if (run / "checkpoint.pt").resolve() not in {checkpoint.resolve(), (run / checkpoint).resolve()}:
        raise ValueError(f"{run.name}: evaluation must use the final training checkpoint")
    counts = trajectory_counts(run / "final.jsonl", evaluation, worlds=load_suite(WORLD_SUITE))
    return sum(group["episodes"] for group in counts.values())


def training_cost(run: Path, plan: dict, condition: str, seed: int) -> dict:
    budget = plan["config"]["total_joint_steps"]
    expected_demo = demonstration_config(plan, condition, seed)
    if expected_demo is not None:
        root = run / "demonstration"
        config = read_json(root / "config.json")
        if any(config[key] != value for key, value in expected_demo.items()):
            raise ValueError(f"{run.name}: demonstration configuration differs from plan")
        rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        if [row["epoch"] for row in rows] != list(range(1, config["epochs"] + 1)):
            raise ValueError(f"{run.name}: demonstration training did not finish")
        expert, probes = config["demonstration_steps"], rows[-1]["validation_steps"]
        if not 0 < expert + probes <= budget:
            raise ValueError(f"{run.name}: demonstration decisions and validation exceeded the budget")
        return {"expert_steps": expert, "probe_steps": probes, "rollout_steps": 0,
                "joint_steps": expert + probes, "demonstration_epochs": config["epochs"]}
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    if config != run_config(plan, condition, seed):
        raise ValueError(f"{run.name}: actual training configuration differs from plan")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if not rows or rows[-1]["joint_steps"] < budget or any(row["joint_steps"] >= budget for row in rows[:-1]):
        raise ValueError(f"{run.name}: training did not stop at the planned step budget")
    last = rows[-1]
    probes = last.get("probe_steps", 0)
    cost = {"expert_steps": 0, "probe_steps": probes,
            "rollout_steps": last["joint_steps"] - probes, "joint_steps": last["joint_steps"]}
    if condition == "p":
        cost["sampling_cap"] = last["teacher_sampling_cap"]
        cost["sampling_ranges"] = {
            key: [min(row[key] for row in rows), max(row[key] for row in rows)]
            for key in last if key.startswith("teacher_p_")
        }
    return cost


def load_run(run: Path, plan: dict, plan_sha256: str, condition: str, seed: int) -> dict:
    receipt = read_json(run / "complete.json")
    if receipt["plan_sha256"] != plan_sha256:
        raise ValueError(f"{run.name}: run belongs to a different plan")
    for name, expected in receipt["files"].items():
        if digest(run / name) != expected:
            raise ValueError(f"{run.name}: {name} differs from the verified result")
    costs = training_cost(run, plan, condition, seed)

    evaluation = read_json(run / "eval.json")
    episodes = evaluation["episodes"]
    feasible = [episode for episode in episodes if episode["feasible"]]
    infeasible = [episode for episode in episodes if not episode["feasible"]]
    rescues = sum(episode["full_completion"] for episode in feasible)
    survivors = sum(episode["mobile_safe"] for episode in infeasible)
    metrics = evaluation["overall"]
    if (len(feasible) != 60 or len(infeasible) != 30 or
            not math.isclose(metrics["feasible_completion"], rescues / len(feasible)) or
            not math.isclose(metrics["infeasible_salvage"], survivors / (3 * len(infeasible))) or
            not all(math.isfinite(metrics[key]) for key in METRICS)):
        raise ValueError(f"{run.name}: incomplete or inconsistent evaluation metrics")

    gate_rescues = {gate: sum(ep["full_completion"] for ep in feasible if ep["scenario"] == gate)
                    for gate in GATES}
    return {"seed": seed, "sampler": plan["conditions"][condition], **costs, "rescues": rescues,
            "gate_rescues": gate_rescues, "metrics": metrics}


def paired_differences(method: list[dict], comparison: list[dict], *, samples: int, seed: int) -> dict:
    """Resample matched seed differences. Each seed contributes one value per metric."""
    baseline = {run["seed"]: run for run in comparison}
    matched = {run["seed"]: run for run in method}
    if len(baseline) != len(comparison) or len(matched) != len(method) or baseline.keys() != matched.keys():
        raise ValueError("paired comparisons require exactly one run per matching training seed")
    rng = np.random.default_rng(seed)
    return {
        metric: asdict(_stats([matched[s]["metrics"][metric] - baseline[s]["metrics"][metric]
                              for s in sorted(matched)], rng, samples))
        for metric in METRICS
    }


def guardrail(method_runs: list[dict], completion_delta: dict) -> dict:
    difference = completion_delta["mean"]
    lower = completion_delta["ci95"][0]
    return {"margin": GUARDRAIL, "feasible_completion_delta": difference,
            "passes": difference >= GUARDRAIL or math.isclose(difference, GUARDRAIL),
            "lower_ci_clears_margin": lower >= GUARDRAIL or math.isclose(lower, GUARDRAIL),
            "infeasible_salvage_at_least_95_in_every_method_seed": all(
                run["metrics"]["infeasible_salvage"] >= 0.95 for run in method_runs
            ),
            "method_rescue_seeds": sum(run["rescues"] > 0 for run in method_runs),
            "feasible_completion_improved_over_uniform": difference > 0}


def build_report(plan_path: Path, runs_root: Path, *, samples: int, seed: int) -> dict:
    plan = load_plan(plan_path)
    plan_sha256 = digest(plan_path)
    expected = {f"{condition}_s{train_seed}" for condition, train_seed in assignments(plan)}
    actual = {path.name for path in runs_root.iterdir() if path.is_dir()}
    if expected != actual:
        raise ValueError(f"comparison run directories differ from the plan. "
                         f"Missing {sorted(expected - actual)}. Unexpected {sorted(actual - expected)}.")

    results = {}
    for condition in CONDITIONS:
        runs = [runs_root / f"{condition}_s{train_seed}" for train_seed in plan["seeds"]]
        records = [load_run(run, plan, plan_sha256, condition, train_seed)
                   for run, train_seed in zip(runs, plan["seeds"], strict=True)]
        stats = aggregate_runs(runs, bootstrap_samples=samples, seed=seed)
        results[condition] = {
            "runs": records,
            "overall": {metric: asdict(value) for metric, value in stats["overall"].items()},
            "by_scenario": {world: {metric: asdict(value) for metric, value in metrics.items()}
                            for world, metrics in stats["by_scenario"].items()},
        }
    method_runs = results["method"]["runs"]
    comparisons = {
        other: paired_differences(method_runs, results[other]["runs"], samples=samples, seed=seed)
        for other in ("uniform", "p", "ablation")
    }
    gate_deltas = {
        gate: {
            other: asdict(_stats([(
                method["gate_rescues"][gate] - baseline["gate_rescues"][gate]
            ) / 30 for method, baseline in zip(method_runs, results[other]["runs"], strict=True)],
                np.random.default_rng(seed), samples))
            for other in ("uniform", "p", "ablation")
        } for gate in GATES
    }
    return {"plan": plan, "plan_sha256": plan_sha256, "bootstrap": {"samples": samples, "seed": seed},
            "conditions": results, "method_minus": comparisons, "method_minus_by_gate": gate_deltas,
            "guardrail": guardrail(method_runs, comparisons["uniform"]["feasible_completion"])}


def markdown(report: dict) -> str:
    plan = report["plan"]
    results = report["conditions"]
    title = "T49 and T50 smoke results" if plan["mode"] == "smoke" else "T49 and T50 final comparison"
    lines = [f"# {title}", ""]
    if plan["mode"] == "smoke":
        lines += ["These short runs exercise the comparison and reporting pipeline.", ""]
    planned_steps = plan["config"]["total_joint_steps"]
    if "demonstrations" in plan:
        lines += [
            f"The common interaction ceiling was {planned_steps:,} steps per seed. U and P ran PPO to the ceiling, "
            "with the final rollout and any due probe finishing in full. Method and Ablation finished their fixed "
            "demonstration schedule within the ceiling. Repeated supervised epochs reused the same expert data.",
            "",
            "The method used equal action weights. The ablation removed the direct loss on demonstrated RESCUE "
            "actions while retaining all trajectories and the other action and status supervision.",
            "",
        ]
    else:
        lines += [f"The requested budget was {planned_steps:,} charged joint steps per run.", ""]
    lines += [
        "Each condition used five matched seeds and the same 90 hard worlds at tick zero. "
        f"The tables report sample SD and 95% percentile intervals from {report['bootstrap']['samples']:,} "
        "bootstrap draws of training seeds.",
        "",
        "| Metric | U | P | Method | Ablation |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric, (label, rate) in METRICS.items():
        cells = []
        for condition in CONDITIONS:
            stats = results[condition]["overall"][metric]
            scale, unit = (100, "%") if rate else (1, "")
            lower, upper = stats["ci95"]
            cells.append(f"{scale * stats['mean']:.2f}{unit} ± {scale * stats['std']:.2f} "
                         f"[{scale * lower:.2f}, {scale * upper:.2f}]")
        lines.append("| " + " | ".join([label, *cells]) + " |")

    lines += ["", "| Feasible rescue completion by gate | U | P | Method | Ablation |",
              "|---|---:|---:|---:|---:|"]
    for gate, label in GATES.items():
        cells = []
        for condition in CONDITIONS:
            stats = results[condition]["by_scenario"][gate]["feasible_completion"]
            lower, upper = stats["ci95"]
            cells.append(f"{stats['mean']:.2%} [{lower:.2%}, {upper:.2%}]")
        lines.append("| " + " | ".join([label, *cells]) + " |")

    lines += ["", "| Paired difference | Δ infeasible salvage (pp), 95% CI | Δ feasible completion (pp), 95% CI |",
              "|---|---:|---:|"]
    for other, metrics in report["method_minus"].items():
        cells = []
        for metric in ("infeasible_salvage", "feasible_completion"):
            stats = metrics[metric]
            lower, upper = stats["ci95"]
            cells.append(f"{100 * stats['mean']:+.2f} [{100 * lower:+.2f}, {100 * upper:+.2f}]")
        lines.append("| " + " | ".join([f"Method minus {LABELS[other]}", *cells]) + " |")
    check = report["guardrail"]
    verdict = "passed" if check["passes"] else "failed"
    ci_status = "clears" if check["lower_ci_clears_margin"] else "falls below"
    salvage_verdict = "met" if check["infeasible_salvage_at_least_95_in_every_method_seed"] else "missed"
    lines += [
        "",
        f"The method {verdict} the 5 percentage point feasible-completion guardrail against U. "
        f"The lower bound of the paired 95% interval {ci_status} the margin. "
        f"{check['method_rescue_seeds']} of 5 method seeds rescued at least one patient. "
        f"The method {salvage_verdict} the 95% infeasible salvage target across all seeds.",
        "",
        "| Condition | Seed | A sealed | B sealed | Infeasible salvage | Expert steps | Student steps | Probe steps | Charged steps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        for run in results[condition]["runs"]:
            lines.append(f"| {LABELS[condition]} | {run['seed']} | {run['gate_rescues']['H-F-A']}/30 | "
                         f"{run['gate_rescues']['H-F-B']}/30 | {run['metrics']['infeasible_salvage']:.2%} | "
                         f"{run['expert_steps']:,} | {run['rollout_steps']:,} | "
                         f"{run['probe_steps']:,} | {run['joint_steps']:,} |")
    lines += [
        "",
        "The intervals quantify variation between training seeds on the fixed suite. "
        "With five seeds, interpret the intervals alongside each seed's result and the amount of budget spent on probes.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-trajectory")
    verify.add_argument("run", type=Path)
    report = commands.add_parser("report")
    report.add_argument("plan", type=Path)
    report.add_argument("runs", type=Path)
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--markdown", type=Path, required=True)
    report.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    report.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify-trajectory":
            print(f"Replayed {verify_trajectory(args.run)} hard worlds and matched eval.json")
            return
        result = build_report(args.plan, args.runs, samples=args.bootstrap_samples, seed=args.seed)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        args.markdown.write_text(markdown(result), encoding="utf-8")
        print(f"Wrote {result['plan']['mode']} comparison to {args.markdown}")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
