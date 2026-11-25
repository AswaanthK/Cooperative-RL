"""Validate and report the matched grid-size pilot from saved results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from analysis.aggregate import BOOTSTRAP_SAMPLES
from analysis.publication_report import SALVAGE_TARGET, _interval, _paired
from analysis.rescue_confirmation import verify_panel
from analysis.rescue_followup import collect_stats, mean_rate, read_json, summarize_layout
from eval.grid_size_pilot import GRID_SIZES
from scripts.comparison import digest
from scripts.grid_size_pilot import RULES, SEEDS, checked_worlds, verify_witnesses

STAGES = ("kit_pickup", "treatment_positions", "treatment_start", "carry", "safe_carry", "patient_shelter")


def summarize(episodes: list[dict]) -> dict:
    result = summarize_layout(episodes)
    for stage in STAGES:
        result["metrics"][stage] = result["milestones"]["rates"][stage]
    finished = [ep["patient_shelter_tick"] for ep in episodes if ep["full_completion"]]
    result["metrics"]["patient_arrival_tick"] = mean(finished) if finished else None
    return result


def build_report(root: Path) -> dict:
    protocol = root / "protocol.json"
    plan = read_json(protocol)
    protocol_hash = digest(protocol)
    worlds = {str(size): checked_worlds(plan, size, "test") for size in GRID_SIZES}
    scores = root / "scores"
    actors, rules, costs = {}, {}, []
    draws = tuple(plan["action_draws"])
    for size in map(str, GRID_SIZES):
        run = read_json(scores / f"rules_grid{size}.json.gz")
        if run["grid_size"] != int(size) or run["protocol_sha256"] != protocol_hash or set(run["policies"]) != set(RULES):
            raise ValueError(f"{size}×{size} scripted results do not match the protocol")
        rules[size] = {}
        for label, rows in run["policies"].items():
            verify_panel(rows, worlds[size], (0,))
            verify_witnesses(rows, label)
            rules[size][label] = summarize(rows)
        actors[size] = {test: [] for test in worlds}
        for seed in SEEDS:
            slot = f"grid{size}_s{seed}"
            row = read_json(scores / f"{slot}.json.gz")
            run_dir = root / "training" / slot
            config = read_json(run_dir / "config.json")
            if (row["training_config"] != config or config["grid_size"] != int(size) or config["seed"] != seed
                    or config["protocol_sha256"] != protocol_hash or config["source_revision"] != plan["source_revision"]
                    or row["checkpoint_sha256"] != digest(run_dir / "checkpoint.pt") or row["test_sizes"].keys() != worlds.keys()):
                raise ValueError(f"{slot} does not match its checkpoint and frozen design")
            metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            if [m["epoch"] for m in metrics] != list(range(1, plan["fit"]["epochs"] + 1)):
                raise ValueError(f"{slot} has incomplete training epochs")
            costs.append({"grid_size": int(size), "seed": seed, "expert_steps": config["expert_steps"],
                          "validation_steps": metrics[-1]["validation_steps"]})
            for test, episodes in row["test_sizes"].items():
                verify_panel(episodes, worlds[test], draws)
                actors[size][test].append({"seed": seed, **summarize(episodes)})
    rng = np.random.default_rng(0)
    actors = collect_stats(actors, rng)
    small, large = map(str, GRID_SIZES)
    differences = {}
    for label, target, reference in (
        ("Native size change", (large, large), (small, small)),
        ("Train on 16 instead of 8, test on 16", (large, large), (small, large)),
        ("Train on 16 instead of 8, test on 8", (large, small), (small, small)),
    ):
        differences[label] = _paired(actors[target[0]][target[1]], actors[reference[0]][reference[1]], rng,
                                      BOOTSTRAP_SAMPLES)
    return {"protocol_sha256": protocol_hash, "source_revision": plan["source_revision"],
            "actors": actors, "rules": rules, "paired": differences, "training_costs": costs}


def markdown(report: dict) -> str:
    lines = ["# Matched grid-size pilot results", "",
             "Actor rows show means over three matched training seeds. Each checkpoint drew three sampled action "
             "streams on each held-out world. Salvage is the fraction of mobile agents who reached shelter after a "
             "two-gate closure. The minimum is the worst held-out seed for each cell.", "",
             "| Training grid | Test grid | Rescue | Gate A at 12 | Gate A at 16 | Gate B | Infeasible salvage | Worst seed salvage | All seeds ≥95% |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for train, panels in report["actors"].items():
        for test, group in panels.items():
            rates = [mean_rate(group, m) for m in ("feasible_completion", "gate_a_early_completion",
                                                   "gate_a_late_completion", "gate_b_completion", "infeasible_salvage")]
            minimum = group["minimum_salvage"]
            decision = "Yes" if minimum >= SALVAGE_TARGET else "No"
            lines.append(f"| {train}×{train} | {test}×{test} | {' | '.join(rates)} | {minimum:.2%} | {decision} |")
    lines.extend(["", "## Rescue milestones", "", "The denominator is all feasible trials in each seed.", "",
                  "| Training grid | Test grid | Kit pickup | Treatment positions | Treatment starts | Carry | Safe carry | Patient at shelter |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for train, panels in report["actors"].items():
        for test, group in panels.items():
            rates = " | ".join(mean_rate(group, metric) for metric in STAGES)
            lines.append(f"| {train}×{train} | {test}×{test} | {rates} |")
    lines.extend(["", "## Scripted witnesses", "",
                  "| Grid | Policy | Full rescues | Infeasible agents sheltered | Mean patient arrival tick |",
                  "|---|---|---:|---:|---:|"])
    for size, profiles in report["rules"].items():
        for label, row in profiles.items():
            rescues = row["milestones"]["counts"]["full_completion"]
            lines.append(f"| {size}×{size} | {label} | {rescues} / {row['feasible']} | "
                         f"{row['infeasible_mobiles_safe']} / {3 * row['infeasible']} | "
                         f"{row['metrics']['patient_arrival_tick']:.2f} |")
    lines.extend(["", "## Paired effects", "",
                  "Changes are in percentage points with seed-bootstrap 95% intervals. The intervals describe a three-seed pilot.", "",
                  "| Comparison | Feasible rescue | Gate A | Gate B | Infeasible salvage |",
                  "|---|---:|---:|---:|---:|"])
    for label, row in report["paired"].items():
        rates = " | ".join(_interval(row["metrics"][name], signed=True)
                           for name in ("feasible_completion", "gate_a_completion", "gate_b_completion", "infeasible_salvage"))
        lines.append(f"| {label} | {rates} |")
    lines.extend(["", "## Training costs", "", "| Grid | Seed | Expert decisions | Validation steps |",
                  "|---|---:|---:|---:|"])
    for run in report["training_costs"]:
        size = run["grid_size"]
        lines.append(f"| {size}×{size} | {run['seed']} | {run['expert_steps']:,} | {run['validation_steps']:,} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    report = build_report(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "results.md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
