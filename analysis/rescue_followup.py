"""Validate the rescue follow-up runs and render the matched layout comparisons."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from analysis.aggregate import BOOTSTRAP_SAMPLES, _aggregate_metrics
from analysis.publication_report import MOBILE_AGENTS, SALVAGE_TARGET, _interval, _paired, summarize
from coop_rescue import AGENT_IDS
from eval.rescue_followup import ACTION_DRAWS, DIAGNOSTIC_LAYOUTS, TEST_LAYOUTS, evaluation_worlds
from scripts.comparison import digest
from scripts.rescue_followup import FIT, ORIGINAL_SEEDS, PILOT_CONDITIONS, PILOT_SEEDS, verify_original

POLICY_LABELS = {
    "saved_actor": "Saved actor",
    "crossing_guard": "Crossing guard",
    "guard_and_retreat": "Guard + retreat",
    "faster_scout": "Original faster scout",
    "shared_staging_scout": "Shared-post scout",
    "faster_nominal_local": "Original teacher / nominal / local",
    "shared_nominal_local": "Shared post / nominal / local",
    "shared_nominal_blueprint": "Shared post / nominal / blueprint",
    "shared_varied_local": "Shared post / varied / local",
    "shared_varied_blueprint": "Shared post / varied / blueprint",
}
LAYOUT_LABELS = {
    "nominal": "Nominal", "kit_only": "Kit only", "patient_only": "Patient only",
    "shifted": "Kit + patient", "upper_kit": "Upper kit", "lower_kit": "Lower kit",
    "novel_layouts": "Five changed placements",
}
DIAGNOSTIC_POLICIES = ("saved_actor", "crossing_guard", "guard_and_retreat")
RULE_POLICIES = ("faster_scout", "shared_staging_scout")
REPLAY_FIELDS = (
    "full_completion", "patient_safe", "mobile_safe", "mobile_dead", "ticks_charged", "carry_tick", "safe_carry",
)


def read_json(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def case_key(row: dict) -> tuple:
    return row["pair_id"], row["seal"], row["action_seed"], row["seal_tick"], row["env_seed"]


@lru_cache(maxsize=None)
def expected_cases(suite: str, layout: str, draws: tuple) -> set[tuple]:
    cases = set()
    for world in evaluation_worlds(suite, layout):
        cfg = world.scenario
        seal = cfg.seals[0] if len(cfg.seals) == 1 else "both"
        cases.update((cfg.pair_id, seal, draw, cfg.seal_tick, world.seed) for draw in draws)
    return cases


def check_cases(rows: list[dict], suite: str, layout: str, draws: tuple) -> None:
    expected = expected_cases(suite, layout, draws)
    if len(rows) != len(expected) or set(map(case_key, rows)) != expected:
        raise ValueError(f"{suite} {layout} does not contain every frozen case and action draw exactly once")


def summarize_layout(rows: list[dict]) -> dict:
    result = summarize(rows)
    late_a = [row for row in rows if row["seal"] == "A" and row["seal_tick"] == 16]
    early_a = [row for row in rows if row["seal"] == "A" and row["seal_tick"] == 12]
    infeasible = [row for row in rows if row["seal"] == "both"]
    result["counts"] = {
        "late_a_trials": len(late_a),
        "late_a_completions": sum(row["full_completion"] for row in late_a),
        "late_a_carry": sum(row["carry_tick"] is not None for row in late_a),
        "late_a_safe_carry": sum(row["safe_carry"] for row in late_a),
        "late_a_one_tick_over": sum(
            row["carry_tick"] is not None and row["last_safe_carry_tick"] is not None
            and row["carry_tick"] == row["last_safe_carry_tick"] + 1 for row in late_a
        ),
        "infeasible_trials_with_patient_side_agent_at_seal": sum(bool(row["patient_side_at_seal"]) for row in infeasible),
        "infeasible_patient_side_agents_at_seal": sum(len(row["patient_side_at_seal"]) for row in infeasible),
        **{f"across_at_seal_{agent}": sum(agent in row["patient_side_at_seal"] for row in infeasible)
           for agent in AGENT_IDS},
        "infeasible_agents_on_gate_at_seal": sum(len(row["on_gate_at_seal"]) for row in infeasible),
        "infeasible_patient_side_agents_at_horizon": sum(len(row["patient_side_at_horizon"]) for row in infeasible),
        "infeasible_unsheltered_alive": sum(MOBILE_AGENTS - row["mobile_safe"] - row["mobile_dead"]
                                           for row in infeasible),
        "infeasible_mobile_deaths": sum(row["mobile_dead"] for row in infeasible),
    }
    result["metrics"].update(
        gate_a_early_completion=mean(row["full_completion"] for row in early_a),
        gate_a_late_completion=mean(row["full_completion"] for row in late_a),
        gate_a_late_safe_carry=mean(row["safe_carry"] for row in late_a),
        infeasible_patient_side_at_seal=mean(bool(row["patient_side_at_seal"]) for row in infeasible),
    )
    return result


def add_panel(groups: dict, scores: dict, policies: tuple, layouts: tuple, *, seed: int | None = None,
              suite: str = "nominal", draws: tuple = ACTION_DRAWS, cost: dict | None = None,
              pool_novel: bool = False) -> None:
    if set(scores) != set(policies):
        raise ValueError("score file contains an unexpected condition")
    for policy in policies:
        if set(scores[policy]) != set(layouts):
            raise ValueError(f"{policy} is missing layouts or includes unexpected layouts")
        for layout in layouts:
            rows = scores[policy][layout]
            check_cases(rows, suite, layout, draws)
            groups[policy][layout].append({"seed": seed, "cost": cost, **summarize_layout(rows)})
        if pool_novel:
            changed = [row for layout in layouts if layout != "nominal" for row in scores[policy][layout]]
            groups[policy]["novel_layouts"].append({"seed": seed, "cost": cost, **summarize_layout(changed)})


def check_replay(row: dict, historical: Path, seed: int) -> int:
    job = historical / "jobs" / "confirmation" / f"faster_scout_imitation_s{seed}"
    result = job / "result.json"
    receipt = read_json(job / "receipt.json")["sha256"]
    if digest(result) != receipt["result.json"] or row["checkpoint_sha256"] != receipt["demonstration/checkpoint.pt"]:
        raise ValueError(f"seed {seed} original result does not match the receipt")
    old = {(ep["suite"], case_key(ep)): ep for ep in read_json(result)["episodes"]}
    reproduced = 0
    for layout in ("nominal", "shifted"):
        for episode in row["conditions"]["saved_actor"][layout]:
            archived = old[layout, case_key(episode)]
            if any(archived[field] != episode[field] for field in REPLAY_FIELDS):
                raise ValueError(f"seed {seed} replay differs for {case_key(episode)} in {layout}")
            reproduced += 1
    return reproduced


def read_pilot(root: Path, condition: str, seed: int, protocol_hash: str, *, guarded: bool) -> tuple[dict, dict]:
    suffix = "_guarded" if guarded else ""
    slot = root / "training" / f"{condition}_s{seed}"
    row = read_json(root / "scores" / f"{condition}{suffix}_s{seed}.json.gz")
    config = read_json(slot / "config.json")
    expected = PILOT_CONDITIONS[condition]
    if (
        row["seed"] != seed or row["condition"] != condition + suffix or row["training_config"] != config
        or config["seed"] != seed or config["condition"] != condition
        or (config["teacher"], config["varied_placements"], config["public_blueprint"]) != expected
        or config["protocol_sha256"] != protocol_hash
        or row["checkpoint_sha256"] != digest(slot / "checkpoint.pt")
    ):
        raise ValueError(f"{condition}{suffix} seed {seed} does not match its checkpoint and frozen config")
    with (slot / "metrics.jsonl").open(encoding="utf-8") as stream:
        metrics = [json.loads(line) for line in stream]
    if [m["epoch"] for m in metrics] != list(range(1, FIT["epochs"] + 1)):
        raise ValueError(f"{condition} seed {seed} has incomplete training metrics")
    return row, {"expert_steps": config["expert_steps"], "student_steps": 0,
                 "validation_steps": metrics[-1]["validation_steps"]}


def collect_stats(groups: dict, rng: np.random.Generator) -> dict:
    report = {}
    for policy, layouts in groups.items():
        report[policy] = {}
        for layout, runs in layouts.items():
            counts = {key: sum(run["counts"][key] for run in runs) for key in runs[0]["counts"]}
            stats = _aggregate_metrics((run["metrics"] for run in runs), rng, BOOTSTRAP_SAMPLES)
            report[policy][layout] = {
                "runs": runs, "counts": counts, "statistics": {key: asdict(value) for key, value in stats.items()},
                "minimum_salvage": min(run["metrics"]["infeasible_salvage"] for run in runs),
                "infeasible_trials": sum(run["infeasible"] for run in runs),
            }
    return report


def differences(groups: dict, comparisons: dict, layouts: tuple, rng: np.random.Generator) -> dict:
    return {
        name: {layout: _paired(groups[target][layout], groups[reference][layout], rng, BOOTSTRAP_SAMPLES)
               for layout in layouts}
        for name, (target, reference) in comparisons.items()
    }


def build_report(root: Path, historical: Path, guarded: tuple[str, ...]) -> dict:
    scores = root / "scores"
    protocol = root / "protocol.json"
    protocol_hash = digest(protocol)
    saved = defaultdict(lambda: defaultdict(list))
    rules = {suite: defaultdict(lambda: defaultdict(list)) for suite in ("nominal", "validation")}
    pilot = defaultdict(lambda: defaultdict(list))
    rng = np.random.default_rng(0)
    reproduced = 0
    for seed in ORIGINAL_SEEDS:
        row = read_json(scores / f"saved_s{seed}.json.gz")
        checkpoint, parent_hash = verify_original(root / "original", seed)
        if row["seed"] != seed or row["checkpoint_sha256"] != digest(checkpoint) or row["parent_manifest_sha256"] != parent_hash:
            raise ValueError(f"seed {seed} diagnosis does not match the archived policy")
        add_panel(saved, row["conditions"], DIAGNOSTIC_POLICIES, DIAGNOSTIC_LAYOUTS, seed=seed)
        reproduced += check_replay(row, historical, seed)
    for suite in rules:
        row = read_json(scores / f"rules_{suite}.json.gz")
        if row["suite"] != suite:
            raise ValueError(f"rule file does not match {suite} split")
        add_panel(rules[suite], row["conditions"], RULE_POLICIES, tuple(TEST_LAYOUTS), suite=suite, draws=(0,))
    for condition in PILOT_CONDITIONS:
        for seed in PILOT_SEEDS:
            row, cost = read_pilot(root, condition, seed, protocol_hash, guarded=False)
            add_panel(pilot, row["conditions"], (condition,), tuple(TEST_LAYOUTS), seed=seed, cost=cost, pool_novel=True)
            if condition in guarded:
                row, cost = read_pilot(root, condition, seed, protocol_hash, guarded=True)
                add_panel(pilot, row["conditions"], (row["condition"],), tuple(TEST_LAYOUTS), seed=seed, cost=cost,
                          pool_novel=True)
    saved = collect_stats(saved, rng)
    pilot = collect_stats(pilot, rng)
    return {
        "protocol_sha256": protocol_hash,
        "source_revision": read_json(protocol)["source_revision"],
        "matched_original_episodes": reproduced,
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": 0, "unit": "training seed"},
        "saved": saved,
        "rule_scores": {suite: collect_stats(group, rng) for suite, group in rules.items()},
        "pilot": pilot,
        "saved_differences": differences(saved, {p: (p, "saved_actor") for p in DIAGNOSTIC_POLICIES[1:]},
                                        DIAGNOSTIC_LAYOUTS, rng),
        "pilot_differences": differences(pilot, {
            "Earlier teacher": ("shared_nominal_local", "faster_nominal_local"),
            "Blueprint with nominal demos": ("shared_nominal_blueprint", "shared_nominal_local"),
            "Blueprint with varied demos": ("shared_varied_blueprint", "shared_varied_local"),
            "Varied demos with local inputs": ("shared_varied_local", "shared_nominal_local"),
            "Varied demos with blueprint": ("shared_varied_blueprint", "shared_nominal_blueprint"),
            **{f"Guard + retreat for {POLICY_LABELS[p]}": (p + "_guarded", p) for p in guarded},
        }, (*TEST_LAYOUTS, "novel_layouts"), rng),
    }


def mean_rate(group: dict, metric: str) -> str:
    return f"{group['statistics'][metric]['mean']:.2%}"


def markdown(report: dict) -> str:
    lines = [
        "# Rescue timing and layout follow-up results", "",
        f"The archived actors reproduced {report['matched_original_episodes']:,} nominal and shifted episodes on "
        "salvage, deaths, rescue, charged ticks and carry milestones. Learned policies use three matched action draws "
        "per world. Rule policies use one. The tables report seed means and the lowest single-seed salvage. "
        "The JSON includes every per-seed outcome and paired intervals.", "",
        "## Archived actors and the crossing intervention", "",
        "| Layout | Policy | Feasible rescue | Infeasible salvage | Minimum salvage | I trials with agent across at seal | Agents across at seal | Agents across at horizon |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for layout in DIAGNOSTIC_LAYOUTS:
        for policy, panels in report["saved"].items():
            group = panels[layout]
            counts = group["counts"]
            lines.append(f"| {LAYOUT_LABELS[layout]} | {POLICY_LABELS[policy]} | "
                         f"{mean_rate(group, 'feasible_completion')} | {mean_rate(group, 'infeasible_salvage')} | "
                         f"{group['minimum_salvage']:.2%} | "
                         f"{counts['infeasible_trials_with_patient_side_agent_at_seal']:,}/{group['infeasible_trials']:,} | "
                         f"{counts['infeasible_patient_side_agents_at_seal']:,} | "
                         f"{counts['infeasible_patient_side_agents_at_horizon']:,} |")
    lines.extend([
        "", "## Scripted staging change", "",
        "| Held-out placement | Rule | Late Gate A rescues | Late Gate A safe carry | Feasible rescue | Infeasible salvage |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for layout in TEST_LAYOUTS:
        for policy, panels in report["rule_scores"]["nominal"].items():
            group = panels[layout]
            counts = group["counts"]
            lines.append(f"| {LAYOUT_LABELS[layout]} | {POLICY_LABELS[policy]} | "
                         f"{counts['late_a_completions']}/{counts['late_a_trials']} | {counts['late_a_safe_carry']} | "
                         f"{mean_rate(group, 'feasible_completion')} | {mean_rate(group, 'infeasible_salvage')} |")
    lines.extend([
        "", "## Matched three-seed imitation pilot", "",
        "| Layout | Training condition | Feasible rescue | Gate A at 12 | Gate A at 16 | Gate B | Infeasible salvage | Minimum salvage | All seeds ≥95% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for layout in (*TEST_LAYOUTS, "novel_layouts"):
        for policy, panels in report["pilot"].items():
            group = panels[layout]
            metrics = [mean_rate(group, m) for m in (
                "feasible_completion", "gate_a_early_completion", "gate_a_late_completion", "gate_b_completion",
                "infeasible_salvage",
            )]
            label = POLICY_LABELS.get(policy, f"{POLICY_LABELS.get(policy.removesuffix('_guarded'))} + guard and retreat")
            verdict = "Yes" if group["minimum_salvage"] >= SALVAGE_TARGET else "No"
            lines.append(f"| {LAYOUT_LABELS[layout]} | {label} | {' | '.join(metrics)} | "
                         f"{group['minimum_salvage']:.2%} | {verdict} |")
    lines.extend([
        "", "### Paired differences", "",
        "Changes are in percentage points with percentile 95% bootstrap intervals over training seeds. "
        "The three-seed intervals describe pilot variability.", "",
        "| Intervention | Layout | Feasible rescue | Late Gate A rescue | Gate B rescue | Infeasible salvage |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for comparisons in (report["saved_differences"], report["pilot_differences"]):
        for label, panels in comparisons.items():
            for layout in (name for name in ("nominal", "shifted", "novel_layouts") if name in panels):
                metrics = panels[layout]["metrics"]
                intervals = [_interval(metrics[m], signed=True) for m in (
                    "feasible_completion", "gate_a_late_completion", "gate_b_completion", "infeasible_salvage",
                )]
                lines.append(f"| {POLICY_LABELS.get(label, label)} | {LAYOUT_LABELS[layout]} | {' | '.join(intervals)} |")
    lines.extend([
        "", "### Training costs", "",
        "The counts cover expert decisions and validation interactions per run. All fits were offline imitation.", "",
        "| Training condition | Seed | Expert decisions | Validation steps | Charged total |",
        "|---|---:|---:|---:|---:|",
    ])
    for policy in PILOT_CONDITIONS:
        for run in report["pilot"][policy]["nominal"]["runs"]:
            expert = run["cost"]["expert_steps"]
            validation = run["cost"]["validation_steps"]
            lines.append(f"| {POLICY_LABELS[policy]} | {run['seed']} | {expert:,} | {validation:,} | {expert + validation:,} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--historical", type=Path, help="verified publication study results (default: ROOT/original)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guarded", nargs="*", choices=tuple(PILOT_CONDITIONS), default=())
    args = parser.parse_args(argv)
    report = build_report(args.root, args.historical or args.root / "original", tuple(args.guarded))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "results.md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
