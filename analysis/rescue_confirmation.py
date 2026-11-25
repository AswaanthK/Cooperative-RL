"""Verify confirmation episodes and compare fire retreat and planned approach."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from analysis.aggregate import BOOTSTRAP_SAMPLES
from analysis.publication_report import SALVAGE_TARGET, _interval, _paired
from analysis.rescue_followup import case_key, collect_stats, mean_rate, read_json, summarize_layout
from eval.publication_worlds import fingerprint
from eval.rescue_confirmation import FRESH_LAYOUTS, LAYOUTS, confirmation_worlds, postseal_carry_bound
from eval.rescue_followup import ACTION_DRAWS
from scripts.comparison import digest
from scripts.rescue_confirmation import ACTOR_POLICIES, RULE_POLICIES, SEEDS, TRAIN_CONDITION

LABELS = {
    "crossing_and_cut_retreat": "Crossing guard and cut retreat",
    "fire_retreat": "Visible-fire retreat",
    "planned_navigation": "Visible-fire retreat and planned navigation",
    "shared_staging": "Shared-post scout",
    "coordinated_staging": "Coordinated-position scout",
}
RESCUE_STAGES = ("kit_pickup", "treatment_positions", "treatment_start", "carry", "patient_shelter")


def response_case(world, draw: int) -> tuple:
    cfg = world.scenario
    seal = cfg.seals[0] if len(cfg.seals) == 1 else "both"
    return cfg.pair_id, seal, draw, cfg.seal_tick, world.seed


def verify_panel(episodes: list[dict], worlds: tuple, draws: tuple[int, ...]) -> None:
    expected = {response_case(world, draw) for world in worlds for draw in draws}
    if len(episodes) != len(expected) or {case_key(ep) for ep in episodes} != expected:
        raise ValueError("evaluation episodes differ from the frozen confirmation cases")


def first_missed_stage(ep: dict) -> str:
    return next((stage for stage in RESCUE_STAGES if ep[f"{stage}_tick"] is None), "mobile_shelter")


def missed_rescues(rows: list[dict], scripted: list[dict]) -> dict:
    successes = {(row["pair_id"], row["seal"]) for row in scripted if row["full_completion"]}
    result = {}
    for gate in ("A", "B"):
        feasible = [ep for ep in rows if ep["seal"] == gate and (ep["pair_id"], gate) in successes]
        missed = [ep for ep in feasible if not ep["full_completion"]]
        result[gate] = {"scripted_successes": len(feasible), "actor_misses": len(missed),
                        "stages": dict(Counter(first_missed_stage(ep) for ep in missed))}
    return result


def build_report(root: Path) -> dict:
    protocol = root / "protocol.json"
    design = read_json(protocol)
    protocol_hash = digest(protocol)
    diagnosis = read_json(root / "diagnosis" / "diagnosis.json.gz")
    saved = read_json(root / "scores" / "rules.json.gz")
    if saved["seed"] is not None or saved["protocol_sha256"] != protocol_hash or tuple(saved["conditions"]) != RULE_POLICIES:
        raise ValueError("rule scores do not match the frozen confirmation")
    worlds = {layout: confirmation_worlds(layout) for layout in LAYOUTS}
    rules = defaultdict(dict)
    bounds = {}
    for layout, cases in worlds.items():
        if design["worlds"][layout]["sha256"] != fingerprint(cases):
            raise ValueError(f"{layout} differs from the frozen confirmation worlds")
        for policy in RULE_POLICIES:
            episodes = saved["conditions"][policy][layout]
            verify_panel(episodes, cases, (0,))
            rules[policy][layout] = [{"seed": None, **summarize_layout(episodes)}]
        representative = {(w.scenario.seals[0], w.scenario.seal_tick): w.scenario for w in cases
                          if len(w.scenario.seals) == 1}
        bounds[layout] = {f"{gate}-{tick}": postseal_carry_bound(cfg)
                          for (gate, tick), cfg in representative.items()}

    actors = defaultdict(lambda: defaultdict(list))
    costs = []
    for seed in SEEDS:
        slot = root / "training" / f"{TRAIN_CONDITION}_s{seed}"
        run = read_json(root / "scores" / f"seed_{seed}.json.gz")
        config = read_json(slot / "config.json")
        if (run["seed"] != seed or config["seed"] != seed or run["protocol_sha256"] != protocol_hash
                or config["protocol_sha256"] != protocol_hash or config != run["training_config"]
                or digest(slot / "checkpoint.pt") != run["checkpoint_sha256"] or tuple(run["conditions"]) != ACTOR_POLICIES):
            raise ValueError(f"seed {seed} does not match the frozen checkpoint")
        metrics = [json.loads(line) for line in (slot / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        if [row["epoch"] for row in metrics] != list(range(1, design["fit"]["epochs"] + 1)):
            raise ValueError(f"seed {seed} is missing training epochs")
        costs.append({"seed": seed, "expert_steps": config["expert_steps"],
                      "validation_steps": metrics[-1]["validation_steps"]})
        for policy in ACTOR_POLICIES:
            for layout, cases in worlds.items():
                episodes = run["conditions"][policy][layout]
                verify_panel(episodes, cases, ACTION_DRAWS)
                scripted = saved["conditions"]["coordinated_staging"][layout]
                actors[policy][layout].append({"seed": seed, **summarize_layout(episodes),
                                               "missed_rescues": missed_rescues(episodes, scripted)})
    rng = np.random.default_rng(0)
    actor_stats = collect_stats(actors, rng)
    contrasts = {label: {layout: _paired(actor_stats[target][layout], actor_stats[reference][layout], rng, BOOTSTRAP_SAMPLES)
                         for layout in LAYOUTS}
                 for label, target, reference in (
                     ("Fire retreat effect", "fire_retreat", "crossing_and_cut_retreat"),
                     ("Navigation effect", "planned_navigation", "fire_retreat"),
                 )}
    passed = {policy: {layout: panels[layout]["minimum_salvage"] >= SALVAGE_TARGET for layout in LAYOUTS}
              for policy, panels in actor_stats.items()}
    return {"source_revision": design["source_revision"], "protocol_sha256": protocol_hash,
            "training_costs": costs, "diagnosis": diagnosis, "timing_bounds": bounds,
            "actors": actor_stats, "rules": collect_stats(rules, rng), "paired": contrasts, "salvage_pass": passed}


def markdown(report: dict) -> str:
    lines = ["# Rescue safety and placement confirmation", "",
             "Actor rows show three-seed means. Each policy uses the same checkpoint and matched action draws "
             "within a seed. Salvage is the share of mobile agents arriving at shelter when both gates seal. "
             "The 95% check applies to every seed in each placement.", "",
             "| Placement | Policy | Feasible rescue | Gate A at 12 | Gate A at 16 | Gate B | I salvage | Worst seed | All seeds ≥95% |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for layout in LAYOUTS:
        placement = layout.replace("_", " ") + (" (fresh)" if layout in FRESH_LAYOUTS else "")
        for policies in (report["actors"], report["rules"]):
            for name, panels in policies.items():
                group = panels[layout]
                values = [mean_rate(group, metric) for metric in (
                    "feasible_completion", "gate_a_early_completion", "gate_a_late_completion", "gate_b_completion",
                    "infeasible_salvage",
                )]
                check = report["salvage_pass"].get(name, {}).get(layout)
                verdict = "—" if check is None else "Yes" if check else "No"
                lines.append(f"| {placement} | {LABELS[name]} | {' | '.join(values)} | {group['minimum_salvage']:.2%} | {verdict} |")
    lines.extend(["", "## Seed-paired effects", "",
                  "Changes are in percentage points. The 95% intervals resample the three training seeds and describe this pilot.", "",
                  "| Change | Placement | Feasible rescue | Gate A rescue | Gate B rescue | I salvage |",
                  "|---|---|---:|---:|---:|---:|"])
    for label, layouts in report["paired"].items():
        for name, comparison in layouts.items():
            intervals = [_interval(comparison["metrics"][key], signed=True) for key in (
                "feasible_completion", "gate_a_completion", "gate_b_completion", "infeasible_salvage",
            )]
            lines.append(f"| {label} | {name.replace('_', ' ')} | {' | '.join(intervals)} |")
    lines.extend(["", "## First missed stage on routes the coordinated scout completes", "",
                  "| Placement | Actor policy | Gate sealed | Misses / eligible trials | Kit | Treatment positions | Treatment start | Carry | Patient shelter | Mobile shelter |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for policy, panels in report["actors"].items():
        for name, group in panels.items():
            for gate in ("A", "B"):
                rows = [row["missed_rescues"][gate] for row in group["runs"]]
                counts = Counter()
                for row in rows:
                    counts.update(row["stages"])
                eligible = sum(row["scripted_successes"] for row in rows)
                misses = sum(row["actor_misses"] for row in rows)
                stages = " | ".join(str(counts[k]) for k in (*RESCUE_STAGES, "mobile_shelter"))
                lines.append(f"| {name.replace('_', ' ')} | {LABELS[policy]} | {gate} | {misses} / {eligible} | {stages} |")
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
