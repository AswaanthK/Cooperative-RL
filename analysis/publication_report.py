"""Verify the held-out rescue study and render seed-paired paper results.

Run ``python -m analysis.publication_report STUDY_ROOT --out REPORT_DIR``.
STUDY_ROOT contains the frozen manifest and completed job directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from .aggregate import BOOTSTRAP_SAMPLES, _aggregate_metrics, _stats

CONFIRMATION = ("uniform", "teacher_p", "scout_imitation", "no_treatment_labels", "faster_scout_imitation")
PILOT = ("scout_imitation", "faster_scout_imitation")
RULES = ("always_evacuate", "fixed_retreat", "scout_rule", "faster_scout_rule", "oracle")
LABELS = {
    "uniform": "Uniform MAPPO",
    "teacher_p": "Teacher P",
    "scout_imitation": "Scout imitation",
    "no_treatment_labels": "Imitation without treatment labels",
    "faster_scout_imitation": "Faster scout imitation",
    "always_evacuate": "Always evacuate",
    "fixed_retreat": "Fixed-time retreat",
    "scout_rule": "Scout rule",
    "faster_scout_rule": "Faster scout rule",
    "oracle": "Privileged oracle",
}
SUITES = ("nominal", "shifted")
SEALS = ("A", "B", "both")
MOBILE_AGENTS = 3
T50_MARGIN = -0.05
GATE_A_TARGET = 0.15
SALVAGE_TARGET = 0.95
MILESTONES = {
    "kit_pickup": "Kit\npickup",
    "treatment_positions": "Treatment\npositions",
    "treatment_start": "Treatment\nstarts",
    "carry": "Carry\nstarts",
    "safe_carry": "Safe carry\nwindow",
    "patient_shelter": "Patient at\nshelter",
    "full_completion": "Full\ncompletion",
}
Slot = tuple[str, str, int | None]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected_jobs(manifest: dict) -> set[Slot]:
    return (
        {("confirmation", condition, seed) for condition in CONFIRMATION for seed in manifest["confirmation_seeds"]}
        | {("pilot", condition, seed) for condition in PILOT for seed in manifest["pilot_seeds"]}
        | {("long", "uniform", seed) for seed in manifest["long_seeds"]}
        | {("rules", condition, None) for condition in RULES}
    )


def _verify_receipt(path: Path, *, final_checkpoints_only: bool = False) -> None:
    files = _read_json(path.with_name("receipt.json"))["sha256"]
    if path.name not in files:
        raise ValueError(f"{path}: receipt must hash the result")
    directory = path.parent.resolve()
    for name, digest in files.items():
        artifact = (directory / name).resolve()
        if not artifact.is_relative_to(directory):
            raise ValueError(f"{path}: artifact is outside its job directory: {name}")
        if (final_checkpoints_only and re.fullmatch(r"runs/policy/checkpoint_\d{9}\.pt", name)
                and not artifact.exists()):
            continue
        if _digest(artifact) != digest:
            raise ValueError(f"{path}: artifact does not match receipt: {name}")


def _verify_cost(path: Path, result: dict, manifest: dict) -> None:
    cost = result["cost"]
    parts = [cost[key] for key in ("expert_steps", "student_steps", "probe_steps")]
    total = cost["joint_steps"]
    if type(total) is not int or any(type(part) is not int or part < 0 for part in parts) or sum(parts) != total:
        raise ValueError(f"{path}: interaction counts do not reconcile")
    phase, condition = result["phase"], result["condition"]
    if phase == "rules":
        if total:
            raise ValueError(f"{path}: rule baseline should have zero training cost")
    elif condition in ("uniform", "teacher_p"):
        if cost["expert_steps"] or not cost["student_steps"] or total < manifest["steps"][phase]:
            raise ValueError(f"{path}: MAPPO did not complete the declared budget")
    elif not cost["expert_steps"] or cost["student_steps"] or total > manifest["steps"][phase]:
        raise ValueError(f"{path}: imitation interaction count differs from the protocol")


def _verify_episodes(path: Path, result: dict, manifest: dict, pair_metadata: dict) -> None:
    phase = result["phase"]
    suites = ("validation",) if phase == "pilot" else SUITES
    draws = (0,) if phase == "rules" else manifest["action_seeds"]
    expected = {
        (suite, pair, seal, draw)
        for suite in suites for pair in manifest["case_ids"][suite] for seal in SEALS for draw in draws
    }
    episodes = result["episodes"]
    actual = {(ep["suite"], ep["pair_id"], ep["seal"], ep["action_seed"]) for ep in episodes}
    if not expected or actual != expected or len(episodes) != len(expected):
        raise ValueError(f"{path}: evaluation episodes do not match the frozen cases and draws")
    for ep in episodes:
        feasible = ep["seal"] != "both"
        counts = (ep["mobile_safe"], ep["mobile_dead"])
        if (
            ep["feasible"] is not feasible
            or any(type(count) is not int or count < 0 for count in counts)
            or sum(counts) > MOBILE_AGENTS
            or ep["full_completion"] and (not feasible or not ep["patient_safe"] or counts[0] != MOBILE_AGENTS)
            or ep["safe_carry"] and ep["carry_tick"] is None
            or not math.isfinite(ep["return"])
        ):
            raise ValueError(f"{path}: inconsistent episode outcome for {ep['pair_id']}")
        if "seal_tick" in ep and "env_seed" in ep:
            key = (ep["suite"], ep["pair_id"])
            values = (ep["seal_tick"], ep["env_seed"])
            if pair_metadata.setdefault(key, values) != values:
                raise ValueError(f"{path}: seal time or environment seed differs within a matched case: {key}")


def load_results(root: Path, manifest: dict, digest: str, *, allow_partial: bool,
                 final_checkpoints_only: bool = False) -> dict[Slot, dict]:
    expected = expected_jobs(manifest)
    runs = {}
    pair_metadata = {}
    for path in sorted((root / "jobs").rglob("result.json")):
        if allow_partial and not path.with_name("receipt.json").is_file():
            continue
        _verify_receipt(path, final_checkpoints_only=final_checkpoints_only)
        result = _read_json(path)
        slot = (result["phase"], result["condition"], result["seed"])
        if slot not in expected or slot in runs:
            raise ValueError(f"{path}: unexpected or duplicate job {slot}")
        if result["manifest_sha256"] != digest or result.get("source_revision") != manifest.get("source_revision"):
            raise ValueError(f"{path}: result belongs to a different manifest")
        _verify_cost(path, result, manifest)
        _verify_episodes(path, result, manifest, pair_metadata)
        runs[slot] = result
    missing = expected - runs.keys()
    if missing and not allow_partial:
        raise ValueError(f"Missing {len(missing)} jobs: {sorted(missing)}")
    return runs


def _milestones(episodes: list[dict]) -> dict:
    counts = {
        milestone: sum(ep[f"{milestone}_tick"] is not None for ep in episodes)
        for milestone in ("kit_pickup", "treatment_positions", "treatment_start", "carry", "patient_shelter")
    }
    counts["safe_carry"] = sum(ep["safe_carry"] for ep in episodes)
    counts["full_completion"] = sum(ep["full_completion"] for ep in episodes)
    delay = [
        ep["carry_tick"] - ep["last_safe_carry_tick"] for ep in episodes
        if ep["carry_tick"] is not None and ep["last_safe_carry_tick"] is not None
        and ep["carry_tick"] > ep["last_safe_carry_tick"]
    ]
    return {
        "episodes": len(episodes),
        "counts": counts,
        "rates": {stage: count / len(episodes) for stage, count in counts.items()},
        "safe_carry_given_carry": counts["safe_carry"] / counts["carry"] if counts["carry"] else None,
        "carries_after_safe_deadline": len(delay),
        "mean_ticks_after_safe_deadline": mean(delay) if delay else None,
    }


def summarize(episodes: list[dict]) -> dict:
    feasible = [ep for ep in episodes if ep["feasible"]]
    infeasible = [ep for ep in episodes if not ep["feasible"]]
    gates = {seal: _milestones([ep for ep in feasible if ep["seal"] == seal]) for seal in SEALS[:2]}
    milestones = _milestones(feasible)
    safe = sum(ep["mobile_safe"] for ep in infeasible)
    return {
        "feasible": len(feasible),
        "infeasible": len(infeasible),
        "infeasible_mobiles_safe": safe,
        "metrics": {
            "feasible_completion": milestones["rates"]["full_completion"],
            "gate_a_completion": gates["A"]["rates"]["full_completion"],
            "gate_b_completion": gates["B"]["rates"]["full_completion"],
            "infeasible_salvage": safe / (MOBILE_AGENTS * len(infeasible)),
            "infeasible_supported_diagnosis": mean(ep["first_supported_infeasible"] is not None for ep in infeasible),
            "unsupported_infeasible_claim": mean(ep["any_unsupported_infeasible"] for ep in episodes),
            "feasible_mobile_deaths": mean(ep["mobile_dead"] for ep in feasible),
            "infeasible_mobile_deaths": mean(ep["mobile_dead"] for ep in infeasible),
            "return": mean(ep["return"] for ep in episodes),
            "safe_carry": milestones["rates"]["safe_carry"],
            "safe_carry_given_carry": milestones["safe_carry_given_carry"],
        },
        "milestones": milestones,
        "gates": gates,
    }


def _group_results(runs: dict[Slot, dict], rng, samples: int) -> dict:
    groups = defaultdict(list)
    for (phase, condition, seed), result in sorted(runs.items()):
        for suite in ("validation",) if phase == "pilot" else SUITES:
            summary = summarize([ep for ep in result["episodes"] if ep["suite"] == suite])
            groups[(phase, condition, suite)].append({"seed": seed, "cost": result["cost"], **summary})

    def stats(rows):
        return {key: asdict(value) for key, value in _aggregate_metrics(rows, rng, samples).items()}

    by_phase = {}
    for (phase, condition, suite), rows in groups.items():
        by_phase.setdefault(phase, {}).setdefault(condition, {})[suite] = {
            "runs": rows,
            "statistics": stats(row["metrics"] for row in rows),
            "gates": {gate: stats(row["gates"][gate]["rates"] for row in rows) for gate in SEALS[:2]},
        }
    return by_phase


def _paired(target: dict, reference: dict, rng, samples: int) -> dict:
    target = {row["seed"]: row["metrics"] for row in target["runs"]}
    reference = {row["seed"]: row["metrics"] for row in reference["runs"]}
    seeds = sorted(target.keys() & reference.keys())
    if not seeds:
        return {"seeds": [], "metrics": {}}
    metrics = {}
    for name in target[seeds[0]]:
        differences = [target[s][name] - reference[s][name] for s in seeds
                       if target[s][name] is not None and reference[s][name] is not None]
        metrics[name] = asdict(_stats(differences, rng, samples))
    return {"seeds": seeds, "metrics": metrics}


def _criterion(group: dict, comparison: dict, complete: bool) -> dict:
    first = comparison["metrics"].get("gate_a_completion", {})
    second = comparison["metrics"].get("gate_b_completion", {})
    lower_a, _ = first.get("ci95") or (None, None)
    min_salvage = min(row["metrics"]["infeasible_salvage"] for row in group["runs"])
    checks = {
        "matched_seed_panel_complete": complete,
        "gate_a_gain_at_least_15_points": first.get("mean") is not None and first["mean"] >= GATE_A_TARGET - 1e-12,
        "gate_a_lower_ci_positive": lower_a is not None and lower_a > 0,
        "every_seed_infeasible_salvage_at_least_95_percent": min_salvage >= SALVAGE_TARGET,
        "gate_b_drop_at_most_five_points": second.get("mean") is not None and second["mean"] >= T50_MARGIN - 1e-12,
    }
    return {"passes": all(checks.values()), "minimum_infeasible_salvage": min_salvage, "checks": checks}


def build_report(root: Path, *, allow_partial: bool = False, samples: int = BOOTSTRAP_SAMPLES,
                 final_checkpoints_only: bool = False) -> dict:
    if samples < 1:
        raise ValueError("bootstrap sample count must be positive")
    path = root / "manifest.json"
    digest = _digest(path)
    manifest = _read_json(path)
    runs = load_results(root, manifest, digest, allow_partial=allow_partial,
                        final_checkpoints_only=final_checkpoints_only)
    rng = np.random.default_rng(0)
    grouped = _group_results(runs, rng, samples)
    final = grouped.get("confirmation", {})
    paired, t50, timing = {}, {}, {}
    contrasts = tuple((condition, "uniform") for condition in CONFIRMATION[1:]) + (
        ("faster_scout_imitation", "scout_imitation"), ("scout_imitation", "no_treatment_labels"),
    )
    for suite in SUITES:
        paired[suite], t50[suite] = {}, {}
        for target, reference in contrasts:
            if target not in final or reference not in final:
                continue
            difference = _paired(final[target][suite], final[reference][suite], rng, samples)
            paired[suite][f"{target}_minus_{reference}"] = difference
            complete = set(difference["seeds"]) == set(manifest["confirmation_seeds"])
            if reference == "uniform" and difference["seeds"]:
                rescue = difference["metrics"]["feasible_completion"]
                t50[suite][target] = {
                    "margin": T50_MARGIN,
                    "passes": rescue["mean"] >= T50_MARGIN - 1e-12 if complete else None,
                    "lower_ci_clears_margin": rescue["ci95"][0] >= T50_MARGIN - 1e-12 if complete and rescue["ci95"] else None,
                }
            if (target, reference) == ("faster_scout_imitation", "scout_imitation"):
                timing[suite] = _criterion(final[target][suite], difference, complete)
        if "uniform" in final and "uniform" in grouped.get("long", {}):
            paired[suite]["uniform_2m_minus_uniform_200k"] = _paired(
                grouped["long"]["uniform"][suite], final["uniform"][suite], rng, samples,
            )

    pilot = grouped.get("pilot", {})
    pilot_paired = _paired(
        pilot["faster_scout_imitation"]["validation"], pilot["scout_imitation"]["validation"], rng, samples,
    ) if all(condition in pilot for condition in PILOT) else None
    expected = expected_jobs(manifest)
    return {
        "manifest_sha256": digest,
        "smoke": manifest.get("smoke", False),
        "steps": manifest["steps"],
        "bootstrap": {"samples": samples, "seed": 0, "unit": "training seed"},
        "completed_jobs": len(runs),
        "expected_jobs": len(expected),
        "evaluation_episodes": sum(len(run["episodes"]) for run in runs.values()),
        "verified_replay_examples": sum(run.get("verified_replay_examples", 0) for run in runs.values()),
        "missing_jobs": sorted(expected - runs.keys()),
        "results": grouped,
        "paired_differences": paired,
        "t50_guardrail": t50,
        "faster_scout_criterion": timing,
        "pilot_paired_differences": pilot_paired,
    }


def _fmt(value: float | None, *, rate: bool = True) -> str:
    if value is None:
        return "—"
    return f"{value:.2%}" if rate else f"{value:.2f}"


def _interval(stats: dict, *, scale: int = 100, signed: bool = False) -> str:
    if stats["mean"] is None:
        return "—"
    fmt = "+.2f" if signed else ".2f"
    text = f"{stats['mean'] * scale:{fmt}}"
    if stats["ci95"] is not None:
        lower, upper = (bound * scale for bound in stats["ci95"])
        text += f" [{lower:{fmt}}, {upper:{fmt}}]"
    return text


def _condition_rows(report: dict, suite: str):
    phases = (("confirmation", CONFIRMATION), ("rules", RULES), ("long", ("uniform",)))
    if suite == "validation":
        phases = (("pilot", PILOT),)
    for phase, conditions in phases:
        for condition in conditions:
            data = report["results"].get(phase, {}).get(condition, {}).get(suite)
            if data:
                label = LABELS[condition]
                if phase == "long":
                    label += " (long smoke run)" if report["smoke"] else " (2M)"
                yield phase, condition, label, data


def _verdict(value: bool | None) -> str:
    return "Pending" if value is None else "Pass" if value else "Fail"


def markdown(report: dict) -> str:
    lines = [
        "# Held-out cooperative rescue results", "",
        f"Verified **{report['completed_jobs']}/{report['expected_jobs']} jobs** against manifest "
        f"`{report['manifest_sha256']}`. They contain {report['evaluation_episodes']:,} evaluation episodes "
        f"and {report['verified_replay_examples']:,} verified replay examples.", "",
        "Rates average evaluation worlds and action draws within each training seed. Brackets show 95% percentile "
        f"intervals from {report['bootstrap']['samples']:,} bootstrap draws of training seeds. "
        "Rule baselines are deterministic and have no seed interval. Rates in aggregate tables are percentages, "
        "and paired changes in rates are percentage points.", "",
        "Safe carry window rates use all feasible episodes as the denominator. Conditional rates use episodes with "
        "a carry, leaving seeds with zero carries out of that estimate.", "",
    ]
    if report["missing_jobs"]:
        lines += ["**Partial report.** Missing jobs remain in the JSON report.", ""]
    if report["smoke"]:
        lines += ["**Smoke run.** The results verify the analysis pipeline on shortened training and evaluation.", ""]
    for suite in (*SUITES, "validation"):
        rows = list(_condition_rows(report, suite))
        if not rows:
            continue
        label = "Three-seed validation pilot" if suite == "validation" else f"{suite.capitalize()} test suite"
        lines += [
            f"## {label}", "",
            "| Condition | Seeds | Feasible rescue | Gate A sealed | Gate B sealed | Infeasible mobile salvage | "
            "Feasible arrivals in safe carry window | Safe window among carries |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, _, label, data in rows:
            stats = data["statistics"]
            metrics = ("feasible_completion", "gate_a_completion", "gate_b_completion", "infeasible_salvage",
                       "safe_carry", "safe_carry_given_carry")
            n = len(data["runs"]) if data["runs"][0]["seed"] is not None else "Rule"
            lines += [f"| {label} | {n} | " + " | ".join(_interval(stats[key]) for key in metrics) + " |"]
        lines += [
            "", "| Condition | Supported infeasibility diagnosis | Unsupported infeasibility claims | "
            "Feasible mobile deaths per episode | Infeasible mobile deaths per episode | Mean return |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, _, label, data in rows:
            metrics = data["statistics"]
            values = [
                _interval(metrics[key], scale=scale) for key, scale in (
                    ("infeasible_supported_diagnosis", 100), ("unsupported_infeasible_claim", 100),
                    ("feasible_mobile_deaths", 1), ("infeasible_mobile_deaths", 1), ("return", 1),
                )
            ]
            lines += [f"| {label} | " + " | ".join(values) + " |"]
        differences = report["paired_differences"].get(suite, {})
        if suite == "validation" and report["pilot_paired_differences"]:
            differences = {"faster_scout_imitation_minus_scout_imitation": report["pilot_paired_differences"]}
        if differences:
            lines += [
                "", "| Paired comparison | Seeds | Feasible rescue | Gate A sealed | Gate B sealed | Infeasible salvage |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for name, result in differences.items():
                if not result["seeds"]:
                    continue
                target, reference = name.split("_minus_")
                title = f"{LABELS.get(target, 'Uniform MAPPO (2M)')} − {LABELS.get(reference, 'Uniform MAPPO (200k)')}"
                metrics = ("feasible_completion", "gate_a_completion", "gate_b_completion", "infeasible_salvage")
                lines += [f"| {title} | {len(result['seeds'])} | " + " | ".join(
                    _interval(result["metrics"][key], signed=True) for key in metrics) + " |"]
        guardrail = report["t50_guardrail"].get(suite, {})
        if guardrail:
            lines += [
                "", "The T50 rescue guardrail allows a 5-point feasible rescue drop relative to uniform MAPPO.", "",
                "| Policy | Point estimate meets margin | Lower confidence bound meets margin |",
                "| --- | --- | --- |",
            ]
            for condition, check in guardrail.items():
                lines += [f"| {LABELS[condition]} | {_verdict(check['passes'])} | "
                          f"{_verdict(check['lower_ci_clears_margin'])} |"]
        criterion = report["faster_scout_criterion"].get(suite)
        if criterion:
            checks = criterion["checks"]
            passes = criterion["passes"] if checks["matched_seed_panel_complete"] else None
            lines += [
                "", f"**Faster scout improvement criterion** — {_verdict(passes)}. "
                f"Minimum infeasible salvage across faster scout seeds was {criterion['minimum_infeasible_salvage']:.2%}.",
                "", "| Requirement | Outcome |", "| --- | --- |",
                f"| Gate A gain of at least 15 points | {_verdict(checks['gate_a_gain_at_least_15_points'])} |",
                f"| Positive lower confidence bound for Gate A gain | {_verdict(checks['gate_a_lower_ci_positive'])} |",
                f"| At least 95% infeasible salvage per seed | {_verdict(checks['every_seed_infeasible_salvage_at_least_95_percent'])} |",
                f"| At most a 5-point Gate B drop | {_verdict(checks['gate_b_drop_at_most_five_points'])} |",
            ]
        lines += [
            "", "### Per-seed outcomes and interaction counts", "",
            "| Condition | Seed | Gate A rescues | Gate B rescues | Infeasible mobile salvage | "
            "Expert | Student | Probe | Total |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, _, label, data in rows:
            for run in data["runs"]:
                seed = run["seed"] if run["seed"] is not None else "—"
                rescues = [f"{gate['counts']['full_completion']}/{gate['episodes']}" for gate in run["gates"].values()]
                cost = [f"{run['cost'][key]:,}" for key in ("expert_steps", "student_steps", "probe_steps", "joint_steps")]
                lines += [f"| {label} | {seed} | " + " | ".join(
                    [*rescues, _fmt(run["metrics"]["infeasible_salvage"]), *cost]) + " |"]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def plot_figures(report: dict, out: Path) -> None:
    if not (report["results"].keys() & {"confirmation", "rules", "long"}):
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip((*CONFIRMATION, *RULES), plt.get_cmap("tab10").colors, strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    minimum = 95
    for suite, ax in zip(SUITES, axes, strict=True):
        evacuation_points = 0
        for phase, condition, label, data in _condition_rows(report, suite):
            x, y = [data["statistics"][name] for name in ("infeasible_salvage", "feasible_completion")]
            a, b = 100 * x["mean"], 100 * y["mean"]
            evacuation_points += int(a == 100 and b == 0)
            lo_x, hi_x = x["ci95"] or (x["mean"], x["mean"])
            lo_y, hi_y = y["ci95"] or (y["mean"], y["mean"])
            minimum = min(minimum, 100 * lo_x)
            marker = "*" if condition == "oracle" else "s" if condition in RULES else "D" if phase == "long" else "o"
            ax.errorbar(a, b, xerr=[[max(0, a - 100 * lo_x)], [max(0, 100 * hi_x - a)]],
                        yerr=[[max(0, b - 100 * lo_y)], [max(0, 100 * hi_y - b)]],
                        fmt=marker, color=colors[condition], capsize=3, ms=7, label=label)
        ax.axvline(95, color="0.5", linewidth=1, linestyle="--")
        if evacuation_points > 1:
            ax.annotate(f"{evacuation_points} policies overlap", xy=(100, 0), xytext=(-17, 20),
                        textcoords="offset points", ha="right", fontsize=8, color="0.3",
                        arrowprops={"arrowstyle": "-", "color": "0.4"})
        ax.set(ylim=(-2, 102), title=f"{suite.capitalize()} test suite",
               xlabel="Infeasible mobile salvage (%)")
        ax.grid(alpha=0.25)
    axes[0].set_xlim(max(0, 10 * math.floor((minimum - 1) / 10)), 102)
    axes[0].set_ylabel("Feasible rescue completion (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, fontsize=8)
    fig.subplots_adjust(bottom=0.29, top=0.91, wspace=0.16)
    _save_figure(fig, out, "rescue-salvage")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex="col", sharey=True)
    for row, suite in zip(axes, SUITES, strict=True):
        for ax, gate in zip(row, SEALS[:2], strict=True):
            for phase, condition, label, data in _condition_rows(report, suite):
                if condition in {"always_evacuate", "fixed_retreat", "oracle"} or phase == "long":
                    continue
                stats = data["gates"][gate]
                rates = [100 * stats[stage]["mean"] for stage in MILESTONES]
                linestyle = "--" if condition in RULES else "-"
                ax.plot(range(len(rates)), rates, marker="o", markersize=3.5, linestyle=linestyle,
                        color=colors[condition], label=label)
            ax.set(title=f"{suite.capitalize()} · Gate {gate} sealed", ylim=(-2, 102),
                   xticks=range(len(MILESTONES)), xticklabels=MILESTONES.values())
            ax.tick_params(axis="x", labelsize=8)
            ax.grid(axis="y", alpha=0.25)
        row[0].set_ylabel("Share of feasible episodes (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, fontsize=8)
    fig.subplots_adjust(bottom=0.23, top=0.94, hspace=0.31, wspace=0.16)
    _save_figure(fig, out, "rescue-milestones")
    plt.close(fig)


def _save_figure(fig, out: Path, stem: str) -> None:
    for extension in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{extension}", dpi=300, bbox_inches="tight")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true", help="report finished jobs while the study runs")
    parser.add_argument("--final-checkpoints-only", action="store_true",
                        help="allow missing numbered PPO weights in the publication package")
    parser.add_argument("--tables-only", action="store_true", help="skip figure export on compute nodes")
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    args = parser.parse_args(argv)
    try:
        report = build_report(args.study_root, allow_partial=args.allow_partial, samples=args.bootstrap_samples,
                              final_checkpoints_only=args.final_checkpoints_only)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "publication-results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        (args.out / "publication-results.md").write_text(markdown(report), encoding="utf-8")
        if not args.tables_only:
            plot_figures(report, args.out)
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.error("figure export requires Matplotlib. Install it with python -m pip install matplotlib or use --tables-only")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(f"Verified {report['completed_jobs']}/{report['expected_jobs']} jobs and wrote results to {args.out}")


if __name__ == "__main__":
    main()
