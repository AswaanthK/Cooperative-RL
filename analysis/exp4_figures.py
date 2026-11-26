"""Render paper figures 2–4 from the frozen per-seed scores."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analysis.publication_report import _save_figure

RESCUE = "feasible_rescue"
SALVAGE = "infeasible_salvage"
METHODS = {
    "start": ("Faster-scout imitation", "#0072B2", "o"),
    "plain_rl_long": ("Plain PPO fine-tune", "#D55E00", "x"),
    "demo_only_long": ("Anchored PPO", "#007F5F", "D"),
    "demo_sil": ("Anchored PPO + SIL", "#924896", "^"),
    "demo_sil_strong": ("Anchored PPO + strong SIL", "#924896", "v"),
    "demo_varied_long": ("Uniform layout sampling", "#6A5D4D", "p"),
    "teacher_d_layouts": ("Teacher D layouts", "#556270", "P"),
    "transfer_bc": ("Multi-layout imitation", "#835000", "h"),
    "transfer_sil": ("Multi-layout anchor + SIL", "#B43264", "*"),
    "exp3_demo": ("Anchored PPO (500k)", "#368471", "+"),
    "exp3_demo_varied": ("Uniform layouts (500k)", "#6A5D4D", "d"),
    "exp3_demo_varied_both": ("Varied demos and layouts (500k)", "#5E554F", "H"),
}
PUBLICATION = [
    ("confirmation", "uniform", "Uniform MAPPO", "#D55E00", "s"),
    ("confirmation", "teacher_p", "Teacher P MAPPO", "#B35D20", "v"),
    ("long", "uniform", "2M uniform MAPPO", "#D55E00", "P"),
    ("confirmation", "scout_imitation", "Scout imitation", "#0072B2", "<"),
    ("confirmation", "no_treatment_labels", "Imitation without treatment labels", "#5683A0", ">"),
    ("rules", "always_evacuate", "Always evacuate", "#555555", "o"),
    ("rules", "fixed_retreat", "Fixed retreat", "#555555", "<"),
    ("rules", "scout_rule", "Scout rule", "#555555", "^"),
    ("rules", "faster_scout_rule", "Faster scout rule", "#353535", "D"),
    ("rules", "oracle", "Oracle", "#252525", "*"),
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_scores(directory: Path) -> dict:
    by_method = defaultdict(dict)
    for path in sorted(directory.glob("*_s*.json")):
        match = re.fullmatch(r"(.+)_s(\d+)", path.stem)
        if match:
            name, seed = match.groups()
            by_method[name][int(seed)] = load_json(path)
    return dict(by_method)


def seed_rescue(scores: dict, out: Path) -> None:
    names = ("start", "plain_rl_long", "demo_only_long", "demo_sil")
    seeds = sorted(scores["start"])
    values = {name: {seed: 100 * row["publication"]["nominal"][RESCUE]
                     for seed, row in scores[name].items()} for name in names}
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, seed in enumerate(seeds):
        matched = [values[name][seed] for name in names if seed in values[name]]
        ax.vlines(i, min(matched), max(matched), color="#D8DEE4", lw=1.1, zorder=1)
    for offset, name in zip((-0.21, -0.07, 0.07, 0.21), names, strict=True):
        label, color, marker = METHODS[name]
        valid = [(i + offset, values[name][s]) for i, s in enumerate(seeds) if s in values[name]]
        x, y = zip(*valid)
        ax.scatter(x, y, marker=marker, color=color, s=37, linewidths=1.3,
                   label=f"{label} ({len(valid)} seeds)", zorder=3)
    ax.set(title="Rescue on the nominal layout", xlabel="Training seed", ylabel="Feasible rescue completion (%)",
           ylim=(-4, max(84, 4 + max(max(rates.values()) for rates in values.values()))),
           xticks=range(len(seeds)), xticklabels=seeds)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False)
    _save_figure(fig, out, "figure-2-rescue-by-seed")
    plt.close(fig)


def scatter_panel(ax, points: list, title: str) -> None:
    overlaps = Counter((round(x, 6), round(y, 6)) for x, y, *_ in points)
    for x, y, label, color, marker in points:
        ax.scatter(x, y, color=color, marker=marker, s=44, linewidths=1.2, label=label, zorder=3)
    if overlaps[(100.0, 0.0)] > 1:
        ax.annotate(f"{overlaps[(100.0, 0.0)]} methods overlap", xy=(100, 0), xytext=(-18, 31),
                    textcoords="offset points", ha="right", fontsize=8, color="#454D55",
                    arrowprops={"arrowstyle": "-", "color": "#9CA3AF"})
    ax.axvline(95, color="#9CA3AF", linestyle="--", lw=0.9, zorder=1)
    ax.set(title=title, ylim=(-5, 105), xlabel="Infeasible mobile salvage (%)")
    ax.grid(alpha=0.22, zorder=0)


def hard_points(root: Path) -> list:
    comparison = load_json(root / "t49-t50/comparison-results.json")["conditions"]
    methods = [
        ("uniform", "Uniform MAPPO", "#D55E00", "s"),
        ("p", "Teacher P MAPPO", "#B35D20", "v"),
        ("method", "Scout imitation", "#0072B2", "<"),
        ("ablation", "Imitation without treatment labels", "#5683A0", ">"),
    ]
    groups = [(label, color, marker, [row["metrics"] for row in comparison[name]["runs"]])
              for name, label, color, marker in methods]
    feasible = load_json(root / "exp1-feasible-only/at-500k/summary.json")["F (feasible only)"]
    groups.append(("Feasible-only MAPPO", "#79603D", "P", [run["eval_hard"] for run in feasible]))
    pilot = load_json(root / "t45-refined/confirmation-summary.json")["runs"]
    retention = load_json(root / "t45-retention/retention-summary.json")["runs"]
    for condition in ("refined_tuned", "refined", "onestep", "retained"):
        rows = [row["evaluation"] for row in (*pilot, *retention) if row["name"].rsplit("_s", 1)[0] == condition]
        groups.append(("Feasibility-boundary curricula", "#007F5F", "p", rows))
    return [(100 * mean(row[SALVAGE] for row in rows), 100 * mean(row["feasible_completion"] for row in rows),
             label, color, marker) for label, color, marker, rows in groups]


def rescue_salvage(scores: dict, root: Path, out: Path) -> None:
    publication = load_json(root / "publication-study/publication-results.json")["results"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 5.4), sharey=True)
    lower_xlim = 62.0
    for suite, ax in zip(("nominal", "shifted"), axes[:2], strict=True):
        points = []
        for phase, method, label, color, marker in PUBLICATION:
            stats = publication[phase][method][suite]["statistics"]
            points.append((100 * stats[SALVAGE]["mean"], 100 * stats["feasible_completion"]["mean"],
                           label, color, marker))
        for name, (label, color, marker) in METHODS.items():
            if name in scores:
                runs = [row["publication"][suite] for row in scores[name].values()]
                points.append((100 * mean(r[SALVAGE] for r in runs), 100 * mean(r[RESCUE] for r in runs),
                               label, color, marker))
        scatter_panel(ax, points, f"{suite.capitalize()} layout")
        lower_xlim = min(lower_xlim, min(x for x, *_ in points) - 4)
    scatter_panel(axes[2], hard_points(root), "Earlier hard suite")
    for ax in axes[:2]:
        ax.set_xlim(lower_xlim, 103)
    axes[2].set(xlim=(93, 102), xticks=(94, 96, 98, 100))
    axes[0].set_ylabel("Feasible rescue completion (%)")
    legend = {}
    for ax in (axes[0], axes[2]):
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles, strict=True))
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncols=4, frameon=False, fontsize=7.5)
    fig.subplots_adjust(bottom=0.34, wspace=0.13)
    _save_figure(fig, out, "figure-3-rescue-and-salvage")
    plt.close(fig)


def layout_scores(run: dict, suite: str, metric: str) -> float | None:
    if suite in ("nominal", "shifted"):
        return run["publication"][suite][metric]
    if "layouts" in run:
        held_out = [scores[metric] for name, scores in run["layouts"].items() if name != "nominal"]
        if len(held_out) != 6:
            raise ValueError("held-out placement means require all six placements")
        return mean(held_out)
    return None


def transfer(scores: dict, out: Path) -> None:
    order = ("demo_only_long", "demo_sil", "exp3_demo", "exp3_demo_varied", "exp3_demo_varied_both",
             "demo_varied_long", "teacher_d_layouts", "transfer_bc", "transfer_sil")
    names = [name for name in order if name in scores]
    keys = (RESCUE, SALVAGE)
    colors = ("#0072B2", "#007F5F")
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.1 + 0.25 * len(names)), sharex=True, sharey=True)
    panels = (("nominal", "Nominal layout"), ("shifted", "Shifted layout"), ("held_out", "Six unseen placements"))
    for (suite, title), ax in zip(panels, axes, strict=True):
        for i, name in enumerate(names):
            for offset, metric, color, marker in zip((-0.13, 0.13), keys, colors, ("D", "o"), strict=True):
                raw = [layout_scores(row, suite, metric) for row in scores[name].values()]
                values = [100 * value for value in raw if value is not None]
                if not values:
                    ax.text(50, i, "—", ha="center", va="center", color="#68727D")
                    break
                y = i + offset
                ax.scatter(values, [y] * len(values), s=14, color=color, alpha=0.27, linewidths=0)
                ax.scatter(mean(values), y, marker=marker, s=36, color=color, edgecolors="white", lw=0.65)
        ax.set(title=title, xlim=(-4, 104), xticks=(0, 25, 50, 75, 100), xlabel="Percent")
        ax.grid(axis="x", alpha=0.24)
    axes[0].set(yticks=range(len(names)), yticklabels=[METHODS[name][0] for name in names],
                ylim=(len(names) - 0.5, -0.5))
    handles = [Line2D([], [], marker=marker, color=color, linestyle="none", label=label)
               for marker, color, label in zip(("D", "o"), colors, ("Rescue", "Mobile salvage"), strict=True)]
    fig.legend(handles=handles, loc="lower center", ncols=2, frameon=False)
    fig.subplots_adjust(bottom=0.20, wspace=0.14)
    _save_figure(fig, out, "figure-4-layout-transfer")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    parser.add_argument("--out", type=Path, default=Path("docs/exp4-overnight/figures"))
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    scores = load_scores(args.docs / "exp4-overnight")
    early = load_scores(args.docs / "exp3-coach-varied")
    for name in ("demo", "demo_varied", "demo_varied_both"):
        scores[f"exp3_{name}"] = {
            seed: {"publication": {layout: row[layout] for layout in ("nominal", "shifted")},
                   "layouts": {layout: metrics for layout, metrics in row.items() if layout != "checkpoint"}}
            for seed, row in early[name].items()
        }
    args.out.mkdir(parents=True, exist_ok=True)
    seed_rescue(scores, args.out)
    rescue_salvage(scores, args.docs, args.out)
    transfer(scores, args.out)


if __name__ == "__main__":
    main()
