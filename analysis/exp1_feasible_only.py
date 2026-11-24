"""Exp 1: does seeing impossible missions teach MAPPO to give up on rescue?

Compares the proposal's condition F (train on feasible worlds only) with the
uniform 50/50 mix U. Both use the same hard config, seeds, budget and code;
only `scenarios.p_infeasible` differs (0.0 vs 0.5).

  python -m analysis.exp1_feasible_only --out docs/exp1-feasible-only

For each run it reads `metrics.jsonl` (training rollouts) and `eval.json`
(the 90 frozen `hard` worlds), then replays the final checkpoint on the
feasible `hard` worlds to count how far each episode gets toward a rescue:
kit pickup, treatment started, patient carried, patient sheltered.
Writes `summary.json`, `summary.md` and `curves.png` to --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval.policy import MappoPolicy
from eval.run import default_worlds

CONDITIONS = {"F (feasible only)": "exp1_fonly_s{}", "U (50/50 mix)": "exp1_uniform_s{}"}
SEEDS = (0, 1, 2)
MILESTONES = ("kit_pickup", "treatment_started", "patient_carried", "patient_sheltered")


def read_metrics(run: Path) -> list[dict]:
    return [json.loads(line) for line in run.joinpath("metrics.jsonl").read_text().splitlines() if line]


def training_summary(rows: list[dict]) -> dict:
    """Describe how the policy's behaviour changed over training."""
    steps = np.array([r["joint_steps"] for r in rows])
    ticks = np.array([r["episode_ticks"] for r in rows])
    rescue_acts = np.array([r["act_PICKUP"] + r["act_RESCUE"] for r in rows])
    completion = np.array([r["feasible_completion"] for r in rows])
    # "Locked in" = first iteration after which mean episode length stays under 10 ticks,
    # i.e. the team runs straight to shelter every episode.
    short = ticks < 10
    lock = next((i for i in range(len(short)) if short[i:].all()), None)
    return {
        "iterations": len(rows),
        "final_steps": int(steps[-1]),
        "max_train_feasible_completion": float(completion.max()),
        "train_rescues_any": int((completion > 0).sum()),
        "lock_in_steps": None if lock is None else int(steps[lock]),
        "pickup_rescue_action_share_first10": float(rescue_acts[:10].mean()),
        "pickup_rescue_action_share_last10": float(rescue_acts[-10:].mean()),
        "episode_ticks_last10": float(ticks[-10:].mean()),
        "return_last10": float(np.mean([r["return"] for r in rows[-10:]])),
    }


def milestone_rates(checkpoint: Path) -> dict:
    """Replay a trained policy on feasible hard worlds and record rescue progress."""
    return milestone_counts(MappoPolicy.from_checkpoint(str(checkpoint)))


def milestone_counts(policy, repeats: int = 1) -> dict:
    """Run `policy` `repeats` times on every feasible hard world; count episodes reaching each milestone."""
    from coop_rescue import RescueParallelEnv

    worlds = [w for w in default_worlds("hard") if w.scenario.stratum == "F"] * repeats
    counts = dict.fromkeys(MILESTONES, 0)
    for index, world in enumerate(worlds):
        torch.manual_seed(index)
        env = RescueParallelEnv()
        obs, _ = env.reset(seed=world.seed, options={"scenario": world.scenario})
        policy.reset(env)
        seen = set()
        while not env.done:
            actions, report = policy.act(env, obs)
            obs, *_ = env.step(actions, report=report)
            if env.kit_pos is None:
                seen.add("kit_pickup")
            if env.treatment > 0 or env.kit_consumed:
                seen.add("treatment_started")
            if env.kit_consumed:
                seen.add("patient_carried")
            if env.patient_state == "sheltered":
                seen.add("patient_sheltered")
        for name in seen:
            counts[name] += 1
    return {"feasible_worlds": len(worlds), **counts}


def exploration_baseline(repeats: int = 10) -> dict:
    """How often does a policy that has learned nothing reach each rescue milestone by chance?

    `untrained` is the step-0 MAPPO actor (random weights, i.e. where training starts);
    `uniform_random` picks uniformly among legal actions.
    """
    from eval.policy import RandomPolicy

    out = {}
    for seed in SEEDS:
        out[f"untrained_s{seed}"] = milestone_counts(MappoPolicy.untrained(seed=seed), repeats)
    out["uniform_random"] = milestone_counts(RandomPolicy(seed=0), repeats)
    return out


def pick_checkpoint(run: Path, at_steps: float) -> Path:
    """The last periodic `checkpoint_<steps>.pt` with steps <= at_steps."""
    found = sorted((int(p.stem.split("_")[1]), p) for p in run.glob("checkpoint_*.pt"))
    eligible = [p for steps, p in found if steps <= at_steps]
    if not eligible:
        raise FileNotFoundError(f"{run}: no checkpoint at or below {at_steps:,.0f} steps")
    return eligible[-1]


def score_hard(checkpoint: Path) -> dict:
    """Same scoring as `python -m eval.run --policy mappo --worlds hard` (seed 0)."""
    from eval.run import evaluate

    return evaluate(MappoPolicy.from_checkpoint(str(checkpoint)), default_worlds("hard"), seed=0)["overall"]


def plot(curves: dict[str, list[list[dict]]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("feasible_completion", "Feasible rescue completion (training)"),
        ("return", "Team return (training)"),
        ("episode_ticks", "Episode length (ticks)"),
        ("act_PICKUP+act_RESCUE", "Share of PICKUP + RESCUE actions"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for (key, title), ax in zip(panels, axes.flat):
        for (label, runs), color in zip(curves.items(), ("#1f77b4", "#d62728")):
            # Each condition is drawn up to its shortest seed, so every band covers all seeds.
            grid = np.linspace(0, min(rows[-1]["joint_steps"] for rows in runs), 400)
            ys = []
            for rows in runs:
                x = np.array([r["joint_steps"] for r in rows])
                if key == "act_PICKUP+act_RESCUE":
                    y = np.array([r["act_PICKUP"] + r["act_RESCUE"] for r in rows])
                else:
                    y = np.array([r[key] for r in rows], dtype=float)
                ys.append(np.interp(grid, x, y))
            ys = np.array(ys)
            ax.plot(grid, ys.mean(0), color=color, label=label)
            ax.fill_between(grid, ys.min(0), ys.max(0), color=color, alpha=0.2)
        ax.set_title(title, fontsize=10)
        ax.set_xscale("symlog", linthresh=2e4)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Joint environment steps (log scale)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Exp 1: MAPPO trained on feasible worlds only (F) vs 50/50 mix (U); 3 seeds, band = min-max")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--at-steps", type=float, default=None,
                        help="score the last periodic checkpoint at or below this many joint steps "
                             "(e.g. 5e5) instead of the final checkpoint and its eval.json")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    result, curves = {}, {}
    for label, pattern in CONDITIONS.items():
        result[label], curves[label] = [], []
        for seed in SEEDS:
            run = args.runs / pattern.format(seed)
            rows = read_metrics(run)
            if args.at_steps is None:
                checkpoint = run / "checkpoint.pt"
                ev = json.loads(run.joinpath("eval.json").read_text())["overall"]
            else:
                checkpoint = pick_checkpoint(run, args.at_steps)
                ev = score_hard(checkpoint)
                ckpt_steps = int(checkpoint.stem.split("_")[1])
                rows = [r for r in rows if r["joint_steps"] <= ckpt_steps]
            curves[label].append(rows)
            result[label].append({
                "seed": seed, "run": run.name, "checkpoint": checkpoint.name,
                "eval_hard": {k: ev.get(k) for k in (
                    "feasible_completion", "infeasible_salvage", "mobile_deaths", "return",
                    "unsupported_infeasible", "diagnosis_recall_I")},
                "training": training_summary(rows),
                "final_policy_milestones_F": milestone_rates(checkpoint),
            })
    result["exploration_baseline"] = exploration_baseline()
    args.out.joinpath("summary.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(curves, args.out / "curves.png")

    lines = ["| Condition | Seed | Eval F-completion | Eval I-salvage | Eval return | Max train F-completion | "
             "Locked into evacuation at | Final kit pickups (of F worlds) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, runs in result.items():
        if label == "exploration_baseline":
            continue
        for r in runs:
            e, t, m = r["eval_hard"], r["training"], r["final_policy_milestones_F"]
            salvage = "—" if e["infeasible_salvage"] is None else f"{e['infeasible_salvage']:.1%}"
            lock = "never" if t["lock_in_steps"] is None else f"{t['lock_in_steps']:,} steps"
            lines.append(f"| {label} | {r['seed']} | {e['feasible_completion']:.1%} | {salvage} | "
                         f"{e['return']:.2f} | {t['max_train_feasible_completion']:.1%} | {lock} | "
                         f"{m['kit_pickup']}/{m['feasible_worlds']} |")
    lines += ["", "Chance of reaching each rescue stage with no learning (feasible hard worlds, 10 repeats each):", "",
              "| Policy | Episodes | Kit pickup | Treatment started | Patient carried | Patient sheltered |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, m in result["exploration_baseline"].items():
        lines.append(f"| {name} | {m['feasible_worlds']} | " + " | ".join(
            f"{m[k]} ({m[k] / m['feasible_worlds']:.1%})" for k in MILESTONES) + " |")
    args.out.joinpath("summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
