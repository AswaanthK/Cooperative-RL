"""Exp 2: can RL fine-tuning keep (and improve) the rescues learned by imitation?

Starts from the publication study's faster-scout imitation actors (seeds 200-202),
which already beat always-evacuate on team return (33.3 vs 29.7), and continues
training with MAPPO under the publication study's own PPO setup (held-out test
starts excluded, 1/3 infeasible worlds, fixed physical reward).

Run every command from the repository root (checkpoint paths in the configs are relative).

Conditions (identical start weights, seeds 200-204, worlds and budget):
  plain_rl     plain PPO from the imitation actor (Devang's warm-start recipe, lr 1e-4)
  ours         critic warm-up (actor frozen for the first 50k rollout steps), then PPO
               plus a demonstration cross-entropy whose weight decays 1.0 -> 0.1
  warmup_only  ablation: the critic warm-up without the demonstration loss
  demo_only    ablation: the demonstration loss without the critic warm-up
  demo_only_long  demo_only with a 1M-step budget

  python -m scripts.exp2 prepare --out configs/exp2
  python -m mappo.train --config configs/exp2/ours_s200.yaml --run-name exp2_ours_s200 --threads 2
  python -m scripts.exp2 score --runs runs --out docs/exp2-demo-regularized-rl

`score` evaluates each run's final checkpoint, and the untouched starting actor,
on the publication study's held-out nominal and shifted test suites with action
draws 0-2: the same protocol as `docs/publication-study`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import torch
import yaml

MANIFEST = Path("docs/publication-study/manifest.json")
START = "artifacts/paper/checkpoints/publication-study/confirmation/faster_scout_imitation_s{}/checkpoint.pt"
SEEDS = (200, 201, 202, 203, 204)
STEPS = 200_000  # rollout budget per run, the publication study's confirmation budget
CONDITIONS = {
    "plain_rl": {"lr": 0.0001},
    "ours": {
        "lr": 0.0001,
        "critic_warmup_steps": 50_000,
        "demonstrations": {"manifest": MANIFEST.as_posix(), "teacher": "faster_scout", "coef_start": 1.0,
                           "coef_end": 0.1, "decay_steps": 150_000, "episodes_per_minibatch": 8},
    },
    # Ablations: each keeps one of the two ingredients of "ours".
    "warmup_only": {"lr": 0.0001, "critic_warmup_steps": 50_000},
    "demo_only": {
        "lr": 0.0001,
        "demonstrations": {"manifest": MANIFEST.as_posix(), "teacher": "faster_scout", "coef_start": 1.0,
                           "coef_end": 0.1, "decay_steps": 150_000, "episodes_per_minibatch": 8},
    },
    # Longer run of the most stable condition: does RL eventually improve on imitation?
    "demo_only_long": {
        "lr": 0.0001, "total_joint_steps": 1_000_000, "save_every": 50,
        "demonstrations": {"manifest": MANIFEST.as_posix(), "teacher": "faster_scout", "coef_start": 1.0,
                           "coef_end": 0.1, "decay_steps": 150_000, "episodes_per_minibatch": 8},
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(out: Path) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    results = json.loads(Path("docs/publication-study/publication-results.json").read_text(encoding="utf-8"))
    costs = {run["seed"]: run["cost"] for run in
             results["results"]["confirmation"]["faster_scout_imitation"]["nominal"]["runs"]}
    out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        start = Path(START.format(seed))
        for name, overrides in CONDITIONS.items():
            cfg = {**manifest["mappo"], "total_joint_steps": STEPS, "save_every": 25, **overrides,
                   "seed": seed, "sampler": "uniform",
                   "actor_initialization": {
                       # The path is relative to the repo root, so the configs are portable.
                       "checkpoint": start.as_posix(), "sha256": sha256(start),
                       "expert_steps": costs[seed]["expert_steps"],
                       "validation_steps": costs[seed]["probe_steps"],
                       "charge_to_budget": False}}
            path = out / f"{name}_s{seed}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            print(path)


def score_checkpoint(checkpoint: Path, manifest: dict, suites: tuple[str, ...]) -> dict:
    """Seed-level rates on the held-out suites, as in the publication study."""
    from eval.policy import MappoPolicy
    from eval.publication import evaluate_study

    policy = MappoPolicy.from_checkpoint(str(checkpoint))
    with tempfile.TemporaryDirectory() as tmp:
        rows, _ = evaluate_study(policy, manifest, suites, manifest["action_seeds"], Path(tmp) / "t.jsonl")
    out = {}
    for suite in suites:
        r = [row for row in rows if row["suite"] == suite]
        feas = [row for row in r if row["seal"] != "both"]
        inf = [row for row in r if row["seal"] == "both"]
        out[suite] = {
            "feasible_rescue": sum(row["full_completion"] for row in feas) / len(feas),
            "gate_A_rescue": sum(row["full_completion"] for row in feas if row["seal"] == "A") / sum(row["seal"] == "A" for row in feas),
            "gate_B_rescue": sum(row["full_completion"] for row in feas if row["seal"] == "B") / sum(row["seal"] == "B" for row in feas),
            "infeasible_salvage": sum(row["mobile_safe"] for row in inf) / (3 * len(inf)),
            "mobile_deaths_per_episode": sum(row["mobile_dead"] for row in r) / len(r),
            "return": sum(row["return"] for row in r) / len(r),
            "episodes": len(r),
        }
    return out


def pick_checkpoint(run: Path, at_steps: float | None) -> Path | None:
    """Final checkpoint.pt, or the last periodic checkpoint_<steps>.pt with steps <= at_steps."""
    if at_steps is None:
        path = run / "checkpoint.pt"
        return path if path.exists() else None
    found = sorted((int(p.stem.split("_")[1]), p) for p in run.glob("checkpoint_*.pt"))
    eligible = [p for steps, p in found if steps <= at_steps]
    return eligible[-1] if eligible else None


def score(runs: Path, out: Path, suites: tuple[str, ...], conditions: tuple[str, ...] = tuple(CONDITIONS),
          include_start: bool = True, at_steps: float | None = None) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for seed in SEEDS:
        torch.set_num_threads(2)
        if include_start:
            result[f"start_s{seed}"] = score_checkpoint(Path(START.format(seed)), manifest, suites)
        for name in conditions:
            ckpt = pick_checkpoint(runs / f"exp2_{name}_s{seed}", at_steps)
            if ckpt is not None:
                result[f"{name}_s{seed}"] = score_checkpoint(ckpt, manifest, suites)
                result[f"{name}_s{seed}"]["joint_steps"] = torch.load(ckpt, map_location="cpu", weights_only=False)["joint_steps"]
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["| Policy | Suite | Feasible rescue | Gate A | Gate B | I salvage | Deaths/ep | Return |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, by_suite in result.items():
        for suite in suites:
            m = by_suite[suite]
            lines.append(f"| {name} | {suite} | {m['feasible_rescue']:.1%} | {m['gate_A_rescue']:.1%} | "
                         f"{m['gate_B_rescue']:.1%} | {m['infeasible_salvage']:.1%} | "
                         f"{m['mobile_deaths_per_episode']:.2f} | {m['return']:.2f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs", type=Path, default=Path("runs"))
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--suites", nargs="+", default=["nominal", "shifted"])
    s.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    s.add_argument("--no-start", action="store_true", help="skip re-scoring the starting imitation actors")
    s.add_argument("--at-steps", type=float, default=None,
                   help="score the last periodic checkpoint at or below this many joint steps")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.out)
    else:
        score(args.runs, args.out, tuple(args.suites), tuple(args.conditions), not args.no_start, args.at_steps)


if __name__ == "__main__":
    main()
