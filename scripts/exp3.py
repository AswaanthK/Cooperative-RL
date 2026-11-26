"""Exp 3: online coaching on the student's own states + varied kit/patient layouts.

Targets the largest gap from Exp 2: transfer to moved kit/patient placements
(7-13% rescue, ~70% salvage). Every run starts from the publication study's
faster-scout imitation actors (seeds 200-204) and uses the Exp 2 PPO setup
(held-out test starts excluded, 1/3 infeasible worlds, fixed reward, lr 1e-4),
500k rollout steps.

  demo          (baseline, already trained) Exp 2 `demo_only_long`, scored at its
                last checkpoint <= 500k: offline demonstration loss, nominal layout
  demo_varied   offline demonstration loss + layout randomization in RL training
  coach         online coach instead of offline demonstrations: the faster-scout rule
                labels the student's *own* states (DAgger-style), nominal layout
  coach_varied  online coach + layout randomization
  demo_varied_both  demonstrations recorded on the varied training placements + layout
                randomization (added after both coach conditions collapsed)

The supervision weight follows the same schedule everywhere (1.0 -> 0.1 over 150k
steps, then held). Training placements are the four from the rescue follow-up
(`eval.rescue_followup.TRAIN_LAYOUTS`); every scored placement other than
"nominal" is held out from training.

Run from the repository root:
  python -m scripts.exp3 prepare --out configs/exp3
  python -m mappo.train --config configs/exp3/coach_varied_s200.yaml --run-name exp3_coach_varied_s200 --threads 2
  python -m scripts.exp3 score --runs runs --out docs/exp3-coach-varied
"""
from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

import torch
import yaml

from eval.rescue_followup import TRAIN_LAYOUTS

MANIFEST = Path("docs/publication-study/manifest.json")
SEEDS = (200, 201, 202, 203, 204)
STEPS = 500_000
SUPERVISION = {"coef_start": 1.0, "coef_end": 0.1, "decay_steps": 150_000}
DEMOS = {"manifest": MANIFEST.as_posix(), "teacher": "faster_scout", **SUPERVISION, "episodes_per_minibatch": 8}
COACH = {"teacher": "faster_scout", **SUPERVISION}
PLACEMENTS = [[list(kit), list(patient)] for kit, patient in TRAIN_LAYOUTS]
CONDITIONS = {
    "demo_varied": {"demonstrations": DEMOS, "placements": PLACEMENTS},
    "coach": {"coach": COACH},
    "coach_varied": {"coach": COACH, "placements": PLACEMENTS},
    # Added after the coach runs collapsed: demonstrations recorded on the varied
    # training placements as well, plus layout randomization in RL training.
    "demo_varied_both": {"demonstrations": {**DEMOS, "varied_layouts": True}, "placements": PLACEMENTS},
}
# Scored placements: the original layout plus five held out from training.
SCORE_LAYOUTS = ("nominal", "shifted", "lower_kit", "upper_kit",
                 "upper_kit_far_patient", "lower_kit_north_patient", "center_kit_south_patient")


def prepare(out: Path) -> None:
    from scripts.exp2 import prepare as exp2_prepare

    tmp = out / "_exp2_base"
    exp2_prepare(tmp)  # reuse the exact Exp 2 base (start checkpoint, hashes, costs, PPO config)
    for seed in SEEDS:
        base = yaml.safe_load((tmp / f"plain_rl_s{seed}.yaml").read_text(encoding="utf-8"))
        for name, extra in CONDITIONS.items():
            cfg = {**base, "total_joint_steps": STEPS, "save_every": 50}
            cfg["scenarios"] = dict(base["scenarios"])
            if "placements" in extra:
                cfg["scenarios"]["placements"] = extra["placements"]
            for key in ("demonstrations", "coach"):
                if key in extra:
                    cfg[key] = extra[key]
            path = out / f"{name}_s{seed}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            print(path)
    for f in tmp.glob("*.yaml"):
        f.unlink()
    tmp.rmdir()


def layout_worlds(layout: str):
    from eval.rescue_confirmation import FRESH_LAYOUTS, confirmation_worlds
    from eval.rescue_followup import evaluation_worlds

    return confirmation_worlds(layout) if layout in FRESH_LAYOUTS else evaluation_worlds("nominal", layout)


def score_policy(checkpoint: Path, layouts=SCORE_LAYOUTS) -> dict:
    from eval.policy import MappoPolicy
    from eval.rescue_followup import ACTION_DRAWS, evaluate_layout

    policy = MappoPolicy.from_checkpoint(str(checkpoint))
    out = {}
    for layout in layouts:
        rows = evaluate_layout(policy, layout_worlds(layout), ACTION_DRAWS)
        feas = [r for r in rows if r["seal"] != "both"]
        inf = [r for r in rows if r["seal"] == "both"]
        out[layout] = {
            "feasible_rescue": sum(r["full_completion"] for r in feas) / len(feas),
            "infeasible_salvage": sum(r["mobile_safe"] for r in inf) / (3 * len(inf)),
            "mobile_deaths_per_episode": sum(r["mobile_dead"] for r in rows) / len(rows),
            "return": sum(r["return"] for r in rows) / len(rows),
            "episodes": len(rows),
        }
    return out


def pick(run: Path, at_steps: float | None) -> Path | None:
    from scripts.exp2 import pick_checkpoint

    return pick_checkpoint(run, at_steps)


def score(runs: Path, out: Path, conditions: list[str], seeds: list[int]) -> None:
    """Score each (condition, seed); writes one JSON per run so jobs can run in parallel."""
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    for seed in seeds:
        for name in conditions:
            if name == "start":
                ckpt = Path(f"artifacts/paper/checkpoints/publication-study/confirmation/faster_scout_imitation_s{seed}/checkpoint.pt")
            elif name == "demo":
                ckpt = pick(runs / f"exp2_demo_only_long_s{seed}", STEPS)
            else:
                ckpt = pick(runs / f"exp3_{name}_s{seed}", None)
            if ckpt is None:
                print(f"skip {name} s{seed}: no checkpoint")
                continue
            result = score_policy(ckpt)
            result["checkpoint"] = ckpt.as_posix()
            (out / f"{name}_s{seed}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(f"scored {name} s{seed} from {ckpt.name}", flush=True)


def report(out: Path) -> None:
    """Seed-mean table per condition and placement, plus paired differences vs `demo`."""
    import random
    import statistics as st

    conds = ["start", "demo", "demo_varied", "demo_varied_both", "coach", "coach_varied"]
    data = {c: {s: json.loads((out / f"{c}_s{s}.json").read_text()) for s in SEEDS if (out / f"{c}_s{s}.json").exists()}
            for c in conds}
    held_out = [layout for layout in SCORE_LAYOUTS if layout != "nominal"]

    def metric(c, s, layout, key):
        d = data[c][s]
        if layout == "held-out mean":
            return st.mean(d[x][key] for x in held_out)
        return d[layout][key]

    lines = ["| Condition | Placement | Rescue (mean) | Rescue per seed | Salvage (mean) | Worst-seed salvage | Return |",
             "|---|---|---:|---|---:|---:|---:|"]
    for layout in ("nominal", "held-out mean", *held_out):
        for c in conds:
            seeds = sorted(data[c])
            if not seeds:
                continue
            r = [metric(c, s, layout, "feasible_rescue") * 100 for s in seeds]
            sv = [metric(c, s, layout, "infeasible_salvage") * 100 for s in seeds]
            rt = [metric(c, s, layout, "return") for s in seeds]
            lines.append(f"| {c} | {layout} | {st.mean(r):.1f}% | {' / '.join(f'{x:.1f}' for x in r)} | "
                         f"{st.mean(sv):.1f}% | {min(sv):.1f}% | {st.mean(rt):.2f} |")
    lines += ["", "Paired differences vs `demo` (seed-matched; 95% percentile bootstrap over seeds, 10,000 draws):", "",
              "| Condition | Placement | Δ rescue (pp) | Δ salvage (pp) | Δ return |", "|---|---|---:|---:|---:|"]
    for c in ("demo_varied", "demo_varied_both", "coach", "coach_varied"):
        seeds = sorted(set(data[c]) & set(data["demo"]))
        if not seeds:
            continue
        for layout in ("nominal", "held-out mean"):
            cells = []
            for key, k in (("feasible_rescue", 100), ("infeasible_salvage", 100), ("return", 1)):
                diffs = [(metric(c, s, layout, key) - metric("demo", s, layout, key)) * k for s in seeds]
                rng = random.Random(0)
                boots = sorted(st.mean(rng.choice(diffs) for _ in diffs) for _ in range(10_000))
                cells.append(f"{st.mean(diffs):+.2f} [{boots[249]:+.2f}, {boots[9749]:+.2f}]")
            lines.append(f"| {c} | {layout} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.buffer.write(("\n".join(lines) + "\n").encode("utf-8"))  # Windows consoles are cp1252


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs", type=Path, default=Path("runs"))
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--conditions", nargs="+", default=["start", "demo", *CONDITIONS])
    s.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.out)
    elif args.command == "score":
        score(args.runs, args.out, args.conditions, args.seeds)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
