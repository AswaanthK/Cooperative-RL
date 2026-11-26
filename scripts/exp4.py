"""Exp 4 (overnight): controls, more seeds, Teacher D over layouts, self-imitation.

All runs start from the publication study's faster-scout imitation actors, use the
Exp 2 PPO setup (held-out test starts excluded, 1/3 infeasible, fixed reward,
lr 1e-4) and a 1M rollout-step budget.

  plain_rl_long       plain PPO, seeds 200-209 (the missing 1M control for Exp 2)
  demo_only_long      demonstration loss, seeds 205-209 (200-204 already ran in Exp 2)
  demo_varied_long    demo loss + uniform layout randomization, seeds 200-204
  teacher_d_layouts   demo loss + Teacher D choosing (placement x seal tick) bins,
                      probes every 50k charged steps, 25% cap; seeds 200-204
  demo_sil            demo loss + self-imitation (coef 0.1), seeds 200-209
  demo_sil_strong     demo loss + self-imitation (coef 1.0), seeds 200-204

Run from the repository root:
  python -m scripts.exp4 prepare --out configs/exp4
  python -m mappo.train --config configs/exp4/demo_sil_s200.yaml --run-name exp4_demo_sil_s200 --threads 2
  python -m scripts.exp4 score --runs runs --out docs/exp4-overnight --name demo_sil --seed 200
  python -m scripts.exp4 report --out docs/exp4-overnight
"""
from __future__ import annotations

import argparse
import sys
import json
import random
import statistics as st
from pathlib import Path

import torch
import yaml

from scripts.exp3 import PLACEMENTS, SCORE_LAYOUTS, score_policy as score_layouts

STEPS = 1_000_000
ALL_SEEDS = tuple(range(200, 210))
FIRST5 = ALL_SEEDS[:5]
DEMOS = {"manifest": "docs/publication-study/manifest.json", "teacher": "faster_scout", "coef_start": 1.0,
         "coef_end": 0.1, "decay_steps": 150_000, "episodes_per_minibatch": 8}
SIL = {"coef": 0.1, "buffer_episodes": 512, "episodes_per_update": 8, "updates_per_iter": 4, "beta_value": 0.01}
RUNS = {  # name -> (seeds, extra config)
    "plain_rl_long": (ALL_SEEDS, {}),
    "demo_only_long": (ALL_SEEDS[5:], {"demonstrations": DEMOS}),
    "demo_varied_long": (FIRST5, {"demonstrations": DEMOS, "placements": PLACEMENTS}),
    "teacher_d_layouts": (FIRST5, {"demonstrations": DEMOS, "placements": PLACEMENTS, "sampler": "teacher_d_layouts",
                                   "probe_every": 50_000,
                                   "sampler_options": {"teacher_d_layouts": {"pairs_per_bin": 2, "sampling_cap": 0.25}}}),
    "demo_sil": (ALL_SEEDS, {"demonstrations": DEMOS, "self_imitation": SIL}),
    "demo_sil_strong": (FIRST5, {"demonstrations": DEMOS, "self_imitation": {**SIL, "coef": 1.0}}),
}
START = "artifacts/paper/checkpoints/publication-study/confirmation/faster_scout_imitation_s{}/checkpoint.pt"


def base_config(seed: int) -> dict:
    """The Exp 2 plain-RL config for any confirmation seed (200-209)."""
    import hashlib

    manifest = json.loads(Path("docs/publication-study/manifest.json").read_text(encoding="utf-8"))
    results = json.loads(Path("docs/publication-study/publication-results.json").read_text(encoding="utf-8"))
    costs = {run["seed"]: run["cost"] for run in
             results["results"]["confirmation"]["faster_scout_imitation"]["nominal"]["runs"]}
    start = Path(START.format(seed))
    return {**manifest["mappo"], "total_joint_steps": STEPS, "save_every": 50, "lr": 0.0001,
            "seed": seed, "sampler": "uniform",
            "actor_initialization": {"checkpoint": start.as_posix(),
                                     "sha256": hashlib.sha256(start.read_bytes()).hexdigest(),
                                     "expert_steps": costs[seed]["expert_steps"],
                                     "validation_steps": costs[seed]["probe_steps"], "charge_to_budget": False}}


def run_config(name: str, seed: int) -> dict:
    seeds, extra = RUNS[name]
    if seed not in seeds:
        raise ValueError(f"seed {seed} is outside the plan for {name}")
    cfg = base_config(seed)
    cfg.update({key: value for key, value in extra.items() if key != "placements"})
    if "placements" in extra:
        cfg["scenarios"]["placements"] = extra["placements"]
    return cfg


def prepare(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (seeds, _) in RUNS.items():
        for seed in seeds:
            cfg = run_config(name, seed)
            (out / f"{name}_s{seed}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"wrote {sum(len(s) for s, _ in RUNS.values())} configs to {out}")


def checkpoint_for(runs: Path, name: str, seed: int) -> Path | None:
    if name == "start":
        return Path(START.format(seed))
    for prefix in ("exp4", "exp2"):  # demo_only_long s200-204 come from Exp 2
        path = runs / f"{prefix}_{name}_s{seed}" / "checkpoint.pt"
        if path.exists():
            return path
    return None


def score(runs: Path, out: Path, name: str, seed: int, layouts: bool) -> None:
    """Held-out publication suites (nominal + shifted); with --layouts also the 7 Exp 3 placements."""
    from scripts.exp2 import MANIFEST, score_checkpoint

    torch.set_num_threads(2)
    ckpt = checkpoint_for(runs, name, seed)
    if ckpt is None:
        print(f"skip {name} s{seed}: no checkpoint")
        return
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    result = {"checkpoint": ckpt.as_posix(), "publication": score_checkpoint(ckpt, manifest, ("nominal", "shifted"))}
    if layouts:
        result["layouts"] = score_layouts(ckpt)
    (out / f"{name}_s{seed}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"scored {name} s{seed}", flush=True)


def _boot(diffs: list[float]) -> str:
    rng = random.Random(0)
    boots = sorted(st.mean(rng.choice(diffs) for _ in diffs) for _ in range(10_000))
    return f"{st.mean(diffs):+.2f} [{boots[249]:+.2f}, {boots[9749]:+.2f}]"


def report(out: Path) -> None:
    def load(name, seed):
        path = out / f"{name}_s{seed}.json"
        return json.loads(path.read_text()) if path.exists() else None

    lines = []

    def table(title, names, seeds, getter, keys=(("feasible_rescue", "Rescue", 100), ("infeasible_salvage", "Salvage", 100),
                                                   ("mobile_deaths_per_episode", "Deaths/ep", 1), ("return", "Return", 1))):
        lines.extend(["", f"### {title}", "", "| Policy | Seeds | " + " | ".join(k[1] for k in keys) + " | Rescue per seed |",
                      "|---|---:|" + "---:|" * len(keys) + "---|"])
        for name in names:
            rows = [(s, getter(load(name, s))) for s in seeds if load(name, s) is not None]
            if not rows:
                continue
            cells = [f"{st.mean(r[k] for _, r in rows) * m:.2f}" for k, _, m in keys]
            per = " / ".join(f"{r['feasible_rescue'] * 100:.1f}" for _, r in rows)
            lines.append(f"| {name} | {len(rows)} | " + " | ".join(cells) + f" | {per} |")

    def paired(title, a, b, seeds, getter):
        both = [s for s in seeds if load(a, s) is not None and load(b, s) is not None]
        if not both:
            return
        lines.extend(["", f"**{title}** ({len(both)} paired seeds; mean [95% CI]):", ""])
        rows = [(getter(load(a, s)), getter(load(b, s))) for s in both]
        for key, label, m in (("feasible_rescue", "rescue (pp)", 100), ("gate_A_rescue", "Gate A rescue (pp)", 100),
                              ("gate_B_rescue", "Gate B rescue (pp)", 100), ("infeasible_salvage", "salvage (pp)", 100),
                              ("return", "return", 1), ("mobile_deaths_per_episode", "deaths/ep", 1)):
            if key not in rows[0][0] or key not in rows[0][1]:
                continue  # The placement scores from Exp 3 do not include per-gate rates.
            diffs = [(x[key] - y[key]) * m for x, y in rows]
            lines.append(f"- {label}: {_boot(diffs)}")

    for suite in ("nominal", "shifted"):
        g = lambda d, suite=suite: d["publication"][suite]
        table(f"Held-out {suite} suite", ["start", "plain_rl_long", "demo_only_long", "demo_varied_long",
                                         "teacher_d_layouts", "demo_sil", "demo_sil_strong", "transfer_bc",
                                         "transfer_sil"], ALL_SEEDS, g)
        paired(f"{suite}: demo_only_long − plain_rl_long", "demo_only_long", "plain_rl_long", ALL_SEEDS, g)
        paired(f"{suite}: demo_only_long − start", "demo_only_long", "start", ALL_SEEDS, g)
        paired(f"{suite}: plain_rl_long − start", "plain_rl_long", "start", ALL_SEEDS, g)
        paired(f"{suite}: demo_sil − demo_only_long", "demo_sil", "demo_only_long", ALL_SEEDS, g)
        paired(f"{suite}: demo_sil_strong − demo_only_long", "demo_sil_strong", "demo_only_long", FIRST5, g)
    held = [x for x in SCORE_LAYOUTS if x != "nominal"]
    g_held = lambda d: {k: st.mean(d["layouts"][x][k] for x in held) for k in d["layouts"]["nominal"]}
    layouts = ["demo_only_long", "demo_varied_long", "teacher_d_layouts", "transfer_bc", "transfer_sil"]
    table("Mean over 6 held-out placements", layouts, FIRST5, g_held)
    paired("held-out placements: teacher_d_layouts − demo_varied_long", "teacher_d_layouts", "demo_varied_long", FIRST5, g_held)
    paired("held-out placements: demo_varied_long − demo_only_long", "demo_varied_long", "demo_only_long", FIRST5, g_held)
    for name in ("demo_varied_long", "teacher_d_layouts", "transfer_bc"):
        paired(f"held-out placements: transfer_sil − {name}", "transfer_sil", name, FIRST5, g_held)
    for layout in SCORE_LAYOUTS:
        table(f"Placement: {layout}", layouts, FIRST5, lambda d, layout=layout: d["layouts"][layout])
    (out / "summary.md").write_text("# Exp 4 results\n" + "\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.buffer.write(("\n".join(lines) + "\n").encode("utf-8"))  # Windows consoles are cp1252


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs", type=Path, default=Path("runs"))
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--layouts", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.out)
    elif args.command == "score":
        score(args.runs, args.out, args.name, args.seed, args.layouts)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
