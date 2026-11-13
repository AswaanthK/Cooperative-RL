"""T06: evaluate any `Policy` on the frozen evaluation worlds.

  python -m eval.run --policy random
  python -m eval.run --policy untrained
  python -m eval.run --policy mappo --ckpt runs/baseline_s0/checkpoint.pt [--greedy]
  python -m eval.run --policy baselines.scout_rule:ScoutRule   # any module:Class Policy

Output is JSON: {"policy", "n_episodes", "overall", "by_scenario"}, where the
metric dicts come from `mappo.rollout.summarize` and NaN becomes null. It
prints to stdout and is also saved to --out; for `--policy mappo` the default
is `eval.json` next to the checkpoint, which is what `analysis.aggregate` reads.

Worlds come from `eval.worlds.load_suite(--worlds)`: "fixture" (T07), "random"
(T55), "hard" (T56, default; matches the training config) or "all". Every policy sees the
same scenarios with the same env seeds, so results are matched across policies.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from collections import namedtuple
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from coop_rescue import fixture
from mappo.rollout import summarize

from .policy import MappoPolicy, Policy, RandomPolicy, run_episode

# Anything with `.scenario` and `.seed` is a world (eval.worlds.EvalWorld fits).
World = namedtuple("World", "scenario seed")


def fallback_worlds(trials: int = 30, base_seed: int = 12345) -> List[World]:
    """Fixture worlds used only if eval/worlds.py (T07) is not available:
    F-A, F-B and I, each with the same seeds and rotating commander."""
    worlds = []
    for name, seals in (("F-A", ("A",)), ("F-B", ("B",)), ("I", ("A", "B"))):
        for k in range(trials):
            scen = replace(fixture(seals, name=name), commander=k % 3, pair_id=f"eval-{base_seed + k}")
            worlds.append(World(scen, base_seed + k))
    return worlds


def default_worlds(suite: str = "hard") -> Sequence:
    """Frozen worlds: "fixture" (T07, report starts), "random" (T55, randomized
    hidden-gate starts), "hard" (T56, plus fire 6 and seal tick 12/16; matches
    training; default), or "all"."""
    try:
        from .worlds import load_suite
    except ImportError:
        return fallback_worlds()
    return load_suite(suite)


def build_policy(spec: str, ckpt: Optional[str] = None, greedy: bool = False, seed: int = 0) -> Policy:
    if spec == "random":
        return RandomPolicy(seed=seed)
    if spec == "untrained":
        return MappoPolicy.untrained(seed=seed, greedy=greedy)
    if spec == "mappo":
        if not ckpt:
            raise SystemExit("--policy mappo needs --ckpt")
        return MappoPolicy.from_checkpoint(ckpt, greedy=greedy)
    if ":" in spec:
        module, cls = spec.split(":", 1)
        policy = getattr(importlib.import_module(module), cls)()
        if not isinstance(policy, Policy):
            raise SystemExit(f"{spec} is not an eval.policy.Policy")
        return policy
    raise SystemExit(f"unknown policy {spec!r}: use random, untrained, mappo, or module:Class")


def _clean(metrics: Dict[str, float]) -> Dict[str, Optional[float]]:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in metrics.items()}


def evaluate(policy: Policy, worlds: Sequence, seed: int = 0, keep_episodes: bool = False) -> dict:
    """Run one episode per world and summarise overall and per scenario name."""
    torch.manual_seed(seed)  # sampled MAPPO actions are reproducible
    summaries = []
    for w in worlds:
        s = run_episode(policy, w.scenario, w.seed).episode_summary()
        s["eval_seed"] = w.seed
        summaries.append(s)
    by_name: Dict[str, list] = {}
    for s in summaries:
        by_name.setdefault(s["scenario"], []).append(s)
    out = {
        "n_episodes": len(summaries),
        "overall": _clean(summarize(summaries)),
        "by_scenario": {name: _clean(summarize(group)) for name, group in by_name.items()},
    }
    if keep_episodes:
        out["episodes"] = summaries
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="random | untrained | mappo | module:Class")
    ap.add_argument("--ckpt", help="checkpoint for --policy mappo")
    ap.add_argument("--greedy", action="store_true", help="argmax actions instead of sampling")
    ap.add_argument("--seed", type=int, default=0, help="policy randomness (not the world seeds)")
    ap.add_argument("--worlds", default="hard", choices=["fixture", "random", "hard", "all"], help="frozen world suite")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N worlds (smoke tests)")
    ap.add_argument("--episodes", action="store_true", help="include per-episode summaries in the JSON")
    ap.add_argument("--reporter", choices=("own", "uncertain", "certificate"), default="own",
                    help="keep the policy's reports, or replace them (baselines.reporters); actions unchanged")
    ap.add_argument("--out", help="output JSON path (default for mappo: eval.json next to the checkpoint, "
                                  "eval_<reporter>.json with --reporter)")
    args = ap.parse_args(argv)

    policy = build_policy(args.policy, args.ckpt, args.greedy, args.seed)
    if args.reporter != "own":
        from baselines.reporters import REPORTERS
        policy = REPORTERS[args.reporter](policy)
    worlds = list(default_worlds(args.worlds))[: args.limit]
    result = {"policy": args.policy, "reporter": args.reporter, "ckpt": args.ckpt, "greedy": args.greedy,
              "seed": args.seed, "worlds": args.worlds,
              **evaluate(policy, worlds, seed=args.seed, keep_episodes=args.episodes)}

    name = "eval.json" if args.reporter == "own" else f"eval_{args.reporter}.json"
    out = args.out or (str(Path(args.ckpt).with_name(name)) if args.policy == "mappo" else None)
    text = json.dumps(result, indent=2)
    print(text)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
