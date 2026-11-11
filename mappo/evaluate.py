"""Evaluate a checkpoint (or a random masked policy) on fixed F and I worlds.

  python -m mappo.evaluate --checkpoint runs/smoke/checkpoint.pt --episodes 200
  python -m mappo.evaluate --random --episodes 200
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from coop_rescue import NUM_ACTIONS, RescueParallelEnv, fixture

from .model import Actor, Critic
from .rollout import collect, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--random", action="store_true", help="untrained (random-init) policy baseline")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    probe = RescueParallelEnv()
    probe.reset()
    actor, critic = Actor(probe.obs_dim, NUM_ACTIONS), Critic(probe.state().shape[0])
    if args.checkpoint:
        ck = torch.load(args.checkpoint, weights_only=False)
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
    elif not args.random:
        ap.error("pass --checkpoint or --random")

    rng = np.random.default_rng(args.seed)
    worlds = {"F (A seals)": fixture(("A",)), "F (B seals)": fixture(("B",)), "I (A+B seal)": fixture(("A", "B"))}
    results = {}
    for name, base in worlds.items():
        scen = [base.__class__(**{**base.__dict__, "commander": int(rng.integers(3))}) for _ in range(args.episodes)]
        b = collect(actor, critic, scen, seed=args.seed, greedy=args.greedy)
        results[name] = summarize(b.summaries)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
