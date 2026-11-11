"""Throughput benchmark for the MAPPO pipeline (TASKS.md T03).

Measures joint env steps/sec for rollout collection, the PPO update, and the
two combined, using the training config and the untrained policy.

  python -m scripts.benchmark --iterations 10
"""
from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import torch
import yaml

from coop_rescue import NUM_ACTIONS, RescueParallelEnv, sample_training_scenario
from mappo.model import Actor, Critic
from mappo.rollout import collect
from mappo.train import ppo_update


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mappo_8x8.yaml")
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None, help="torch.set_num_threads")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(open(args.config))
    sc = cfg["scenarios"]
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    probe = RescueParallelEnv()
    probe.reset()
    actor, critic = Actor(probe.obs_dim, NUM_ACTIONS), Critic(probe.state().shape[0])
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=cfg["lr"], eps=1e-5)

    steps = collect_s = update_s = 0.0
    for it in range(args.warmup + args.iterations):
        scen = [sample_training_scenario(rng, p_infeasible=sc["p_infeasible"], seal_ticks=tuple(sc["seal_ticks"]),
                                         fire_intervals=tuple(sc["fire_intervals"]),
                                         randomize_commander=sc["randomize_commander"],
                                         randomize_starts=sc["randomize_starts"])
                for _ in range(cfg["episodes_per_iter"])]
        t0 = time.perf_counter()
        batch = collect(actor, critic, scen, seed=int(rng.integers(1 << 30)))
        t1 = time.perf_counter()
        ppo_update(actor, critic, opt, batch, cfg)
        t2 = time.perf_counter()
        if it >= args.warmup:
            steps += batch.valid.sum().item()
            collect_s += t1 - t0
            update_s += t2 - t1

    total = collect_s + update_s
    per_iter = steps / args.iterations
    print(f"machine     : {platform.system()} {platform.machine()} | {platform.processor() or 'cpu'} | "
          f"torch {torch.__version__} | threads {torch.get_num_threads()}")
    print(f"iterations  : {args.iterations} x {cfg['episodes_per_iter']} episodes "
          f"({per_iter:.0f} joint steps/iter, untrained policy)")
    print(f"collect     : {steps / collect_s:8.0f} joint steps/s  ({collect_s / args.iterations:.2f} s/iter)")
    print(f"update      : {steps / update_s:8.0f} joint steps/s  ({update_s / args.iterations:.2f} s/iter)")
    print(f"both        : {steps / total:8.0f} joint steps/s  ({total / args.iterations:.2f} s/iter)")
    print(f"projection  : {1e6 / (steps / total) / 3600:.2f} h per 1M joint steps; "
          f"config ({cfg['iterations']} iters) ~ {cfg['iterations'] * per_iter / 1e6:.1f}M steps "
          f"~ {cfg['iterations'] * total / args.iterations / 3600:.1f} h")


if __name__ == "__main__":
    main()
