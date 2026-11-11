"""Throughput benchmark for the MAPPO pipeline (TASKS.md T03).

Measures joint env steps/sec for rollout collection, the PPO update, and the
two combined. The actor starts from scratch and updates on every rollout.

  python -m scripts.benchmark --iterations 10
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from coop_rescue import NUM_ACTIONS, RescueParallelEnv, sample_training_scenario
from mappo.model import Actor, Critic
from mappo.rollout import collect
from mappo.train import ppo_update


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/mappo_8x8.yaml"))
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--threads", type=int, help="PyTorch intra-op threads")
    args = ap.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        ap.error("--iterations must be positive and --warmup must be nonnegative")
    if args.threads is not None:
        if args.threads < 1:
            ap.error("--threads must be positive")
        torch.set_num_threads(args.threads)
    with args.config.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    episodes = cfg["episodes_per_iter"]
    if episodes < 1:
        ap.error("episodes_per_iter in the config must be positive")

    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    probe = RescueParallelEnv()
    probe.reset()
    actor, critic = Actor(probe.obs_dim, NUM_ACTIONS), Critic(probe.state().shape[0])
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=cfg["lr"], eps=1e-5)

    scenario_options = dict(cfg["scenarios"])
    scenario_options["seal_ticks"] = tuple(scenario_options["seal_ticks"])
    scenario_options["fire_intervals"] = tuple(scenario_options["fire_intervals"])
    steps = 0
    collect_s = update_s = 0.0
    for it in range(args.warmup + args.iterations):
        t0 = time.perf_counter()
        scenarios = [sample_training_scenario(rng, **scenario_options) for _ in range(episodes)]
        batch = collect(actor, critic, scenarios, seed=int(rng.integers(1 << 30)))
        batch_steps = int(batch.valid.sum().item())
        t1 = time.perf_counter()
        ppo_update(actor, critic, opt, batch, cfg)
        t2 = time.perf_counter()
        if it >= args.warmup:
            steps += batch_steps
            collect_s += t1 - t0
            update_s += t2 - t1

    total_s = collect_s + update_s
    print(f"machine     : {platform.system()} {platform.machine()} | {platform.processor() or 'cpu'} | "
          f"torch {torch.__version__} | threads {torch.get_num_threads()}")
    print(f"iterations  : {args.iterations} measured after {args.warmup} warmup | "
          f"{episodes} episodes/iter | seed {seed} | {steps:,} joint steps")
    print(f"collect     : {steps / collect_s:8.0f} joint steps/s  ({collect_s / args.iterations:.2f} s/iter)")
    print(f"update      : {steps / update_s:8.0f} joint steps/s  ({update_s / args.iterations:.2f} s/iter)")
    print(f"both        : {steps / total_s:8.0f} joint steps/s  ({total_s / args.iterations:.2f} s/iter)")
    print(f"projection  : {1e6 * total_s / steps / 3600:.2f} h per 1M joint steps")


if __name__ == "__main__":
    main()
