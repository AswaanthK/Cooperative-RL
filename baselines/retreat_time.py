"""T13: fixed retreat-time rule.

Run a rescue policy until tick k, then every active agent evacuates to the
shelter, whatever the evidence says. This is the proposal's "validation-tuned
fixed retreat-time policy": if it comes within 2 utility points of an
evidence-aware policy, evidence is not worth gathering and the cost structure
must be redesigned (pilot gate, proposal Section 12).

  # tune k on validation worlds (disjoint seeds from the frozen eval worlds)
  python -m baselines.retreat_time --rescue baselines.always_rescue:AlwaysRescue

  # evaluate the tuned rule on the frozen eval worlds
  python -m eval.run --policy baselines.retreat_time:RetreatTime   # uses DEFAULT_RESCUE / DEFAULT_K

Evacuation uses only actor-visible information: the public map (walls, gate
cells, shelter), gates the agent itself knows are sealed (latest token in its
own memory), and fire currently inside its 5x5 window. It never reads
cfg.seals or env.burning.
"""
from __future__ import annotations

import argparse
import importlib
import json
from collections import deque
from dataclasses import replace
from typing import Dict, Iterable, List, Optional, Set

import numpy as np

from coop_rescue import AGENT_IDS, fixture
from coop_rescue.env import DELTAS, VIEW, WAIT, RescueParallelEnv
from coop_rescue.oracle import MOVES
from eval.policy import Policy

Pos = tuple

# Filled in once T11 lands; until then pass --rescue / rescue= explicitly.
DEFAULT_RESCUE = "baselines.always_rescue:AlwaysRescuePolicy"
DEFAULT_K = 28  # placeholder until tuned; record the tuned value in AGENTS.md Results


# ----------------------------------------------------------------- evacuation
def _visible_fire(env: RescueParallelEnv, agent: str, obs_vec: np.ndarray) -> Set[Pos]:
    """Burning cells inside the agent's 5x5 window, read from its observation."""
    ch = env.OBS_CHANNELS.index("fire")
    grid = obs_vec[: len(env.OBS_CHANNELS) * VIEW * VIEW].reshape(len(env.OBS_CHANNELS), VIEW, VIEW)
    r0, c0 = env.st[agent].pos
    h = VIEW // 2
    return {(r0 - h + i, c0 - h + j) for i, j in zip(*np.nonzero(grid[ch]))}


def _known_sealed(env: RescueParallelEnv, agent: str) -> Set[Pos]:
    """Gate cells whose latest token in the agent's own memory says SEALED."""
    latest: Dict[str, str] = {}
    for tok in env.accessible(agent):
        if tok.kind == "GATE":
            latest[tok.entity] = tok.predicate
    return {env.gate_pos[g] for g, pred in latest.items() if pred == "SEALED"}


def _dist_to(env: RescueParallelEnv, goal: Pos, blocked: Set[Pos]) -> Dict[Pos, int]:
    cfg = env.cfg
    dist, q = {goal: 0}, deque([goal])
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES:
            n = (r + dr, c + dc)
            if 0 <= n[0] < cfg.size and 0 <= n[1] < cfg.size and n not in blocked and n not in dist:
                dist[n] = dist[(r, c)] + 1
                q.append(n)
    return dist


def evacuate_action(env: RescueParallelEnv, agent: str, obs: dict) -> int:
    """One step along a shortest known-safe path to the shelter (WAIT if none)."""
    s = env.st[agent]
    if not s.active:
        return WAIT
    mask = obs[agent]["action_mask"]
    blocked = set(env.cfg.walls) | _known_sealed(env, agent) | _visible_fire(env, agent, obs[agent]["obs"])
    dist = _dist_to(env, env.cfg.shelter, blocked)
    best, best_d = WAIT, dist.get(s.pos, 10**6)
    for act, (dr, dc) in DELTAS.items():
        n = (s.pos[0] + dr, s.pos[1] + dc)
        if mask[act] and dist.get(n, 10**6) < best_d:
            best, best_d = act, dist[n]
    return best


def evacuate_all(env: RescueParallelEnv, obs: dict) -> Dict[str, int]:
    return {a: evacuate_action(env, a, obs) for a in AGENT_IDS}


# ----------------------------------------------------------------- policy
def load_policy(spec: str) -> Policy:
    module, cls = spec.split(":", 1)
    return getattr(importlib.import_module(module), cls)()


class RetreatTime(Policy):
    """`rescue` acts for ticks t < k; from tick k on every agent evacuates.
    Reports always come from the rescue policy (wrap with baselines.reporters
    to change them)."""

    def __init__(self, rescue: Optional[Policy] = None, k: int = DEFAULT_K):
        self.rescue = rescue if rescue is not None else load_policy(DEFAULT_RESCUE)
        self.k = k

    def reset(self, env):
        self.rescue.reset(env)

    def act(self, env, obs):
        actions, report = self.rescue.act(env, obs)  # keep the inner policy's state/reports in step
        if env.t >= self.k:
            actions = evacuate_all(env, obs)
        return actions, report

    def final_report(self, env, obs):
        return self.rescue.final_report(env, obs)


# ----------------------------------------------------------------- tuning
VALIDATION_SEED = 50_000  # frozen eval worlds use 12345..12374; keep these disjoint


def validation_worlds(trials: int = 30, base_seed: int = VALIDATION_SEED) -> list:
    from eval.run import World
    worlds = []
    for name, seals in (("F-A", ("A",)), ("F-B", ("B",)), ("I", ("A", "B"))):
        for k in range(trials):
            scen = replace(fixture(seals, name=name), commander=k % 3, pair_id=f"val-{base_seed + k}")
            worlds.append(World(scen, base_seed + k))
    return worlds


def tune(rescue_spec: str, ks: Iterable[int], trials: int = 30) -> dict:
    """Evaluate RetreatTime(rescue, k) for each k; best k = max mean return
    (validation utility). Ties go to the earlier retreat."""
    from eval.run import evaluate
    worlds = validation_worlds(trials)
    rows: List[dict] = []
    for k in ks:
        res = evaluate(RetreatTime(load_policy(rescue_spec), k=k), worlds)
        o = res["overall"]
        rows.append({"k": k, "return": o["return"], "feasible_completion": o["feasible_completion"],
                     "infeasible_salvage": o["infeasible_salvage"], "mobile_deaths": o["mobile_deaths"]})
    best = max(rows, key=lambda r: (r["return"], -r["k"]))
    return {"rescue": rescue_spec, "trials_per_scenario": trials, "best_k": best["k"], "best": best, "sweep": rows}


def _ks(spec: str) -> List[int]:
    lo, hi, step = (int(x) for x in spec.split(":"))
    return list(range(lo, hi + 1, step))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tune the fixed retreat time k on validation worlds.")
    ap.add_argument("--rescue", default=DEFAULT_RESCUE, help="module:Class of the rescue policy (T11)")
    ap.add_argument("--ks", default="0:60:4", help="lo:hi:step, inclusive")
    ap.add_argument("--trials", type=int, default=30, help="validation episodes per scenario")
    ap.add_argument("--out", help="also write the sweep as JSON")
    args = ap.parse_args(argv)
    result = tune(args.rescue, _ks(args.ks), args.trials)
    print(f"{'k':>3} {'return':>8} {'F-compl':>8} {'I-salv':>7} {'deaths':>7}")
    for r in result["sweep"]:
        f = lambda v: "   -" if v is None else f"{v:.3f}"
        print(f"{r['k']:>3} {r['return']:8.2f} {f(r['feasible_completion']):>8} {f(r['infeasible_salvage']):>7} "
              f"{r['mobile_deaths']:7.2f}{'  <- best' if r['k'] == result['best_k'] else ''}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    return result


if __name__ == "__main__":
    main()
