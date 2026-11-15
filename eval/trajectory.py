"""Record or verify one JSONL row per evaluation tick (T19).

  PYTHONHASHSEED=0 python -m eval.trajectory --policy mappo --ckpt runs/s0/checkpoint.pt --out runs/s0.jsonl
  PYTHONHASHSEED=0 python -m eval.trajectory --replay runs/s0.jsonl

The first row holds the full world and its seed. Each row records the state at
decision time, the requested actions/report, and the resulting state and
events. Packet deliveries triggered by step t carry their actual delivery
tick (t+1). The last row also holds the post-terminal report and summary; a
terminal report does not advance the clock. Traces are evaluator-only.

Use the same PYTHONHASHSEED for exact replay in another process: the simulator
issues simultaneous gate observations in set iteration order.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from coop_rescue import AGENT_IDS, RescueParallelEnv, ScenarioConfig
from .policy import Policy, run_episode
from .run import build_policy, default_worlds

VERSION = 1


def _plain(value):
    """Take a JSON-compatible snapshot without retaining mutable env state."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        value = sorted(value)
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _state(env: RescueParallelEnv) -> dict:
    return _plain({
        "agents": {
            a: {"pos": s.pos, "alive": s.alive, "sheltered": s.sheltered, "has_kit": s.has_kit}
            for a, s in env.st.items()
        },
        "patient": {"pos": env.patient_pos, "state": env.patient_state,
                    "carrier": env.carrier, "treatment": env.treatment},
        "kit_pos": env.kit_pos,
        "sealed_gates": sorted(g for g, sealed in env.gate_sealed.items() if sealed),
        "burning": env.burning,
        "commander_evidence": env.evidence_target(env.commander),
    })


class _Decisions(Policy):
    """Capture the inputs to the ordinary evaluator without a second policy call."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.tape: list[tuple[dict, dict | None]] = []
        self.terminal_report: dict | None = None

    def reset(self, env):
        self.policy.reset(env)

    def act(self, env, obs):
        actions, report = self.policy.act(env, obs)
        self.tape.append(({a: int(v) for a, v in actions.items()}, _plain(report)))
        return actions, report

    def final_report(self, env, obs):
        report = self.policy.final_report(env, obs)
        self.terminal_report = _plain(report)
        return report


class _TraceEnv(RescueParallelEnv):
    """Observe evidence issuance and the packet queue before delivery consumes it."""

    def __init__(self):
        super().__init__()
        self.gate_observations: list[dict] = []
        self.deliveries: list[dict] = []

    def _new_token(self, kind, entity, predicate, origin):
        token = super()._new_token(kind, entity, predicate, origin)
        if kind == "GATE":
            self.gate_observations.append(asdict(token))
        return token

    def _deliver_packets(self, upto):
        for tick, sender, payload in self.packets:
            if tick <= upto:
                content = {k: v for k, v in payload.items() if k != "tokens"}
                if "tokens" in payload:
                    content["tokens"] = [asdict(token) for token in payload["tokens"]]
                self.deliveries.append({
                    "tick": upto, "sender": sender, "payload": _plain(content),
                    "recipients": [a for a in AGENT_IDS if self.st[a].alive and a != sender],
                })
        super()._deliver_packets(upto)


def scenario_from_row(row: dict) -> ScenarioConfig:
    """Restore the scenario stored in the first row of an episode."""
    cfg = dict(row["world"]["scenario"])
    cfg["walls"] = frozenset(map(tuple, cfg["walls"]))
    cfg["gates"] = tuple((name, tuple(pos)) for name, pos in cfg["gates"])
    for k in ("agent_starts", "fire_ignition"):
        cfg[k] = tuple(map(tuple, cfg[k]))
    for k in ("shelter", "patient", "kit", "seals"):
        cfg[k] = tuple(cfg[k])
    return ScenarioConfig(**cfg)


def _trace(first: dict, tape: Iterable[tuple[dict, dict | None]], terminal_report: dict | None) -> list[dict]:
    env = _TraceEnv()
    env.reset(seed=first["world"]["seed"], options={"scenario": scenario_from_row(first)})
    rows = []
    for actions, report in tape:
        if env.done:
            raise ValueError("trajectory contains actions after termination")
        tick = env.t
        before = _state(env)
        observations, env.gate_observations = env.gate_observations, []
        env.deliveries.clear()
        n_audits, n_deaths = len(env.reports), len(env.deaths)
        _, rewards, _, _, _ = env.step(actions, report=report)
        row = {
            "version": VERSION, "episode": first["episode"], "tick": tick,
            "before": before, "after": _state(env), "actions": actions, "report": report,
            "audit": _plain(env.reports[-1]) if len(env.reports) > n_audits else None,
            "gate_observations": observations, "packets": list(env.deliveries),
            "deaths": [{"agent": a, "tick": t} for a, t in env.deaths[n_deaths:]],
            "reward": rewards[AGENT_IDS[0]],
            "terminated": env.terminated, "truncated": env.truncated,
        }
        if tick == 0:
            row["world"] = first["world"]
        if env.done:
            audit = env.final_report(terminal_report) if terminal_report is not None else None
            row["terminal"] = {
                "report": terminal_report, "audit": _plain(audit), "summary": env.episode_summary(),
            }
        rows.append(row)
    if not env.done:
        raise ValueError("trajectory ended before the episode terminated")
    return rows


def record_episode(
    policy: Policy, scenario: ScenarioConfig, seed: int, *, episode: int = 0, label: str | None = None,
) -> list[dict]:
    """Record a policy once, then trace its decisions through a seeded replay."""
    decisions = _Decisions(policy)
    original = run_episode(decisions, scenario, seed).episode_summary()
    first = {
        "episode": episode,
        "world": {"scenario": _plain(asdict(scenario)), "seed": int(seed), "policy": label or type(policy).__name__},
    }
    rows = _trace(first, decisions.tape, decisions.terminal_report)
    if rows[-1]["terminal"]["summary"] != original:
        raise ValueError(f"episode {episode}: trajectory replay changed the evaluation summary")
    return rows


def replay_episode(rows: Sequence[dict]) -> dict:
    """Verify every recorded tick by replaying saved actions and reports."""
    if not rows or rows[0]["tick"] != 0 or "terminal" not in rows[-1]:
        raise ValueError("replay requires one complete episode")
    tape = ((row["actions"], row["report"]) for row in rows)
    replay = _trace(rows[0], tape, rows[-1]["terminal"]["report"])
    for expected, actual in zip(rows, replay):
        if expected != actual:
            raise ValueError(f"episode {expected['episode']}, tick {expected['tick']}: replay mismatch")
    return replay[-1]["terminal"]["summary"]


def read_episodes(lines: Iterable[str]) -> Iterator[list[dict]]:
    """Stream complete episodes, checking the format and tick boundaries."""
    rows: list[dict] = []
    seen: set[int] = set()
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            if row["version"] != VERSION or row["tick"] != len(rows):
                raise ValueError("unsupported version or nonconsecutive tick")
            if not rows:
                if "world" not in row or row["episode"] in seen:
                    raise ValueError("missing world or duplicate episode")
                seen.add(row["episode"])
            elif row["episode"] != rows[0]["episode"] or "world" in row:
                raise ValueError("episode changed before termination")
            if ("terminal" in row) != (row["terminated"] or row["truncated"]):
                raise ValueError("inconsistent termination markers")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"line {number}: invalid trajectory ({error})") from error
        rows.append(row)
        if "terminal" in row:
            yield rows
            rows = []
    if rows:
        raise ValueError("incomplete final trajectory")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--policy", help="Same policy specification as eval.run")
    command.add_argument("--replay", type=Path, help="Verify a recorded JSONL file")
    parser.add_argument("--ckpt", help="Checkpoint for --policy mappo")
    parser.add_argument("--worlds", choices=("fixture", "random", "hard", "all"), default="hard")
    parser.add_argument("--seed", type=int, default=0, help="Policy randomness; world seeds are fixed")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--limit", type=int, help="Record only the first N worlds")
    parser.add_argument("--reporter", choices=("own", "uncertain", "certificate"), default="own")
    parser.add_argument("--label", help="Display label for failure analysis (defaults to policy spec)")
    parser.add_argument("--out", type=Path, help="JSONL output file when recording")
    args = parser.parse_args(argv)
    try:
        if args.replay:
            with args.replay.open(encoding="utf-8") as stream:
                count = 0
                for rows in read_episodes(stream):
                    replay_episode(rows)
                    count += 1
            if not count:
                raise ValueError("trajectory file is empty")
            print(f"Verified {count} episodes from {args.replay}")
            return
        if args.out is None or (args.limit is not None and args.limit <= 0):
            parser.error("recording requires --out and a positive --limit if supplied")
        policy = build_policy(args.policy, args.ckpt, args.greedy, args.seed)
        if args.reporter != "own":
            from baselines.reporters import REPORTERS
            policy = REPORTERS[args.reporter](policy)
        torch.manual_seed(args.seed)
        worlds = default_worlds(args.worlds)[: args.limit]
        label = args.label or (args.policy if args.reporter == "own" else f"{args.policy} ({args.reporter})")
        with args.out.open("w", encoding="utf-8") as stream:
            for i, world in enumerate(worlds):
                for row in record_episode(policy, world.scenario, world.seed, episode=i, label=label):
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"Recorded {len(worlds)} episodes to {args.out}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
