"""Freeze and run the fire-retreat and treatment-positioning confirmation."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

import torch

from baselines.crossing_guard import FireRetreatGuard, GateCrossingGuard
from baselines.faster_scout import SharedStagingScoutPolicy
from baselines.oracle_policy import OraclePolicy
from baselines.planned_navigation import CoordinatedStagingScout, PlannedNavigationPolicy
from coop_rescue import NUM_ACTIONS, STATUSES
from coop_rescue.env import VIEW, WAIT
from coop_rescue.oracle import earliest_patient_exit_bound
from eval.policy import MappoPolicy
from eval.publication_worlds import certify_worlds, fingerprint
from eval.rescue_confirmation import EVAL_SEED_OFFSET, FRESH_LAYOUTS, LAYOUTS, confirmation_worlds, postseal_carry_bound
from eval.rescue_followup import ACTION_DRAWS, BlueprintPolicy, evaluate_layout, evaluation_worlds, training_worlds
from eval.trajectory import record_episode, replay_episode
from mappo.model import Actor
from scripts.comparison import digest, source_revision
from scripts.rescue_followup import FIT, PILOT_CONDITIONS, train_fit, write_results

SEEDS = (400, 401, 402)
TRAIN_CONDITION = "shared_varied_local"
ACTOR_POLICIES = ("crossing_and_cut_retreat", "fire_retreat", "planned_navigation")
RULE_POLICIES = ("shared_staging", "coordinated_staging")
REPLAY_CHECK = ("mobile_dead", "mobile_safe", "ticks_charged", "full_completion", "return")


def load_actor(checkpoint: Path) -> tuple[BlueprintPolicy, dict]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["cfg"]
    actor = Actor(saved["actor"]["enc.0.weight"].shape[1] - len(STATUSES), NUM_ACTIONS)
    actor.load_state_dict(saved["actor"])
    return BlueprintPolicy(MappoPolicy(actor), reveal=config["public_blueprint"]), config


def freeze(path: Path) -> None:
    panels = {layout: confirmation_worlds(layout) for layout in LAYOUTS}
    panels["training_varied"] = training_worlds(True)
    panels["validation_nominal"] = evaluation_worlds("validation", "nominal")
    for layout in LAYOUTS:
        if any(earliest_patient_exit_bound(w.scenario) - 2 < w.scenario.seal_tick for w in panels[layout]):
            raise ValueError(f"{layout}: seal might occur after the patient's earliest gate entry")
    protocol = {
        "source_revision": source_revision(), "pilot_seeds": SEEDS, "evaluation_seed_offset": EVAL_SEED_OFFSET,
        "layout_positions": LAYOUTS, "fresh_layouts": tuple(FRESH_LAYOUTS), "action_draws": ACTION_DRAWS,
        "fit": FIT, "conditions": {TRAIN_CONDITION: PILOT_CONDITIONS[TRAIN_CONDITION]},
        "policy_conditions": ACTOR_POLICIES, "rules": RULE_POLICIES, "salvage_target": 0.95,
        "worlds": {name: {"sha256": fingerprint(worlds), "episodes": len(worlds), **certify_worlds(worlds)}
                   for name, worlds in panels.items()},
    }
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(protocol, indent=2) + "\n")


def score(protocol: Path, out: Path, checkpoint: Path | None = None) -> None:
    design = json.loads(protocol.read_text(encoding="utf-8"))
    panels = {layout: confirmation_worlds(layout) for layout in LAYOUTS}
    for layout, worlds in panels.items():
        if design["worlds"][layout]["sha256"] != fingerprint(worlds):
            raise ValueError(f"{layout} test cases differ from the frozen protocol")
    if checkpoint is None:
        policies = dict(zip(RULE_POLICIES, (SharedStagingScoutPolicy(), CoordinatedStagingScout())))
        metadata = {"seed": None}
        draws = (0,)
        filename = "rules.json.gz"
    else:
        actor, config = load_actor(checkpoint)
        if (config["protocol_sha256"] != digest(protocol) or config["seed"] not in SEEDS
                or config["condition"] != TRAIN_CONDITION):
            raise ValueError("checkpoint does not match the frozen confirmation fit")
        policies = dict(zip(ACTOR_POLICIES, (GateCrossingGuard(actor, retreat_on_cut=True), FireRetreatGuard(actor),
                                           FireRetreatGuard(PlannedNavigationPolicy(actor)))))
        metadata = {"seed": config["seed"], "training_config": config, "checkpoint_sha256": digest(checkpoint)}
        draws = ACTION_DRAWS
        filename = f"seed_{config['seed']}.json.gz"
    results = {}
    for label, policy in policies.items():
        results[label] = {layout: evaluate_layout(policy, worlds, draws) for layout, worlds in panels.items()}
        print(f"seed {metadata['seed']} finished {label}", flush=True)
    write_results(out / filename, {**metadata, "protocol_sha256": digest(protocol), "conditions": results})


def store_trace(path: Path, episode: list[dict]) -> None:
    replay_episode(episode)
    with path.open("x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, allow_nan=False) + "\n" for row in episode)


def death_details(trace: list[dict]) -> list[dict]:
    details = []
    for row in trace:
        for death in row["deaths"]:
            agent = death["agent"]
            prefix = trace[:row["tick"] + 1]
            warnings = []
            for step in prefix:
                r, c = step["before"]["agents"][agent]["pos"]
                if any(max(abs(r - fr), abs(c - fc)) <= VIEW // 2 for fr, fc in step["before"]["burning"]):
                    warnings.append(step)
            seals = {t["entity"] for step in prefix for t in step["gate_observations"]
                     if t["origin"] == agent and t["predicate"] == "SEALED"}
            seals.update(t["entity"] for step in prefix for packet in step["packets"] if agent in packet["recipients"]
                         for t in packet["payload"].get("tokens", ()) if t["kind"] == "GATE" and t["predicate"] == "SEALED")
            details.append({"agent": agent, "tick": row["tick"], "cell": row["after"]["agents"][agent]["pos"],
                            "first_visible_fire": warnings[0]["tick"] if warnings else None, "seal_evidence": sorted(seals),
                            "waits_with_fire_visible": sum(step["actions"][agent] == WAIT for step in warnings)})
    return details


def diagnose(source: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = source / "training" / "shared_varied_local_s302" / "checkpoint.pt"
    with gzip.open(source / "scores" / "shared_varied_local_guarded_s302.json.gz", "rt", encoding="utf-8") as stream:
        archived = json.load(stream)
    if digest(checkpoint) != archived["checkpoint_sha256"]:
        raise ValueError("the seed 302 actor does not match its archived scores")
    actor, _ = load_actor(checkpoint)
    control = GateCrossingGuard(actor, retreat_on_cut=True)
    candidate = FireRetreatGuard(actor)
    lower = tuple(w for w in evaluation_worlds("nominal", "lower_kit") if len(w.scenario.seals) == 2)
    revised = evaluate_layout(candidate, lower, ACTION_DRAWS)
    expected = {(row["pair_id"], row["action_seed"]): row
                for row in archived["conditions"]["shared_varied_local_guarded"]["lower_kit"] if row["seal"] == "both"}
    pairs = {(row["pair_id"], row["action_seed"]): row for row in revised}
    replays = []
    for w in lower:
        cfg = w.scenario
        for draw in ACTION_DRAWS:
            key = (cfg.pair_id, draw)
            saved = expected[key]
            if not saved["mobile_dead"]:
                continue
            torch.manual_seed(3 * w.seed + draw)
            trace = record_episode(control, cfg, w.seed, label="archived crossing guard")
            original = replay_episode(trace)
            if any(original[field] != saved[field] for field in REPLAY_CHECK):
                raise ValueError(f"archived lower-kit episode does not replay at {key}")
            if not replays:
                store_trace(out / "lower-kit-before.jsonl", trace)
                torch.manual_seed(3 * w.seed + draw)
                trace_new = record_episode(candidate, cfg, w.seed, label="visible-fire retreat")
                store_trace(out / "lower-kit-after.jsonl", trace_new)
                if any(replay_episode(trace_new)[field] != pairs[key][field] for field in REPLAY_CHECK):
                    raise ValueError(f"lower-kit retreat example differs from the matched evaluation at {key}")
            replays.append({"pair_id": cfg.pair_id, "action_seed": draw, "deaths": death_details(trace),
                            "new_mobile_safe": pairs[key]["mobile_safe"], "new_mobile_dead": pairs[key]["mobile_dead"]})
    world = next(w for w in evaluation_worlds("validation", "shifted")
                 if w.scenario.seals == ("A",) and w.scenario.seal_tick == 16)
    timings = {}
    for label, policy in (("shared", SharedStagingScoutPolicy()), ("coordinated", CoordinatedStagingScout()),
                          ("oracle", OraclePolicy())):
        trace = record_episode(policy, world.scenario, world.seed, label=label)
        store_trace(out / f"shifted-gate-a-{label}.jsonl", trace)
        timings[label] = evaluate_layout(policy, (world,), (0,))[0]
    result = {"checkpoint_sha256": digest(checkpoint), "archived_infeasible_episodes": len(expected),
              "replays": replays, "revised_lower_kit": revised, "late_gate_a": timings,
              "stage_bound": postseal_carry_bound(world.scenario, staging=((4, 2),)),
              "shelter_side_bound": postseal_carry_bound(world.scenario)}
    write_results(out / "diagnosis.json.gz", result)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("freeze")
    manifest.add_argument("path", type=Path)
    fits = commands.add_parser("fit")
    fits.add_argument("--protocol", type=Path, required=True)
    fits.add_argument("--seed", type=int, choices=SEEDS, required=True)
    fits.add_argument("--out", type=Path, required=True)
    scores = commands.add_parser("score")
    scores.add_argument("--protocol", type=Path, required=True)
    scores.add_argument("--checkpoint", type=Path)
    scores.add_argument("--out", type=Path, required=True)
    replay = commands.add_parser("diagnose")
    replay.add_argument("--source", type=Path, required=True)
    replay.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0 for matched simulator replays")
    torch.set_num_threads(1)
    if args.command == "freeze":
        freeze(args.path)
    elif args.command == "fit":
        checkpoint = train_fit(args.protocol, TRAIN_CONDITION, args.seed, args.out)
        score(args.protocol, args.out / "scores", checkpoint)
    elif args.command == "score":
        score(args.protocol, args.out, args.checkpoint)
    else:
        diagnose(args.source, args.out)


if __name__ == "__main__":
    main()
