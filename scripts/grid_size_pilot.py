"""Run the matched imitation and cross-grid evaluation pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform

import torch

from analysis.rescue_followup import read_json
from baselines.faster_scout import SharedStagingScoutPolicy
from baselines.oracle_policy import OraclePolicy
from coop_rescue import AGENT_IDS, NUM_ACTIONS
from eval.grid_size_pilot import GRID_SIZES, SPLITS, certify_cut, grid_worlds
from eval.policy import MappoPolicy
from eval.publication_worlds import fingerprint
from eval.rescue_followup import ACTION_DRAWS, evaluate_layout
from eval.run import evaluate
from mappo.demonstration import fit_epoch, record_demonstrations
from mappo.model import Actor
from scripts.comparison import digest, source_revision
from scripts.rescue_followup import FIT, write_results

SEEDS = (500, 501, 502)
RULES = {"scout": SharedStagingScoutPolicy, "oracle": OraclePolicy}


def save_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def freeze(path: Path) -> None:
    panels = {}
    for size in GRID_SIZES:
        panels[str(size)] = {}
        for split in SPLITS:
            worlds = grid_worlds(size, split)
            panels[str(size)][split] = {"sha256": fingerprint(worlds), "worlds": len(worlds),
                                        "earliest_gate_entry_bound": certify_cut(worlds)}
    save_json(path, {"source_revision": source_revision(), "grid_sizes": GRID_SIZES, "seeds": SEEDS,
                     "action_draws": ACTION_DRAWS, "fit": FIT, "panels": panels})


def checked_worlds(plan: dict, size: int, split: str) -> tuple:
    worlds = grid_worlds(size, split)
    panel = plan["panels"][str(size)][split]
    if panel["sha256"] != fingerprint(worlds) or panel["worlds"] != len(worlds):
        raise ValueError(f"the {size}×{size} {split} worlds differ from the frozen protocol")
    return worlds


def verify_witnesses(scores: list[dict], label: str) -> None:
    for ep in scores:
        if ep["full_completion"] != ep["feasible"] or ep["mobile_safe"] != len(AGENT_IDS):
            raise ValueError(f"{label} witness failed in {ep['pair_id']} with seal {ep['seal']}")


def run_rules(protocol: Path, size: int, out: Path) -> None:
    plan = read_json(protocol)
    worlds = checked_worlds(plan, size, "test")
    panels = {}
    for name, policy in RULES.items():
        scores = evaluate_layout(policy(), worlds, (0,))
        verify_witnesses(scores, f"{size}×{size} {name}")
        panels[name] = scores
        print(f"{size}×{size} {name} verified {len(scores)} episodes", flush=True)
    write_results(out / f"rules_grid{size}.json.gz", {"grid_size": size, "protocol_sha256": digest(protocol),
                                                     "policies": panels})


def score(protocol: Path, checkpoint: Path, out: Path) -> None:
    plan = read_json(protocol)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["cfg"]
    if (config["protocol_sha256"] != digest(protocol) or config["seed"] not in plan["seeds"]
            or config["grid_size"] not in plan["grid_sizes"] or saved["epoch"] != FIT["epochs"]):
        raise ValueError("checkpoint does not match the frozen pilot")
    actor = MappoPolicy._new_actor()
    actor.load_state_dict(saved["actor"])
    policy = MappoPolicy(actor)
    scores = {}
    for size in GRID_SIZES:
        worlds = checked_worlds(plan, size, "test")
        scores[str(size)] = evaluate_layout(policy, worlds, tuple(plan["action_draws"]))
        print(f"trained on {config['grid_size']}×{config['grid_size']}, seed {config['seed']} scored on {size}×{size}",
              flush=True)
    name = f"grid{config['grid_size']}_s{config['seed']}"
    write_results(out / f"{name}.json.gz", {"checkpoint_sha256": digest(checkpoint), "training_config": config,
                                           "test_sizes": scores})


def fit(protocol: Path, size: int, seed: int, out: Path) -> None:
    plan = read_json(protocol)
    if (plan["source_revision"] != source_revision() or seed not in plan["seeds"] or plan["fit"] != FIT
            or tuple(plan["grid_sizes"]) != GRID_SIZES or tuple(plan["action_draws"]) != ACTION_DRAWS):
        raise ValueError("this fit does not match the frozen source and settings")
    protocol_hash = digest(protocol)
    for test_size in GRID_SIZES:
        rules = read_json(out / "scores" / f"rules_grid{test_size}.json.gz")
        if rules["protocol_sha256"] != protocol_hash or rules["grid_size"] != test_size:
            raise ValueError("verify both grids against the frozen protocol before fitting")

    training = checked_worlds(plan, size, "train")
    validation = checked_worlds(plan, size, "validation")
    run = out / "training" / f"grid{size}_s{seed}"
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    demos = record_demonstrations(training, SharedStagingScoutPolicy())
    actor = Actor(demos.obs.shape[-1], NUM_ACTIONS)
    optimizer = torch.optim.Adam(actor.parameters(), lr=FIT["lr"])
    policy = MappoPolicy(actor)
    config = {**FIT, "seed": seed, "grid_size": size, "protocol_sha256": protocol_hash,
              "source_revision": plan["source_revision"], "training_worlds": len(training),
              "expert_steps": demos.joint_steps, "python": platform.python_version(), "torch": str(torch.__version__)}
    save_json(run / "config.json", config)
    validation_steps = 0
    with (run / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for epoch in range(1, FIT["epochs"] + 1):
            loss = fit_epoch(actor, optimizer, demos, batch_size=FIT["batch_size"],
                             rescue_weight=FIT["rescue_weight"], generator=generator)
            row = {"epoch": epoch, "loss": loss}
            if epoch % FIT["validation_interval"] == 0:
                with torch.random.fork_rng(devices=[]):
                    val = evaluate(policy, validation, seed=0, keep_episodes=True)
                validation_steps += sum(ep["ticks_charged"] for ep in val["episodes"])
                row.update(validation=val["overall"], validation_steps=validation_steps)
                print(f"grid {size} seed {seed} epoch {epoch}: {val['overall']['feasible_completion']:.2%} rescue, "
                      f"{val['overall']['infeasible_salvage']:.2%} salvage", flush=True)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
    checkpoint = run / "checkpoint.pt"
    torch.save({"actor": actor.state_dict(), "cfg": config, "epoch": FIT["epochs"]}, checkpoint)
    del demos
    score(protocol, checkpoint, out / "scores")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("freeze")
    manifest.add_argument("path", type=Path)
    for action in ("rules", "fit", "score"):
        command = commands.add_parser(action)
        command.add_argument("--protocol", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if action in ("rules", "fit"):
            command.add_argument("--size", type=int, choices=GRID_SIZES, required=True)
        if action == "fit":
            command.add_argument("--seed", type=int, choices=SEEDS, required=True)
        if action == "score":
            command.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0 for matched simulator runs")
    torch.set_num_threads(1)
    if args.command == "freeze":
        freeze(args.path)
    elif args.command == "rules":
        run_rules(args.protocol, args.size, args.out)
    elif args.command == "fit":
        fit(args.protocol, args.size, args.seed, args.out)
    else:
        score(args.protocol, args.checkpoint, args.out)


if __name__ == "__main__":
    main()
