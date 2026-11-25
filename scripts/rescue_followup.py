"""Run the rescue timing and layout follow-up with matched worlds."""

from __future__ import annotations

import argparse
from functools import partial
import gzip
import json
import os
from pathlib import Path
import platform

import torch

from baselines.crossing_guard import GateCrossingGuard
from baselines.faster_scout import FasterScoutRulePolicy, SharedStagingScoutPolicy
from coop_rescue import NUM_ACTIONS, STATUSES
from eval.policy import MappoPolicy
from eval.publication_worlds import certify_worlds, fingerprint
from eval.rescue_followup import (
    ACTION_DRAWS, DIAGNOSTIC_LAYOUTS, TEST_LAYOUTS, BlueprintPolicy, blueprint, evaluate_layout,
    evaluation_worlds, training_worlds,
)
from eval.run import evaluate
from mappo.demonstration import fit_epoch, record_demonstrations
from mappo.model import Actor
from scripts.comparison import REPO, digest, source_revision

ORIGINAL_SEEDS = tuple(range(200, 210))
PILOT_SEEDS = (300, 301, 302)
PILOT_CONDITIONS = {
    "faster_nominal_local": ("faster_scout", False, False),
    "shared_nominal_local": ("shared_staging_scout", False, False),
    "shared_nominal_blueprint": ("shared_staging_scout", False, True),
    "shared_varied_local": ("shared_staging_scout", True, False),
    "shared_varied_blueprint": ("shared_staging_scout", True, True),
}
TEACHERS = {"faster_scout": FasterScoutRulePolicy, "shared_staging_scout": SharedStagingScoutPolicy}
FIT = {"epochs": 36, "validation_interval": 4, "lr": 0.001, "batch_size": 32, "rescue_weight": 1.0}


def write_results(path: Path, result: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with gzip.open(temporary, "xt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
    temporary.replace(path)


def score_panel(policy, layouts: tuple[str, ...], *, suite: str = "nominal", draws: tuple = ACTION_DRAWS) -> dict:
    return {layout: evaluate_layout(policy, evaluation_worlds(suite, layout), draws) for layout in layouts}


def verify_original(source: Path, seed: int) -> tuple[Path, str]:
    manifest_hash = digest(source / "manifest.json")
    if manifest_hash != digest(REPO / "docs/publication-study/manifest.json"):
        raise ValueError("source manifest does not match the publication study")
    slot = source / "jobs" / "confirmation" / f"faster_scout_imitation_s{seed}"
    name = "demonstration/checkpoint.pt"
    expected = json.loads((slot / "receipt.json").read_text(encoding="utf-8"))["sha256"][name]
    checkpoint = slot / name
    if digest(checkpoint) != expected:
        raise ValueError(f"seed {seed} checkpoint does not match its archived receipt")
    return checkpoint, manifest_hash


def diagnose(source: Path, seed: int, out: Path) -> None:
    checkpoint, manifest_hash = verify_original(source, seed)
    archived = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if archived["cfg"]["seed"] != seed or archived["cfg"]["study_manifest_sha256"] != manifest_hash:
        raise ValueError("archived actor metadata does not identify the declared slot")
    actor = MappoPolicy._new_actor()
    actor.load_state_dict(archived["actor"])
    policy = MappoPolicy(actor)
    scores = {}
    for label, candidate in (
        ("saved_actor", policy),
        ("crossing_guard", GateCrossingGuard(policy)),
        ("guard_and_retreat", GateCrossingGuard(policy, retreat_on_cut=True)),
    ):
        scores[label] = score_panel(candidate, DIAGNOSTIC_LAYOUTS)
        print(f"seed {seed} completed {label}", flush=True)
    write_results(out / f"saved_s{seed}.json.gz", {
        "seed": seed, "checkpoint_sha256": digest(checkpoint), "parent_manifest_sha256": manifest_hash,
        "runtime": platform.platform(), "torch": str(torch.__version__), "conditions": scores,
    })


def rules(out: Path, suite: str) -> None:
    scores = {
        "faster_scout": score_panel(FasterScoutRulePolicy(), tuple(TEST_LAYOUTS), suite=suite, draws=(0,)),
        "shared_staging_scout": score_panel(SharedStagingScoutPolicy(), tuple(TEST_LAYOUTS), suite=suite, draws=(0,)),
    }
    write_results(out / f"rules_{suite}.json.gz", {"suite": suite, "conditions": scores})


def train_fit(protocol: Path, condition: str, seed: int, out: Path) -> Path:
    plan = json.loads(protocol.read_text(encoding="utf-8"))
    if plan["source_revision"] != source_revision():
        raise ValueError("follow-up fit requires the source revision pinned in the protocol")
    teacher, varied, reveal = PILOT_CONDITIONS[condition]
    if seed not in plan["pilot_seeds"] or tuple(plan["conditions"][condition]) != (teacher, varied, reveal):
        raise ValueError("condition or seed is outside the frozen pilot")
    worlds = training_worlds(varied)
    val_worlds = evaluation_worlds("validation", "nominal")
    for name, cases in (("training_varied" if varied else "training_nominal", worlds),
                        ("validation_nominal", val_worlds)):
        if fingerprint(cases) != plan["worlds"][name]["sha256"]:
            raise ValueError(f"{name} worlds differ from the protocol")
    if dict(plan["fit"]) != FIT or tuple(plan["action_draws"]) != ACTION_DRAWS:
        raise ValueError("fit settings or evaluation draws differ from the protocol")
    name = f"{condition}_s{seed}"
    run = out / "training" / name
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    demos = record_demonstrations(worlds, TEACHERS[teacher](), context=partial(blueprint, reveal=reveal))
    actor = Actor(demos.obs.shape[-1], NUM_ACTIONS)
    optimizer = torch.optim.Adam(actor.parameters(), lr=FIT["lr"])
    policy = BlueprintPolicy(MappoPolicy(actor), reveal=reveal)
    config = {
        **FIT, "teacher": teacher, "varied_placements": varied, "public_blueprint": reveal,
        "seed": seed, "condition": condition, "expert_steps": demos.joint_steps, "training_worlds": len(worlds),
        "protocol_sha256": digest(protocol), "source_revision": plan["source_revision"],
        "python": platform.python_version(), "torch": str(torch.__version__), "platform": platform.platform(),
    }
    (run / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    validation_steps = 0
    with (run / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for epoch in range(1, FIT["epochs"] + 1):
            loss = fit_epoch(actor, optimizer, demos, batch_size=FIT["batch_size"],
                             rescue_weight=FIT["rescue_weight"], generator=generator)
            row = {"epoch": epoch, "loss": loss}
            if epoch % FIT["validation_interval"] == 0:
                with torch.random.fork_rng(devices=[]):
                    validation = evaluate(policy, val_worlds, seed=0, keep_episodes=True)
                validation_steps += sum(e["ticks_charged"] for e in validation["episodes"])
                row.update(validation=validation["overall"], validation_steps=validation_steps)
                print(f"{name} epoch {epoch}: {validation['overall']['feasible_completion']:.2%} rescue, "
                      f"{validation['overall']['infeasible_salvage']:.2%} salvage", flush=True)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
    checkpoint = run / "checkpoint.pt"
    torch.save({"actor": actor.state_dict(), "cfg": config, "epoch": FIT["epochs"]}, checkpoint)
    return checkpoint


def fit(protocol: Path, condition: str, seed: int, out: Path) -> None:
    checkpoint = train_fit(protocol, condition, seed, out)
    evaluate_fit(protocol, checkpoint, out / "scores")


def evaluate_fit(protocol: Path, checkpoint: Path, out: Path, *, guarded: bool = False) -> None:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["cfg"]
    if config["protocol_sha256"] != digest(protocol) or saved["epoch"] != FIT["epochs"]:
        raise ValueError("checkpoint is outside the frozen follow-up fit")
    plan = json.loads(protocol.read_text(encoding="utf-8"))
    for layout in TEST_LAYOUTS:
        if fingerprint(evaluation_worlds("nominal", layout)) != plan["worlds"][f"nominal_{layout}"]["sha256"]:
            raise ValueError(f"{layout} test cases differ from the protocol")
    actor = Actor(saved["actor"]["enc.0.weight"].shape[1] - len(STATUSES), NUM_ACTIONS)
    actor.load_state_dict(saved["actor"])
    policy = BlueprintPolicy(MappoPolicy(actor), reveal=config["public_blueprint"])
    base = config["condition"]
    label = f"{base}_guarded" if guarded else base
    if guarded:
        policy = GateCrossingGuard(policy, retreat_on_cut=True)
    scores = score_panel(policy, tuple(TEST_LAYOUTS))
    write_results(out / f"{label}_s{config['seed']}.json.gz", {
        "seed": config["seed"], "condition": label, "checkpoint_sha256": digest(checkpoint),
        "training_config": config, "conditions": {label: scores},
    })


def freeze(path: Path) -> None:
    panels = {f"{split}_{layout}": evaluation_worlds(split, layout)
              for split in ("nominal", "validation") for layout in TEST_LAYOUTS}
    panels["training_nominal"] = training_worlds(False)
    panels["training_varied"] = training_worlds(True)
    design = {
        "source_revision": source_revision(), "diagnostic_seeds": ORIGINAL_SEEDS, "pilot_seeds": PILOT_SEEDS,
        "layout_positions": TEST_LAYOUTS, "action_draws": ACTION_DRAWS,
        "fit": FIT, "conditions": PILOT_CONDITIONS,
        "worlds": {name: {"sha256": fingerprint(worlds), "episodes": len(worlds), **certify_worlds(worlds)}
                   for name, worlds in panels.items()},
    }
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(design, stream, indent=2)
        stream.write("\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    saved = commands.add_parser("diagnose")
    saved.add_argument("--source", type=Path, required=True)
    saved.add_argument("--seed", type=int, choices=ORIGINAL_SEEDS, required=True)
    saved.add_argument("--out", type=Path, required=True)
    rule = commands.add_parser("rules")
    rule.add_argument("--suite", choices=("nominal", "validation"), required=True)
    rule.add_argument("--out", type=Path, required=True)
    manifest = commands.add_parser("freeze")
    manifest.add_argument("path", type=Path)
    train = commands.add_parser("fit")
    train.add_argument("--protocol", type=Path, required=True)
    train.add_argument("--condition", choices=tuple(PILOT_CONDITIONS), required=True)
    train.add_argument("--seed", type=int, choices=PILOT_SEEDS, required=True)
    train.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--protocol", type=Path, required=True)
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--guarded", action="store_true")
    args = parser.parse_args(argv)
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0 to match the publication study")
    torch.set_num_threads(1)
    if args.command == "diagnose":
        diagnose(args.source, args.seed, args.out)
    elif args.command == "rules":
        rules(args.out, args.suite)
    elif args.command == "fit":
        fit(args.protocol, args.condition, args.seed, args.out)
    elif args.command == "score":
        evaluate_fit(args.protocol, args.checkpoint, args.out, guarded=args.guarded)
    else:
        freeze(args.path)


if __name__ == "__main__":
    main()
