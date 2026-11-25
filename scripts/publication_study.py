"""Freeze the publication experiment and run one predeclared study slot."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import torch
import yaml

from eval.policy import MappoPolicy
from eval.publication import evaluate_study
from eval.publication_worlds import SUITES, SPLIT_SEED, certify_worlds, excluded_layouts, fingerprint, start_groups, suite_worlds
from eval.run import build_policy
from scripts.comparison import REPO, digest, source_revision

CONFIRMATION_SEEDS = list(range(200, 210))
PILOT_SEEDS = list(range(100, 103))
CORE = ("uniform", "teacher_p", "scout_imitation", "no_treatment_labels")
FASTER = "faster_scout_imitation"
RULES = {
    "always_evacuate": "baselines.evacuate:AlwaysEvacuatePolicy",
    "fixed_retreat": "baselines.retreat_time:RetreatTime",
    "scout_rule": "baselines.scout_rule:ScoutRulePolicy",
    "faster_scout_rule": "baselines.faster_scout:FasterScoutRulePolicy",
    "oracle": "baselines.oracle_policy:OraclePolicy",
}
PHASES = ("core", "long", "pilot", "faster", "rules")


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare_manifest(smoke: bool = False) -> dict:
    groups = start_groups()
    steps = {"confirmation": 200_000, "long": 2_000_000, "pilot": 200_000}
    if smoke:
        steps = dict.fromkeys(steps, 2_000)
    ppo = yaml.safe_load((REPO / "configs/mappo_8x8.yaml").read_text(encoding="utf-8"))
    ppo.pop("seed")
    ppo.update(probe_every=300 if smoke else 2_500, probe_context_rng=True)
    ppo["scenarios"].update(p_infeasible=1 / 3, excluded_layouts=excluded_layouts(groups))
    ppo["sampler_options"] = {"teacher_p": {"sampling_cap": 0.8}}
    suites = {name: suite_worlds(groups, name) for name in SUITES}
    witnessed = {name: suite[:3] if smoke else suite for name, suite in suites.items()}
    return {
        "version": 1, "smoke": smoke, "source_revision": source_revision(), "split_seed": SPLIT_SEED,
        "start_groups": groups, "case_ids": {name: sorted({w.scenario.pair_id for w in suite})
                                             for name, suite in witnessed.items() if name != "training"},
        "worlds_sha256": {name: fingerprint(suite) for name, suite in suites.items()},
        "witnesses": {name: certify_worlds(suite) for name, suite in witnessed.items()},
        "confirmation_seeds": CONFIRMATION_SEEDS[:1] if smoke else CONFIRMATION_SEEDS,
        "pilot_seeds": PILOT_SEEDS[:1] if smoke else PILOT_SEEDS,
        "long_seeds": CONFIRMATION_SEEDS[:1] if smoke else CONFIRMATION_SEEDS[:3],
        "core_conditions": list(CORE), "faster_condition": FASTER, "rules": RULES,
        "action_seeds": [0, 1, 2], "steps": steps,
        "checkpoint_selection": "fixed final rollout or epoch",
        "mappo": ppo, "imitation": {"epochs": 1 if smoke else 36, "validate_every": 1 if smoke else 4,
                                   "batch_size": 32, "lr": 0.001},
    }


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["version"] != 1 or manifest["source_revision"] != source_revision():
        raise ValueError("manifest version or source revision differs from this checkout")
    if manifest["start_groups"] != start_groups() or manifest["split_seed"] != SPLIT_SEED:
        raise ValueError("start groups differ from the frozen split")
    if manifest["mappo"]["scenarios"]["excluded_layouts"] != excluded_layouts(manifest["start_groups"]):
        raise ValueError("MAPPO exclusion list must cover every validation and test assignment")
    for name in SUITES:
        worlds = suite_worlds(manifest["start_groups"], name)
        if fingerprint(worlds) != manifest["worlds_sha256"][name]:
            raise ValueError(f"{name} world fingerprint failed")
    return manifest


def assignments(manifest: dict, batch: str) -> list[tuple[str, str, int | None]]:
    if batch == "rules":
        return [("rules", condition, None) for condition in RULES]
    if batch == "long":
        return [("long", "uniform", seed) for seed in manifest["long_seeds"]]
    if batch == "pilot":
        return [("pilot", condition, seed) for condition in ("scout_imitation", FASTER)
                for seed in manifest["pilot_seeds"]]
    conditions = CORE if batch == "core" else (FASTER,)
    return [("confirmation", condition, seed) for condition in conditions for seed in manifest["confirmation_seeds"]]


def train_slot(
    attempt: Path, manifest_path: Path, manifest: dict, phase: str, condition: str, seed: int, threads: int,
) -> tuple[Path, dict]:
    budget = manifest["steps"][phase]
    if condition in ("uniform", "teacher_p"):
        config = deepcopy(manifest["mappo"])
        config.update(seed=seed, sampler=condition, total_joint_steps=budget)
        config_path = attempt / "planned-config.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        training_dir = attempt / "runs" / "policy"
        module = "mappo.train"
        flags = ["--config", str(config_path), "--run-name", "policy"]
    else:
        training_dir = attempt / "demonstration"
        module = "mappo.demonstration"
        teacher = "faster_scout" if condition == FASTER else "scout"
        flags = ["--out", str(training_dir), "--study-manifest", str(manifest_path), "--seed", str(seed),
                 "--teacher", teacher, "--rescue-weight", "0" if condition == "no_treatment_labels" else "1"]
        for key, value in manifest["imitation"].items():
            flags.extend((f"--{key.replace('_', '-')}", str(value)))
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": str(threads),
           "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    with (attempt / "training.log").open("x", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-u", "-m", module, *flags, "--threads", str(threads)],
                       cwd=attempt, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    with (training_dir / "metrics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            final = json.loads(line)
    if module == "mappo.train":
        expert = 0
        probes = final.get("probe_steps", 0)
        student = final["joint_steps"] - probes
        if student + probes < budget:
            raise ValueError("MAPPO exited before the planned budget")
    else:
        expert = json.loads((training_dir / "config.json").read_text(encoding="utf-8"))["demonstration_steps"]
        probes, student = final["validation_steps"], 0
        if expert + probes > budget or final["epoch"] != manifest["imitation"]["epochs"]:
            raise ValueError("imitation training deviated from its scheduled budget")
    return training_dir / "checkpoint.pt", {
        "expert_steps": expert, "student_steps": student, "probe_steps": probes,
        "joint_steps": expert + student + probes,
    }


def run_slot(manifest_path: Path, batch: str, index: int, threads: int) -> Path:
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0 for reproducible simulator traces")
    if threads < 1 or threads > int(os.environ.get("SLURM_CPUS_PER_TASK", threads)):
        raise ValueError("threads must fit the CPU allocation")
    manifest_path = manifest_path.resolve()
    manifest = load_manifest(manifest_path)
    slots = assignments(manifest, batch)
    if not 0 <= index < len(slots):
        raise ValueError(f"task index must be between 0 and {len(slots) - 1} for {batch}")
    phase, condition, seed = slots[index]
    name = condition if seed is None else f"{condition}_s{seed}"
    root = manifest_path.parent
    output = root / "jobs" / phase / name
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"completed slot already exists: {output}")
    attempts = root / "attempts"
    attempts.mkdir(exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix=f"{phase}-{name}-", dir=attempts))
    print(f"{batch}[{index}] {phase}/{name} in {attempt}", flush=True)
    if phase == "rules":
        policy = build_policy(manifest["rules"][condition])
        cost = dict.fromkeys(("expert_steps", "student_steps", "probe_steps", "joint_steps"), 0)
    else:
        checkpoint, cost = train_slot(attempt, manifest_path, manifest, phase, condition, seed, threads)
        policy = MappoPolicy.from_checkpoint(str(checkpoint))
    torch.set_num_threads(1)
    suites = ("validation",) if phase == "pilot" else ("nominal", "shifted")
    draws = manifest["action_seeds"] if seed is not None else [0]
    rows, verified = evaluate_study(policy, manifest, suites, draws, attempt / "replay-examples.jsonl")
    write_json(attempt / "result.json", {
        "condition": condition, "phase": phase, "seed": seed, "manifest_sha256": digest(manifest_path),
        "source_revision": manifest["source_revision"], "cost": cost, "episodes": rows,
        "evaluation_steps": sum(row["ticks_charged"] for row in rows), "verified_replay_examples": verified,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "platform": platform.platform(), "threads": threads,
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    "slurm_array_id": os.environ.get("SLURM_ARRAY_JOB_ID")},
    })
    write_json(attempt / "receipt.json", {
        "sha256": {str(file.relative_to(attempt)): digest(file) for file in sorted(attempt.rglob("*")) if file.is_file()},
    })
    attempt.rename(output)
    print(f"completed {phase}/{name}, {len(rows)} scores, {verified} verified examples", flush=True)
    return output


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("manifest", type=Path)
    prepare.add_argument("--smoke", action="store_true")
    run = commands.add_parser("run")
    run.add_argument("manifest", type=Path)
    run.add_argument("batch", choices=PHASES)
    run.add_argument("index", type=int)
    run.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        write_json(args.manifest, prepare_manifest(args.smoke))
    else:
        run_slot(args.manifest, args.batch, args.index, args.threads)


if __name__ == "__main__":
    main()
