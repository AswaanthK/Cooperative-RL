"""Run a missing SIL seed or a matched multi-layout imitation and PPO pilot."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from scripts import exp4
from scripts.comparison import digest
from scripts.exp2 import MANIFEST

SIL_SEEDS = exp4.ALL_SEEDS[5:]
TRANSFER_SEEDS = exp4.FIRST5


def last_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8").splitlines()[-1])


def run(out: Path, mode: str, seed: int, threads: int) -> None:
    allowed = {"sil": SIL_SEEDS, "transfer": TRANSFER_SEEDS}
    if seed not in allowed[mode]:
        raise ValueError(f"seed {seed} is outside the plan for {mode}")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0 for the simulator")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    runs = out / "runs"
    cfg = exp4.run_config("demo_sil", seed)
    condition = "demo_sil"
    bc_run = None
    if mode == "transfer":
        condition = "transfer_sil"
        bc_run = runs / f"exp4_transfer_bc_s{seed}"
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        imitation = manifest["imitation"]
        subprocess.run([
            sys.executable, "-u", "-m", "mappo.demonstration", "--out", str(bc_run),
            "--study-manifest", str(MANIFEST), "--varied-layouts", "--teacher", "faster_scout",
            "--rescue-weight", "1", "--seed", str(seed), "--threads", str(threads),
            "--epochs", str(imitation["epochs"]), "--validate-every", str(imitation["validate_every"]),
            "--batch-size", str(imitation["batch_size"]), "--lr", str(imitation["lr"]),
        ], check=True)
        checkpoint = bc_run / "checkpoint.pt"
        metrics = last_metrics(bc_run / "metrics.jsonl")
        if metrics["epoch"] != imitation["epochs"] or not metrics["checkpoint_selected"]:
            raise ValueError("the multi-layout actor did not finish its planned training")
        bc_config = json.loads((bc_run / "config.json").read_text(encoding="utf-8"))
        cfg["actor_initialization"] = {
            "checkpoint": str(checkpoint), "sha256": digest(checkpoint), "charge_to_budget": False,
            "expert_steps": bc_config["demonstration_steps"], "validation_steps": metrics["validation_steps"],
        }
        cfg["demonstrations"] = {**cfg["demonstrations"], "varied_layouts": True}
        cfg["scenarios"]["placements"] = exp4.PLACEMENTS

    config_path = out / "planned-config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    training = runs / f"exp4_{condition}_s{seed}"
    subprocess.run([
        sys.executable, "-u", "-m", "mappo.train", "--config", str(config_path),
        "--run-name", str(training), "--threads", str(threads),
    ], check=True)
    metrics = last_metrics(training / "metrics.jsonl")
    final = training / "checkpoint.pt"
    state = torch.load(final, map_location="cpu", weights_only=True)
    if not (state["joint_steps"] == metrics["joint_steps"] and metrics["rollout_steps"] >= exp4.STEPS):
        raise ValueError("final checkpoint does not match the 1M-rollout-step plan")
    exp4.score(runs, out, condition, seed, layouts=True)
    scores = [out / f"{condition}_s{seed}.json"]
    if bc_run is not None:
        exp4.score(runs, out, "transfer_bc", seed, layouts=True)
        scores.append(out / f"transfer_bc_s{seed}.json")
    (out / "receipt.json").write_text(json.dumps({
        "mode": mode, "seed": seed, "threads": threads, "torch": str(torch.__version__),
        "job_id": os.environ.get("SLURM_JOB_ID"), "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "manifest_sha256": digest(MANIFEST), "config_sha256": digest(config_path),
        "checkpoint_sha256": digest(final), "initial_actor_sha256": cfg["actor_initialization"]["sha256"],
        "rollout_steps": metrics["rollout_steps"], "ppo_probe_steps": metrics.get("probe_steps", 0),
        "expert_steps_in_initial_bank": cfg["actor_initialization"]["expert_steps"],
        "initial_actor_validation_steps": cfg["actor_initialization"]["validation_steps"],
        "score_sha256": {score.name: digest(score) for score in scores},
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sil", "transfer"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.out, args.mode, args.seed, args.threads)


if __name__ == "__main__":
    main()
