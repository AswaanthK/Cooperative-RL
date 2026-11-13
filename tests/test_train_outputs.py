"""T18 periodic checkpoints and T21 action-usage metrics."""
import json
from pathlib import Path

import pytest
import torch
import yaml

from coop_rescue import ACTION_NAMES
from eval.policy import MappoPolicy
from mappo.train import main

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("train")
    cfg = yaml.safe_load(open(REPO / "configs" / "mappo_8x8.yaml"))
    cfg.update(episodes_per_iter=2, ppo_epochs=1, num_minibatches=1, print_every=1000, save_every=2,
               total_joint_steps=None, iterations=5)
    path = tmp / "tiny.yaml"
    yaml.safe_dump(cfg, open(path, "w"))
    import os
    old = os.getcwd()
    os.chdir(tmp)
    try:
        yield main(["--config", str(path), "--run-name", "t18", "--threads", "1"])
    finally:
        os.chdir(old)


def test_periodic_checkpoints_kept(run):
    ckpts = sorted(run.glob("checkpoint_*.pt"))
    assert len(ckpts) == 3  # iterations 2, 4, and the final 5
    steps = [torch.load(p, weights_only=False)["joint_steps"] for p in ckpts]
    assert steps == sorted(steps) and len(set(steps)) == 3
    latest = torch.load(run / "checkpoint.pt", weights_only=False)
    assert latest["joint_steps"] == steps[-1] and latest["iter"] == 5
    assert {"actor", "critic", "optimizer", "cfg"} <= set(latest)
    MappoPolicy.from_checkpoint(str(ckpts[0]))  # any periodic checkpoint is loadable for eval


def test_action_usage_logged(run):
    rows = [json.loads(line) for line in open(run / "metrics.jsonl")]
    for row in rows:
        fracs = [row[f"act_{a}"] for a in ACTION_NAMES]
        assert all(0.0 <= f <= 1.0 for f in fracs)
        assert sum(fracs) == pytest.approx(1.0)
