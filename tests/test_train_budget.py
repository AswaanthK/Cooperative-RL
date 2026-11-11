"""T04: training can be budgeted by joint steps; the iteration budget still works."""
import json
from pathlib import Path

import yaml

from mappo.train import budget_reached, main

REPO = Path(__file__).resolve().parents[1]


def test_budget_rule():
    assert budget_reached(5, 10, {"iterations": 5, "total_joint_steps": None})
    assert not budget_reached(4, 10, {"iterations": 5})
    # a step budget overrides the iteration budget in both directions
    assert not budget_reached(99, 999, {"iterations": 5, "total_joint_steps": 1000})
    assert budget_reached(1, 1000, {"iterations": 5, "total_joint_steps": 1000})


def _tiny_config(tmp_path, **overrides):
    cfg = yaml.safe_load(open(REPO / "configs" / "mappo_8x8.yaml"))
    cfg.update(episodes_per_iter=2, ppo_epochs=1, num_minibatches=1, print_every=1000, save_every=1000, **overrides)
    path = tmp_path / "tiny.yaml"
    yaml.safe_dump(cfg, open(path, "w"))
    return path


def _rows(run):
    return [json.loads(line) for line in open(run / "metrics.jsonl")]


def test_total_steps_flag_stops_at_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = main(["--config", str(_tiny_config(tmp_path)), "--run-name", "steps", "--total-steps", "150"])
    rows = _rows(run)
    per_iter_max = 2 * 60  # episodes_per_iter x horizon
    assert rows[-1]["joint_steps"] >= 150
    assert rows[-1]["joint_steps"] < 150 + per_iter_max  # overshoot at most one rollout
    assert all(r["joint_steps"] < 150 for r in rows[:-1])
    assert (run / "checkpoint.pt").exists()


def test_iterations_flag_still_works(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # even if the config carries a step budget, an explicit --iterations wins
    cfg = _tiny_config(tmp_path, total_joint_steps=10**9)
    run = main(["--config", str(cfg), "--run-name", "iters", "--iterations", "2"])
    assert [r["iter"] for r in _rows(run)] == [1, 2]
