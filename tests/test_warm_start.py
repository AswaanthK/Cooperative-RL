"""The PPO entry point loads the planned actor and accounts for its prior data."""

import hashlib
import json
from pathlib import Path

import torch
import yaml

from mappo import train
from eval.policy import MappoPolicy


def test_warm_start_loads_weights_and_charges_initialization(tmp_path, monkeypatch):
    source = tmp_path / "initial.pt"
    actor = MappoPolicy.untrained(seed=42).actor
    torch.save({"actor": actor.state_dict(), "cfg": {"demonstration_steps": 50}}, source)
    config = Path(__file__).resolve().parents[1] / "configs" / "mappo_8x8.yaml"
    cfg = yaml.safe_load(config.read_text())
    cfg.update(
        episodes_per_iter=4, total_joint_steps=81,
        actor_initialization={
            "checkpoint": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "expert_steps": 50, "validation_steps": 30, "charge_to_budget": True,
        },
    )
    config = tmp_path / "warm.yaml"
    config.write_text(yaml.safe_dump(cfg))
    collect = train.collect
    calls = []

    def check_initial_weights(policy, *args, **kwargs):
        assert all(torch.equal(value, actor.state_dict()[key]) for key, value in policy.state_dict().items())
        calls.append(True)
        return collect(policy, *args, **kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "collect", check_initial_weights)
    run = train.main(["--config", str(config), "--run-name", "warm", "--threads", "1"])
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert calls == [True]
    assert rows[0]["joint_steps"] == rows[0]["rollout_steps"] + 80
    assert rows[0]["expert_steps"] == 50 and rows[0]["initial_validation_steps"] == 30
