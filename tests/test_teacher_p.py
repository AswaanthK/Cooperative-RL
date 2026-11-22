"""Check return-progress priorities and the normal training entry point."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from curriculum.teachers import TeacherD, TeacherP
from mappo.train import main

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "mappo_8x8.yaml"


def test_return_progress_uses_matched_probes_and_shared_priority_rules():
    scenarios = yaml.safe_load(CONFIG.read_text())["scenarios"]
    scenarios.update(seal_ticks=[12, 14, 16], fire_intervals=[6, 8])
    teacher = TeacherP(scenarios, pairs_per_bin=1)
    assert teacher.probes == TeacherD(scenarios, pairs_per_bin=1).probes
    keys = list(teacher.probes)
    teacher.update([{"bin": key, "return": -20.0} for key in keys])
    assert all(score.progress == 0 for score in teacher.priority.scores.values())
    teacher.update([{"bin": key, "return": 20.0 if key == keys[0] else -20.0} for key in keys])
    probabilities = teacher.priority.probabilities()
    assert probabilities[keys[0]] > probabilities[keys[1]]
    assert sum(probabilities.values()) == pytest.approx(1)
    assert all(0 < probability <= 0.25 for probability in probabilities.values())
    assert teacher.priority.scores[keys[0]].progress > 0
    teacher.update([{"bin": keys[0], "return": -1000.0}])
    assert teacher.last[keys[0]]["loss"] == 1.0
    assert teacher.last[keys[0]]["return"] == -1000.0
    assert teacher.priority.scores[keys[0]].progress == 0
    before = teacher.state()
    with pytest.raises(ValueError, match="finite returns"):
        teacher.update([{"bin": keys[0], "return": 0}, {"bin": keys[1], "return": float("nan")}])
    assert teacher.state() == before
    with pytest.raises(ValueError, match="finite and increasing"):
        TeacherP(scenarios, return_bounds=(0.0, 0.0))


def test_teacher_p_trains_and_charges_probes(tmp_path, monkeypatch):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(episodes_per_iter=4, ppo_epochs=1, num_minibatches=1, probe_every=100)
    config = tmp_path / "pilot.yaml"
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    run = main(["--config", str(config), "--sampler", "teacher_p", "--run-name", "p-smoke",
                "--iterations", "3", "--threads", "1"])
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    last = rows[-1]
    assert (run / "checkpoint.pt").is_file()
    assert last["probe_steps"] > 0
    rollout_steps = sum(round(row["episode_ticks"] * cfg["episodes_per_iter"]) for row in rows)
    assert last["joint_steps"] == rollout_steps + last["probe_steps"]
    assert np.isfinite(last["teacher_return_s12_f6"])
    # Both timing bins are capped at 1/2 on the current hard configuration.
    assert last["teacher_p_s12_f6"] == last["teacher_p_s16_f6"] == 0.5
