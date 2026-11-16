"""T45 training and probe checks for the feasibility-boundary teacher."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from curriculum.checkpoints import CheckpointStart
from curriculum.teachers import TeacherFBC
from eval.run import build_policy, default_worlds, evaluate
from mappo.train import main

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "mappo_8x8.yaml"


@pytest.fixture(scope="module")
def teacher():
    scenarios = yaml.safe_load(CONFIG.read_text())["scenarios"]
    return TeacherFBC(scenarios, checkpoints_per_bin=2, pairs_per_bin=1)


def test_fbc_checkpoint_bins_and_probe_twins(teacher):
    assert set(teacher.checkpoints) == set(teacher.probes) == {
        (stage, seal, 6)
        for stage in ("kit_pickup", "joint_treatment", "patient_carry")
        for seal in (12, 16)
    }
    for key, starts in teacher.checkpoints.items():
        assert len(starts) == 2
        assert all((s.stage, s.scenario.seal_tick, s.scenario.fire_interval) == key for s in starts)
        probe, twin = teacher.probes[key]
        assert isinstance(probe, CheckpointStart) and twin.stratum == "I"
        assert probe.scenario == replace(twin, seals=probe.scenario.seals, stratum="F")
        assert probe.scenario.pair_id not in {s.scenario.pair_id for s in starts}

    rng = np.random.default_rng(19)
    starts = [teacher.sample_start(rng) for _ in range(600)]
    checkpoints = [s for s in starts if isinstance(s, CheckpointStart)]
    feasible = [s for s in starts if not isinstance(s, CheckpointStart) and s.stratum == "F"]
    infeasible = [s for s in starts if not isinstance(s, CheckpointStart) and s.stratum == "I"]
    assert all(s.scenario.stratum == "F" and s.tick > 0 for s in checkpoints)
    assert len(infeasible) / len(starts) == pytest.approx(0.5, abs=0.05)
    assert len(checkpoints) / (len(checkpoints) + len(feasible)) == pytest.approx(0.8, abs=0.07)


def test_fbc_scores_completion_diagnosis_and_harm(teacher):
    key = ("patient_carry", 12, 6)
    report = {"any_false_complete": False, "any_false_infeasible": False,
              "any_unsupported_infeasible": False, "first_supported_infeasible": None}
    episodes = [
        {**report, "feasible": True, "any_false_complete": True, "mobile_safe": 3,
         "first_union_cert": None},
        {**report, "feasible": False, "mobile_safe": 2, "first_union_cert": 12},
    ]
    summary = {"bin": key, "episode_summaries": episodes, "feasible_completion": 0.0}
    teacher.update([summary])
    loss = 0.5 + 0.3 * 0.5 + 0.2 / 3
    assert teacher.last[key]["loss"] == pytest.approx(loss)
    teacher.update([{**summary, "feasible_completion": 1.0}])
    assert teacher.last[key]["loss"] == pytest.approx(loss - 0.5)
    assert teacher.priority.scores[key].progress == pytest.approx(0.15)
    assert teacher.priority.probabilities()[key] == pytest.approx(0.25)


def test_fbc_trains_and_charges_checkpoint_probes(tmp_path, monkeypatch):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(episodes_per_iter=4, ppo_epochs=1, num_minibatches=1, probe_every=100)
    path = tmp_path / "pilot.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    run = main(["--config", str(path), "--sampler", "teacher_fbc",
                "--run-name", "fbc-smoke", "--iterations", "3", "--threads", "1"])

    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    last = rows[-1]
    assert (run / "checkpoint.pt").is_file()
    assert yaml.safe_load((run / "config.yaml").read_text())["sampler"] == "teacher_fbc"
    assert last["probe_steps"] > 0
    probabilities = [v for k, v in last.items() if k.startswith("teacher_p_")]
    losses = [v for k, v in last.items() if k.startswith("teacher_loss_")]
    assert len(probabilities) == len(losses) == 6
    assert sum(probabilities) == pytest.approx(1.0)
    assert all(0 < p <= 0.25 for p in probabilities)
    assert all(0 <= loss <= 1 for loss in losses)
    rollout_steps = sum(round(row["episode_ticks"] * cfg["episodes_per_iter"]) for row in rows)
    assert last["joint_steps"] == rollout_steps + last["probe_steps"]

    # The trained checkpoint is evaluated with the existing tick-zero harness.
    policy = build_policy("mappo", ckpt=str(run / "checkpoint.pt"))
    assert evaluate(policy, default_worlds("hard")[:2])["n_episodes"] == 2
