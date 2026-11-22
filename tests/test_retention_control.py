"""Protect probe-selected models and verify one-decision curriculum steps."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from coop_rescue import AGENT_IDS, RescueParallelEnv
from curriculum.checkpoints import CheckpointStart
from curriculum.probes import ProbeResult
from curriculum.staged import TeacherRetainedFBC
from mappo import train
from mappo.rollout import treatment_positioned
from analysis.checkpoint_probes import checkpoint_probe_report

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "mappo_8x8.yaml"


@pytest.fixture
def teacher():
    options = yaml.safe_load(CONFIG.read_text())["scenarios"]
    return TeacherRetainedFBC(options, checkpoints_per_context=2, probes_per_context=2)


def observations(teacher, score=1.0, failed=None, salvage=1.0):
    return [{"bin": key,
             "feasible_completion": 0.0 if key[0] == failed else score,
             "infeasible_salvage": salvage}
            for key in teacher.probes]


def test_every_approach_transition_is_at_most_one_decision(teacher):
    for context in teacher._probes["tick_zero"]:
        for index in range(2):
            ticks = []
            for stage in teacher.stages:
                start = teacher._probes[stage][context][index]
                ticks.append(start.tick if isinstance(start, CheckpointStart) else 0)
            assert ticks[-1] == 0
            assert all(first - second in (0, 1) for first, second in zip(ticks, ticks[1:]))
    assert "before_treatment_1" in teacher.stages


def test_retained_skills_gate_advancement_and_trigger_recovery(teacher):
    teacher.update(observations(teacher))
    assert teacher.checkpoint_action == "save"
    teacher.update(observations(teacher))
    assert teacher.stage == "treatment_two_remaining"
    teacher.update(observations(teacher, failed="treatment_finish"))
    assert teacher.stage == "treatment_finish"
    assert teacher.checkpoint_action == "restore"
    assert teacher.state()["stage_revisits"] == 1
    assert teacher.state()["checkpoint_recoveries"] == 1
    assert {key[0] for key in teacher.probes} == {"treatment_finish", "treatment_two_remaining", "infeasible"}
    teacher.update(observations(teacher))
    teacher.update(observations(teacher))
    assert teacher.stage == "treatment_two_remaining"


def test_best_ranking_protects_partial_progress_and_logs_mobile_safety(teacher):
    teacher.update(observations(teacher, score=0.25))
    assert teacher.stage == "treatment_finish"
    teacher.update(observations(teacher, score=0.0))
    assert teacher.checkpoint_action == "restore"
    teacher.update(observations(teacher, score=1.0, salvage=0.5))
    assert teacher.checkpoint_action == "save"
    assert teacher.state()["validation_infeasible_salvage"] == 0.5
    before = teacher.state()
    with pytest.raises(ValueError, match="finite"):
        teacher.update(observations(teacher, score=float("nan")))
    assert teacher.state() == before


def test_training_restores_models_and_optimizer_without_rewinding_budget(tmp_path, monkeypatch, teacher):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(episodes_per_iter=4, ppo_epochs=1, num_minibatches=1, probe_every=1)
    cfg["sampler_options"] = {"teacher_fbc_retained": {"checkpoints_per_context": 2, "probes_per_context": 2}}
    config = tmp_path / "retained.yaml"
    config.write_text(yaml.safe_dump(cfg))
    calls = 0

    def fake_probes(actor, critic, probes, seed):
        nonlocal calls
        calls += 1
        return ProbeResult(observations(teacher, score=0.0 if calls == 3 else 1.0), 50)

    monkeypatch.setitem(train.SAMPLERS, "teacher_fbc_retained", lambda scenarios, **kwargs: teacher)
    monkeypatch.setattr(train, "run_probes", fake_probes)
    monkeypatch.chdir(tmp_path)
    run = train.main(["--config", str(config), "--sampler", "teacher_fbc_retained", "--run-name", "restore",
                      "--iterations", "3", "--threads", "1"])
    best = torch.load(run / "best_checkpoint.pt", weights_only=False)
    final = torch.load(run / "checkpoint.pt", weights_only=False)
    assert final["joint_steps"] > best["joint_steps"]
    for component in ("actor", "critic"):
        for key in best[component]:
            torch.testing.assert_close(final[component][key], best[component][key])
    for parameter, state in best["optimizer"]["state"].items():
        for key, expected in state.items():
            torch.testing.assert_close(final["optimizer"]["state"][parameter][key], expected)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["checkpoint_restored"] and rows[0]["checkpoint_saved"]
    assert rows[-1]["joint_steps"] == sum(round(row["episode_ticks"] * 4) for row in rows) + 150
    assert final["sampler_state"]["curriculum_stage"] == "treatment_finish"
    assert not (run / "best_checkpoint.pt.tmp").exists()
    monkeypatch.setitem(train.SAMPLERS, "teacher_fbc_retained", TeacherRetainedFBC)
    report = checkpoint_probe_report(run / "checkpoint.pt")
    assert report["training_steps"] == final["joint_steps"]
    assert len(report["contexts"]) == 6
    assert all(record["milestones"]["initial_treatment_positioned"] == record["episodes"]
               for record in report["contexts"] if "infeasible" not in record["bin"])
    json.dumps(report, allow_nan=False)


def test_treatment_positioning_requires_distinct_active_agents_and_a_kit():
    env = RescueParallelEnv()
    env.reset()
    for agent in AGENT_IDS:
        env.st[agent].pos = (0, 0)
        env.st[agent].has_kit = False
    env.kit_pos = None
    first, second = env.st[AGENT_IDS[0]], env.st[AGENT_IDS[1]]
    first.pos = second.pos = (4, 5)
    first.has_kit = True
    assert not treatment_positioned(env)
    second.pos = (5, 6)
    assert treatment_positioned(env)
    first.sheltered = True
    assert not treatment_positioned(env)
