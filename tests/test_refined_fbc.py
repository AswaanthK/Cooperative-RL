"""Cover witnessed intermediate starts, rehearsal, and advancement evidence."""

import numpy as np
import pytest
import yaml

from coop_rescue import AGENT_IDS, RescueParallelEnv, ScenarioConfig, fixture
from coop_rescue.env import WAIT
from coop_rescue.scripted import FIXTURES
from curriculum.checkpoints import CheckpointStart, checkpoints_from_fixture, checkpoints_from_policy
from curriculum.staged import TeacherRefinedFBC, summarize_starts
from baselines.always_rescue import AlwaysRescuePolicy


def test_intermediate_snapshots_resume_the_script_at_the_original_tick():
    starts = checkpoints_from_fixture("A", 7, include_intermediate=True)
    assert [start.stage for start in starts] == [
        "kit_pickup", "kit_departure", "patient_approach_far", "patient_approach_near",
        "joint_treatment", "treatment_two_remaining", "treatment_finish", "patient_carry",
    ]
    assert [start.tick for start in starts] == sorted(start.tick for start in starts)
    for start in starts:
        env = RescueParallelEnv()
        start.restore(env)
        if start.stage == "treatment_two_remaining":
            assert env.treatment == 1 and env.patient_state == "waiting"
        if start.stage == "treatment_finish":
            assert env.treatment == 2 and env.patient_state == "waiting"
        while not env.done:
            env.step({agent: FIXTURES["A"]["plan"][agent].get(env.t, WAIT) for agent in AGENT_IDS})
        assert env.episode_summary()["full_completion"]


def test_confirmations_rehearsal_and_probe_retention():
    scenarios = yaml.safe_load(open("configs/mappo_8x8.yaml"))["scenarios"]
    teacher = TeacherRefinedFBC(scenarios, checkpoints_per_context=2, probes_per_context=1)

    def update(rate):
        teacher.update([{"bin": key, "feasible_completion": rate} for key in teacher.probes])

    update(1.0)
    assert teacher.stage == "treatment_finish"
    update(float("nan"))
    update(1.0)
    assert teacher.stage == "treatment_finish"
    update(1.0)
    assert teacher.stage == "treatment_two_remaining"
    assert {key[0] for key in teacher.probes} == {"treatment_finish", "treatment_two_remaining"}
    assert set(teacher.state()["probe_retention"]) == {"treatment_finish_s12_f6", "treatment_finish_s16_f6"}
    rng = np.random.default_rng(17)
    draws = [teacher.sample_start(rng) for _ in range(400)]
    stages = {start.stage for start in draws if isinstance(start, CheckpointStart)}
    assert stages == {"treatment_finish", "treatment_two_remaining"}
    assert all(isinstance(start, CheckpointStart) or start.stratum in {"F", "I"} for start in draws)

    while teacher.stage != "tick_zero":
        update(1.0)
        update(1.0)
    assert {key[0] for key in teacher.probes} == set(teacher.stages)
    draws = [teacher.sample_start(rng) for _ in range(400)]
    assert any(isinstance(start, CheckpointStart) for start in draws)
    assert any(isinstance(start, ScenarioConfig) and start.stratum == "F" for start in draws)
    with pytest.raises(ValueError, match="unlocked probe context"):
        teacher.update([])


def test_stage_logging_counts_actions_after_the_start():
    starts = checkpoints_from_policy(AlwaysRescuePolicy(), fixture(), 7, include_intermediate=True)
    start = next(start for start in starts if start.stage == "treatment_finish")
    episode = {"feasible": True, "full_completion": True, "patient_safe": True, "mobile_safe": 3}
    progress = {"kit_pickup": False, "treatment_started": False, "treatment_completed": True}
    group = summarize_starts([start], [episode], [progress])["treatment_finish"]
    assert group["kit_pickup"] == group["treatment_started"] == 0
    assert group["treatment_completed"] == group["patient_sheltered"] == group["full_completion"] == 1
