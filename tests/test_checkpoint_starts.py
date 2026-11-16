"""T44 regression coverage for witnessed checkpoint starts and tick-zero evaluation."""
from dataclasses import replace

import pytest

from baselines.always_rescue import AlwaysRescuePolicy
from coop_rescue import AGENT_IDS, RescueParallelEnv, fixture
from coop_rescue.env import REPORT_EVERY, WAIT
from coop_rescue.scripted import FIXTURES, reference_report, run_fixture
from curriculum.checkpoints import checkpoints_from_fixture, checkpoints_from_policy
from eval.policy import Policy
from eval.run import evaluate
from eval.worlds import EvalWorld


@pytest.mark.parametrize(("name", "ticks"), [("A", (1, 20, 23)), ("C-F", (1, 24, 27))])
def test_reference_checkpoints_resume_the_original_rescue(name, ticks):
    seed = 57
    full = run_fixture(name, seed)
    starts = checkpoints_from_fixture(name, seed)
    assert [start.stage for start in starts] == ["kit_pickup", "joint_treatment", "patient_carry"]
    assert tuple(start.tick for start in starts) == ticks

    plan = FIXTURES[name]["plan"]
    for start in starts:
        env = RescueParallelEnv()
        _, infos = start.restore(env)
        assert start.scenario == env.cfg == full.cfg
        assert start.seed == seed
        assert env.t == start.tick == env.ticks_charged
        assert all(info["t"] == start.tick for info in infos.values())
        assert env.timing_bound == full.timing_bound
        if start.stage == "kit_pickup":
            assert env.kit_pos == env.cfg.kit
            assert any(state.active and state.pos == env.kit_pos for state in env.st.values())
        elif start.stage == "joint_treatment":
            assert env.patient_state == "waiting" and env.treatment == 0
            assert env.gate_sealed["A"] and env.burning
        else:
            assert env.patient_state == "carried" and env.carrier is not None

        while not env.done:
            actions = {a: plan[a].get(env.t, WAIT) for a in AGENT_IDS}
            report = reference_report(env) if env.t % REPORT_EVERY == 0 else None
            env.step(actions, report=report)
        env.final_report(reference_report(env))
        assert env.episode_summary() == full.episode_summary()
        assert env.reports == full.reports
        assert env.shelter_ticks == full.shelter_ticks


class _InterruptedTreatment(Policy):
    """Follow fixture A, with one aborted treatment tick before the full attempt."""

    def act(self, env, obs):
        report = reference_report(env) if env.t % REPORT_EVERY == 0 else None
        if env.t == 21:
            return {}, report
        script_tick = env.t if env.t <= 20 else env.t - 2
        plan = FIXTURES["A"]["plan"]
        return {agent: plan[agent].get(script_tick, WAIT) for agent in AGENT_IDS}, report


def test_treatment_checkpoint_uses_successful_attempt():
    starts = checkpoints_from_policy(_InterruptedTreatment(), fixture(), seed=8)
    treatment = starts[1]
    assert treatment.stage == "joint_treatment" and treatment.tick == 22
    env = RescueParallelEnv()
    treatment.restore(env)
    assert env.treatment == 0 and env.patient_state == "waiting"


@pytest.mark.parametrize("name", ["B", "D-false"])
def test_only_complete_rescue_witnesses_supply_starts(name):
    with pytest.raises(ValueError, match="successful full rescue"):
        checkpoints_from_fixture(name)


def test_checkpoints_require_a_certifiable_seal_schedule():
    scenario = replace(fixture(), seal_tick=40)
    with pytest.raises(ValueError, match="seal tick must precede the earliest patient exit"):
        checkpoints_from_policy(AlwaysRescuePolicy(), scenario, seed=0)


class _TrackTicks(AlwaysRescuePolicy):
    def __init__(self):
        self.ticks = []

    def act(self, env, obs):
        self.ticks.append(env.t)
        return super().act(env, obs)


def test_checkpoint_on_hard_training_layout_and_evaluation_at_tick_zero():
    scenario = replace(
        fixture(), name="training-example", fire_interval=6, seal_tick=16,
        agent_starts=((1, 0), (4, 0), (6, 0)), commander=1,
    )
    policy = _TrackTicks()
    starts = checkpoints_from_policy(policy, scenario, seed=17)
    last = starts[-1]
    env = RescueParallelEnv()
    last.restore(env)
    assert env.cfg == scenario and env.t == last.tick < scenario.seal_tick
    assert env.patient_state == "carried"
    assert env.gate_sealed == {"A": False, "B": False}
    while env.t < scenario.seal_tick:
        env.step({})
    assert env.t == scenario.seal_tick
    assert env.gate_sealed == {"A": True, "B": False}

    policy.ticks.clear()
    evaluation = evaluate(policy, [EvalWorld(scenario, 17)], keep_episodes=True)
    summary, = evaluation["episodes"]
    assert summary["full_completion"]
    assert policy.ticks == list(range(summary["ticks_charged"]))
