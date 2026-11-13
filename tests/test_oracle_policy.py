"""T15: the privileged oracle is a correct physical upper bound."""
from dataclasses import replace

import pytest

from baselines.oracle_policy import OraclePolicy, burn_times, plan
from coop_rescue import RescueParallelEnv, fixture
from coop_rescue.env import E
from eval.policy import run_episode


@pytest.mark.parametrize("seals", [("A",), ("B",)])
@pytest.mark.parametrize("commander", [0, 1, 2])
def test_feasible_worlds_full_rescue(seals, commander):
    s = run_episode(OraclePolicy(), replace(fixture(seals), commander=commander), seed=3).episode_summary()
    assert s["full_completion"] and s["mobile_dead"] == 0
    assert s["return"] >= 47.78  # at least as good as the report's scripted Scenario A


@pytest.mark.parametrize("fire_interval", [4, 8])
def test_infeasible_world_everyone_shelters_without_false_claims(fire_interval):
    s = run_episode(OraclePolicy(), fixture(("A", "B"), fire_interval=fire_interval), seed=3).episode_summary()
    assert s["mobile_safe"] == 3 and s["mobile_dead"] == 0 and not s["patient_safe"]
    assert not s["any_unsupported_infeasible"] and not s["any_false_infeasible"]


@pytest.mark.parametrize("seals", [("A",), ("A", "B")])
def test_burn_times_match_env_fire(seals):
    cfg = fixture(seals, fire_interval=4)
    burn = burn_times(cfg)
    env = RescueParallelEnv(cfg)
    env.reset()
    while not env.done:
        env.step({})
        expected = {p for p, t in burn.items() if t <= env.t - 1}
        assert env.burning == expected, env.t


def test_plan_avoids_gate_that_will_be_sealed():
    cfg = fixture(("A",))
    burn = burn_times(cfg)
    # From (2,2) at t=12 gate A (2,3) is already sealed: going east must not be the first move.
    act, arrival = plan(cfg, burn, (2, 2), 12, [(2, 4)])
    assert act != E and arrival < 60
