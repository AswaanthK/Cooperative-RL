from itertools import combinations

import pytest

from baselines.faster_scout import FasterScoutRulePolicy
from coop_rescue import AGENT_IDS, RescueParallelEnv, fixture
from coop_rescue.env import DELTAS, RESCUE, SHARE
from test_rule_baselines import ActorInputsOnly


@pytest.mark.parametrize("seal_tick", [12, 16])
def test_faster_scout_stages_with_kit_without_seeing_future_seals(seal_tick):
    histories = []
    for seals in (("A",), ("B",), ("A", "B")):
        env = RescueParallelEnv(fixture(seals, seal_tick=seal_tick))
        obs, _ = env.reset(seed=12345)
        scout = FasterScoutRulePolicy()
        policy = ActorInputsOnly(scout)
        policy.reset(env)
        history = []
        while env.t < seal_tick:
            actions, report = policy.act(env, obs)
            history.append((actions, report))
            obs, *_ = env.step(actions, report=report)
        histories.append(history)
        assert len(scout._staging) == 2
        assert set(scout._staging.values()) == {(3, 2), (4, 2)}
        assert all(env.st[agent].pos == post for agent, post in scout._staging.items())
        assert env.st[scout._carrier].has_kit
        assert not scout._detected_seals
    assert all(left == right for left, right in combinations(histories, 2))


@pytest.mark.parametrize("seal", ["A", "B"])
def test_faster_scout_dispatches_immediately_and_treats_as_a_pair(seal):
    env = RescueParallelEnv(fixture((seal,)))
    obs, _ = env.reset(seed=12345)
    scout = FasterScoutRulePolicy()
    policy = ActorInputsOnly(scout)
    policy.reset(env)
    joint_treatment = False
    while not env.done:
        actions, report = policy.act(env, obs)
        if env.t == env.cfg.seal_tick:
            assert all(actions[agent] in DELTAS for agent in scout._staging)
            assert {env.gate_pos[seal]} == set(scout._detected_seals[scout._carrier])
        if all(actions[agent] == RESCUE for agent in scout._staging):
            assert len({env.st[agent].pos for agent in scout._staging}) == 2
            joint_treatment = True
        obs, *_ = env.step(actions, report=report)
    assert joint_treatment
    assert env.episode_summary()["full_completion"]


def test_faster_scout_shares_cut_and_retreats_on_both_closed():
    outcomes = []
    for _ in range(2):
        env = RescueParallelEnv(fixture(("A", "B"), seal_tick=16, fire_interval=6))
        obs, _ = env.reset(seed=12345)
        scout = FasterScoutRulePolicy()
        policy = ActorInputsOnly(scout)
        policy.reset(env)
        history = []
        while not env.done:
            actions, report = policy.act(env, obs)
            history.append((actions, report))
            assert RESCUE not in actions.values()
            if env.t == env.cfg.seal_tick:
                assert all(actions[agent] == SHARE for agent in scout._staging)
            obs, *_ = env.step(actions, report=report)
        env.final_report(policy.final_report(env, obs))
        summary = env.episode_summary()
        assert summary["mobile_safe"] == len(AGENT_IDS)
        assert summary["first_supported_infeasible"] is not None
        assert not summary["any_unsupported_infeasible"]
        outcomes.append((history, summary))
    assert outcomes[0] == outcomes[1]
