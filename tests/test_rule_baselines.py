"""Replay the rule policies with only the inputs available to actors."""
from types import SimpleNamespace

import pytest

from baselines.always_rescue import AlwaysRescuePolicy
from baselines.evacuate import AlwaysEvacuatePolicy
from baselines.scout_rule import ScoutRulePolicy
from coop_rescue import AGENT_IDS, RescueParallelEnv, fixture
from coop_rescue.env import DELTAS, SHARE, WAIT
from eval.policy import Policy, run_episode


class ActorInputsOnly(Policy):
    """Expose map facts, clock, and evidence while checking actions against masks."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self, env):
        fields = ("size", "walls", "gate_map", "shelter", "kit", "patient", "agent_starts")
        cfg = SimpleNamespace(**{field: getattr(env.cfg, field) for field in fields})
        self.view = SimpleNamespace(cfg=cfg, commander=env.commander, t=env.t, accessible=env.accessible)
        self.policy.reset(self.view)

    def act(self, env, obs):
        self.view.t = env.t
        actions, report = self.policy.act(self.view, obs)
        assert actions.keys() == obs.keys()
        assert all(obs[agent]["action_mask"][action] for agent, action in actions.items())
        return actions, report

    def final_report(self, env, obs):
        self.view.t = env.t
        return self.policy.final_report(self.view, obs)


@pytest.mark.parametrize("seals", [("A",), ("B",), ("A", "B")])
def test_always_evacuate_shelters_mobile_agents(seals):
    env = run_episode(ActorInputsOnly(AlwaysEvacuatePolicy()), fixture(seals), seed=12345)
    assert env.shelter_ticks.keys() == set(AGENT_IDS)
    assert env.t < env.cfg.seal_tick


@pytest.mark.parametrize("seals", [("A",), ("B",)])
def test_always_rescue_completes_both_feasible_worlds(seals):
    env = run_episode(ActorInputsOnly(AlwaysRescuePolicy()), fixture(seals), seed=12345)
    assert env.episode_summary()["full_completion"]
    assert env.n_packets == 0


@pytest.mark.parametrize("seals, status", [(("A",), "COMPLETE"), (("B",), "COMPLETE"), (("A", "B"), "INFEASIBLE")])
@pytest.mark.parametrize("commander", range(len(AGENT_IDS)))
def test_scout_rescues_or_retreats_and_reports_supported_status(seals, status, commander):
    policy = ActorInputsOnly(ScoutRulePolicy())
    env = run_episode(policy, fixture(seals, commander=commander), seed=12345)
    summary = env.episode_summary()
    assert summary["mobile_safe"] == len(AGENT_IDS)
    assert summary["full_completion"] == (status == "COMPLETE")
    assert env.n_packets > 0
    assert env.final_audit["status"] == status
    assert env.final_audit["supported"] and not env.final_audit["false"]
    assert not summary["any_unsupported_infeasible"]


@pytest.mark.parametrize("deliver_north_scout_packet", [False, True])
def test_south_scout_waits_for_seal_it_cannot_see(deliver_north_scout_packet):
    env = RescueParallelEnv(fixture(("A", "B")))
    obs, _ = env.reset(seed=12345)
    policy = ActorInputsOnly(ScoutRulePolicy())
    policy.reset(env)
    while env.t <= env.cfg.seal_tick:
        actions, report = policy.act(env, obs)
        if env.t == env.cfg.seal_tick:
            assert actions["A1"] == SHARE
            if not deliver_north_scout_packet:
                actions["A1"] = WAIT
        obs, *_ = env.step(actions, report=report)

    actions, _ = policy.act(env, obs)
    if deliver_north_scout_packet:
        assert actions["A2"] in DELTAS
    else:
        assert actions["A2"] == WAIT
