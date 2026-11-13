"""T13: fixed retreat-time rule (wrapper over any rescue policy) and its tuner.

T11's always-rescue policy is not on main yet, so the scripted fixture plan A
stands in as the rescue policy.
"""
import numpy as np

from baselines.retreat_time import (RetreatTime, _known_sealed, _visible_fire, evacuate_all, tune,
                                    validation_worlds)
from coop_rescue import AGENT_IDS, RescueParallelEnv, fixture
from coop_rescue.env import WAIT, _in_window
from eval.policy import run_episode
from eval.worlds import load_worlds
from tests.test_policy import FixturePolicy


class PlanA(FixturePolicy):
    def __init__(self):
        super().__init__("A")


class _Rec(PlanA):
    def __init__(self):
        super().__init__()
        self.log = []

    def act(self, env, obs):
        acts, rep = super().act(env, obs)
        self.log.append((env.t, acts))
        return acts, rep


def _worlds():
    return [fixture(s, name=n) for n, s in (("F-A", ("A",)), ("F-B", ("B",)), ("I", ("A", "B")))]


def test_k0_evacuates_everyone_everywhere():
    for scen in _worlds():
        for cmd in range(3):
            s = run_episode(RetreatTime(PlanA(), k=0), fixture(scen.seals, name=scen.name, commander=cmd), 0)
            s = s.episode_summary()
            assert s["mobile_safe"] == 3 and s["mobile_dead"] == 0 and not s["patient_safe"]


def test_never_retreating_equals_the_rescue_policy():
    for scen in _worlds():
        a = run_episode(RetreatTime(PlanA(), k=10**6), scen, 3).episode_summary()
        b = run_episode(PlanA(), scen, 3).episode_summary()
        assert a == b


class _Spy(RetreatTime):
    def act(self, env, obs):
        acts, rep = super().act(env, obs)
        self.seen.append((env.t, acts))
        return acts, rep


def test_switches_exactly_at_k():
    inner = _Rec()
    pol = _Spy(inner, k=20)
    pol.seen = []
    env = run_episode(pol, fixture(("A",), name="F-A"), 0)
    before = [a for t, a in pol.seen if t < 20]
    assert before == [a for t, a in inner.log if t < 20]  # rescue policy in control before k
    after = [a for t, a in pol.seen if t >= 20]
    assert any(a != b for (t, a), (_, b) in zip(pol.seen, inner.log) if t >= 20)  # evacuation after k
    s = env.episode_summary()
    # at t20 the rescuers are mid-treatment east of the wall; they abandon it and get out via gate B
    assert s["mobile_safe"] == 3 and not s["patient_safe"]


def test_evacuation_uses_only_actor_visible_information():
    env = RescueParallelEnv(fixture(("A", "B")))
    obs, _ = env.reset(seed=0)
    for _ in range(12):
        obs, *_ = env.step({})
    assert all(env.gate_sealed.values())
    # A3 starts at (3,0) and has seen neither gate: it must not "know" either seal
    assert _known_sealed(env, "A3") == set()
    # A1 saw gate A seal from (2,1): its own memory says so
    assert env.gate_pos["A"] in _known_sealed(env, "A1")
    # fire knowledge = burning cells inside the window only
    while env.t < 33:
        obs, *_ = env.step({})
    for a in AGENT_IDS:
        if env.st[a].active:
            vis = _visible_fire(env, a, obs[a]["obs"])
            assert vis == {p for p in env.burning if _in_window(env.st[a].pos, p)}
    acts = evacuate_all(env, obs)
    assert all(obs[a]["action_mask"][acts[a]] for a in AGENT_IDS)


def test_validation_worlds_disjoint_from_eval_worlds():
    val = {w.seed for w in validation_worlds()}
    ev = {w.seed for w in load_worlds()}
    assert len(val) == 30 and not (val & ev)


def test_tune_reports_best_k():
    res = tune("tests.test_retreat_time:PlanA", ks=[0, 30, 60], trials=3)
    assert [r["k"] for r in res["sweep"]] == [0, 30, 60]
    assert res["best_k"] in (0, 30, 60)
    best = max(r["return"] for r in res["sweep"])
    assert res["best"]["return"] == best
    k0 = res["sweep"][0]
    assert k0["infeasible_salvage"] == 1.0 and k0["feasible_completion"] == 0.0
