"""T14: report wrappers change only reports, and their claims are never unsupported."""
import json

import pytest
import torch

from baselines.reporters import AlwaysUncertain, CertificateReporter
from coop_rescue.scripted import FIXTURES
from eval.policy import MappoPolicy, RandomPolicy, run_episode
from eval.run import evaluate, fallback_worlds, main
from tests.test_policy import FixturePolicy


class _Recorder(RandomPolicy):
    """Random policy that records its actions and always claims INFEASIBLE
    (an over-confident reporter to be overridden)."""

    def __init__(self, seed):
        super().__init__(seed)
        self.log = []

    def act(self, env, obs):
        acts, _ = super().act(env, obs)
        self.log.append(acts)
        return acts, ({"status": "INFEASIBLE", "evidence_ids": [], "next_goal": "EVACUATE"} if env.t % 4 == 0 else None)


@pytest.mark.parametrize("wrapper", [AlwaysUncertain, CertificateReporter])
def test_actions_unchanged_and_claims_supported(wrapper):
    worlds = fallback_worlds(trials=4)
    for w in worlds:
        bare, wrapped_inner = _Recorder(seed=w.seed), _Recorder(seed=w.seed)
        e1 = run_episode(bare, w.scenario, w.seed)
        e2 = run_episode(wrapper(wrapped_inner), w.scenario, w.seed)
        assert bare.log == wrapped_inner.log  # identical physical behaviour
        s1, s2 = e1.episode_summary(), e2.episode_summary()
        assert s1["return"] == s2["return"]
        assert s1["any_unsupported_infeasible"]  # the bare reporter over-claims...
        assert not s2["any_unsupported_infeasible"]  # ...the wrapper never does
        assert not s2["any_false_infeasible"] and not s2["any_false_complete"]
        assert all(r["supported"] for r in e2.reports)


def test_uncertain_reports_only_uncertain():
    env = run_episode(AlwaysUncertain(FixturePolicy("B")), _scen("B"), seed=0)
    assert {r["status"] for r in env.reports} == {"UNCERTAIN"}
    assert env.first_supported_infeasible is None  # zero diagnosis recall by construction


def test_certificate_reporter_diagnoses_on_time():
    # Fixture B: commander holds both seal tokens at t13 -> supported INFEASIBLE at t16
    env = run_episode(CertificateReporter(FixturePolicy("B")), _scen("B"), seed=0)
    assert env.first_supported_infeasible == 16
    # Fixture A: four shelter receipts -> supported COMPLETE in the final report
    env = run_episode(CertificateReporter(FixturePolicy("A")), _scen("A"), seed=0)
    assert env.final_audit["status"] == "COMPLETE" and env.final_audit["supported"]


def test_cli_reporter_flag(tmp_path):
    ck = tmp_path / "checkpoint.pt"
    torch.save({"actor": MappoPolicy.untrained(seed=0).actor.state_dict()}, ck)
    res = main(["--policy", "mappo", "--ckpt", str(ck), "--limit", "6", "--reporter", "uncertain"])
    assert res["reporter"] == "uncertain" and res["overall"]["unsupported_infeasible"] == 0
    assert (tmp_path / "eval_uncertain.json").exists() and not (tmp_path / "eval.json").exists()


def _scen(name):
    from coop_rescue import fixture
    return fixture(FIXTURES[name]["seals"], name=name)
