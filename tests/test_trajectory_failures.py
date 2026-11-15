"""Trace and classify the independent reference trajectories and rule policies."""
import json

import pytest

from analysis.failures import classify_episode, main as failures_main, summarize_failures
from baselines.evacuate import AlwaysEvacuatePolicy
from baselines.reporters import AlwaysUncertain
from coop_rescue import AGENT_IDS, fixture
from coop_rescue.env import REPORT_EVERY, WAIT
from coop_rescue.scripted import FIXTURES, reference_report, run_fixture
from eval.policy import Policy
from eval.run import build_policy, evaluate, fallback_worlds
from eval.trajectory import main as trace_main, read_episodes, record_episode, replay_episode


class FixturePolicy(Policy):
    def __init__(self, name):
        self.spec = FIXTURES[name]

    def act(self, env, obs):
        actions = {a: self.spec["plan"][a].get(env.t, WAIT) for a in AGENT_IDS}
        status = self.spec.get("report_override", {}).get(env.t)
        return actions, reference_report(env, status) if env.t % REPORT_EVERY == 0 else None

    def final_report(self, env, obs):
        return reference_report(env)


def fixture_trace(name, policy=None):
    return record_episode(policy or FixturePolicy(name), fixture(FIXTURES[name]["seals"], name=name), 0)


@pytest.mark.parametrize("name", FIXTURES)
def test_serialized_replays_match_reference_fixtures(name):
    rows = fixture_trace(name)
    reference = run_fixture(name, seed=0)
    [episode] = list(read_episodes(map(json.dumps, rows)))
    assert len(episode) == reference.t == reference.ticks_charged
    assert replay_episode(episode) == reference.episode_summary()


def test_trace_records_real_events_without_an_extra_terminal_tick():
    a = fixture_trace("A")
    assert a[-1]["tick"] == 43
    assert a[-1]["terminal"]["audit"]["tick"] == 44
    assert a[-1]["terminal"]["audit"]["supported"]
    assert a[-1]["after"]["patient"]["state"] == "sheltered"
    assert any(p["payload"]["type"] == "RECEIPT" for p in a[-1]["packets"])

    b = fixture_trace("B")
    assert {p["sender"] for p in b[12]["packets"] if p["payload"]["type"] == "SHARE"} == {"A1", "A2"}
    evidence = next(p for p in b[12]["packets"] if p["sender"] == "A2")
    assert evidence["tick"] == 13 and "A3" in evidence["recipients"]
    assert evidence["payload"]["tokens"][0]["predicate"] == "SEALED"
    assert b[12]["gate_observations"]
    assert b[16]["audit"]["supported"] and b[16]["audit"]["status"] == "INFEASIBLE"

    d = fixture_trace("D")
    assert d[40]["deaths"] == [{"agent": "A2", "tick": 40}]
    assert d[40]["after"]["agents"]["A2"]["pos"] in d[40]["after"]["burning"]


def test_recording_matches_the_standard_evaluator():
    worlds = fallback_worlds(trials=1)
    expected = evaluate(build_policy("random", seed=71), worlds, seed=71, keep_episodes=True)
    policy = build_policy("random", seed=71)
    actual = []
    for world in worlds:
        summary = record_episode(policy, world.scenario, world.seed)[-1]["terminal"]["summary"]
        actual.append({**summary, "eval_seed": world.seed})
    assert actual == expected["episodes"]


def test_replay_and_reader_reject_inconsistent_logs():
    rows = fixture_trace("D")
    rows[12]["after"]["agents"]["A2"]["pos"] = [0, 0]
    with pytest.raises(ValueError, match="tick 12: replay mismatch"):
        replay_episode(rows)
    with pytest.raises(ValueError, match="incomplete"):
        list(read_episodes(map(json.dumps, rows[:-1])))


@pytest.mark.parametrize(("name", "labels", "evidence_gap"), [
    ("A", [], None),
    ("B", [], None),
    ("C-F", [], None),
    ("C-I", [], None),
    ("D", ["c", "d", "e"], "not_shared"),
    ("D-false", ["a", "b", "e"], None),
])
def test_trajectory_failures_match_reference_cases(name, labels, evidence_gap):
    episode = classify_episode(fixture_trace(name))
    assert episode["labels"] == labels
    assert episode["evidence_gap"] == evidence_gap


def test_distinguish_a_missing_share_from_a_missing_report():
    episode = classify_episode(fixture_trace("B", AlwaysUncertain(FixturePolicy("B"))))
    assert episode["labels"] == ["d"]
    assert episode["evidence_gap"] == "not_used"


class WaitPolicy(Policy):
    def act(self, env, obs):
        return {}, None


def test_infeasible_fire_death_without_persistence_does_not_get_c():
    rows = record_episode(WaitPolicy(), fixture(("A", "B")), 0)
    assert rows[-1]["terminal"]["summary"]["mobile_dead"] > 0
    assert "c" not in classify_episode(rows)["labels"]


class IgnoredClaim(AlwaysEvacuatePolicy):
    def act(self, env, obs):
        actions, _ = super().act(env, obs)
        return actions, {"status": "COMPLETE"} if env.t == 1 else None


class UnsupportedFinalClaim(IgnoredClaim):
    def final_report(self, env, obs):
        return {"status": "COMPLETE"}


def test_only_audited_reports_count_including_terminal():
    scenario = fixture()
    ignored = record_episode(IgnoredClaim(), scenario, 0)
    assert ignored[1]["report"]["status"] == "COMPLETE"
    assert ignored[1]["audit"] is None
    assert classify_episode(ignored)["labels"] == ["a", "b"]

    accepted = record_episode(UnsupportedFinalClaim(), scenario, 0)
    assert accepted[-1]["terminal"]["audit"]["supported"] is False
    assert classify_episode(accepted)["labels"] == ["a", "b", "e"]


def test_per_policy_rates_preserve_denominators():
    rows = [
        record_episode(AlwaysEvacuatePolicy(), fixture(seals), 0)
        for seals in (("A",), ("A", "B"))
    ]
    rates = summarize_failures(map(classify_episode, rows))["AlwaysEvacuatePolicy"]["rates"]
    assert rates["a"] == rates["b"] == {"count": 1, "eligible": 1, "percent": 100.0}
    assert rates["c"] == {"count": 0, "eligible": 1, "percent": 0.0}
    assert rates["d"] == {"count": 0, "eligible": 0, "percent": None}
    assert rates["e"] == {"count": 0, "eligible": 2, "percent": 0.0}


def test_record_replay_and_classify_cli(tmp_path, capsys):
    trace = tmp_path / "evac.jsonl"
    out = tmp_path / "failures.json"
    trace_main(["--policy", "baselines.evacuate:AlwaysEvacuatePolicy",
                "--out", str(trace), "--label", "evac", "--limit", "2"])
    trace_main(["--replay", str(trace)])
    failures_main([str(trace), "--out", str(out)])
    data = json.loads(out.read_text())
    assert [e["labels"] for e in data["episodes"]] == [["a", "b"], ["a", "b"]]
    assert data["by_policy"]["evac"]["rates"]["b"]["percent"] == 100.0
    assert "Verified 2 episodes" in capsys.readouterr().out
