"""T35: restored episodes must produce the same decisions and audited outcomes."""
from dataclasses import replace

import numpy as np
import pytest

from coop_rescue import AGENT_IDS, RescueParallelEnv, fixture
from coop_rescue.env import REPORT_EVERY, WAIT
from coop_rescue.scripted import FIXTURES, reference_report, run_fixture


def _step_script(env, name):
    spec = FIXTURES[name]
    actions = {agent: spec["plan"][agent].get(env.t, WAIT) for agent in AGENT_IDS}
    status = spec.get("report_override", {}).get(env.t)
    report = reference_report(env, status) if env.t % REPORT_EVERY == 0 else None
    return env.step(actions, report=report)


def _assert_same_obs(actual, expected):
    assert actual.keys() == expected.keys()
    for agent in AGENT_IDS:
        np.testing.assert_array_equal(actual[agent]["obs"], expected[agent]["obs"])
        np.testing.assert_array_equal(actual[agent]["action_mask"], expected[agent]["action_mask"])


@pytest.mark.parametrize(("name", "tick"), [("A", 13), ("A", 24), ("D", 16)])
def test_snapshot_replays_script_from_its_true_tick(name, tick):
    spec = FIXTURES[name]
    scenario = fixture(spec["seals"], name=name)
    env = RescueParallelEnv()
    env.reset(seed=123, options={"scenario": scenario})
    while env.t < tick:
        before, *_ = _step_script(env, name)
    snapshot = env.snapshot()

    clone = RescueParallelEnv()
    obs, infos = clone.restore(snapshot)
    _assert_same_obs(obs, before)
    assert all(v["t"] == tick and v["team_reward"] == 0.0 for v in infos.values())
    assert clone.cfg == scenario

    # Future receipts and audits also verify that generated evidence IDs and
    # pre-snapshot memory were restored, not merely the physical map.
    while not env.done:
        expected, *outcome = _step_script(env, name)
        actual, *restored_outcome = _step_script(clone, name)
        _assert_same_obs(actual, expected)
        assert restored_outcome == outcome
        assert clone.reports == env.reports
        assert clone.deaths == env.deaths
    assert clone.done
    assert clone.final_report(reference_report(clone)) == env.final_report(reference_report(env))
    assert clone.episode_summary() == env.episode_summary() == run_fixture(name, seed=123).episode_summary()

    # Both environments have advanced. The saved state still makes the same observations.
    obs, _ = env.restore(snapshot)
    _assert_same_obs(obs, before)
    assert env.t == tick and not env.done


def test_snapshot_forks_are_independent():
    base = RescueParallelEnv()
    original, _ = base.reset(seed=223, options={"scenario": fixture()})
    snapshot = base.snapshot()
    fork = RescueParallelEnv()
    fork.restore(snapshot)
    _step_script(fork, "A")
    assert fork.kit_pos == base.kit_pos
    _step_script(fork, "A")  # A1 has moved to the kit and now picked it up.
    assert fork.kit_pos is None and base.kit_pos == base.cfg.kit
    assert base.t == 0 and not base.st["A1"].has_kit
    restored, _ = fork.restore(snapshot)
    _assert_same_obs(restored, original)
    assert fork.kit_pos == base.cfg.kit


def test_restored_preseal_observations_hide_the_schedule():
    feasible = fixture(("A",))
    infeasible = replace(feasible, seals=("A", "B"), stratum="I", pair_id="different")
    restored = []
    for scenario in (feasible, infeasible):
        env = RescueParallelEnv(scenario)
        env.reset(seed=9)
        for _ in range(scenario.seal_tick - 1):
            env.step({})
        clone = RescueParallelEnv()
        obs, _ = clone.restore(env.snapshot())
        restored.append((clone, obs))

    (f, of), (i, oi) = restored
    _assert_same_obs(of, oi)
    for env in (f, i):
        assert not any(env.gate_sealed.values())
        env.step({})
    assert f.t == i.t == feasible.seal_tick
    assert f.gate_sealed == {"A": True, "B": False}
    assert i.gate_sealed == {"A": True, "B": True}


def test_snapshot_preserves_truncation_and_terminal_audit():
    env = RescueParallelEnv(replace(fixture(), horizon=1))
    env.reset(seed=3)
    env.step({})
    env.final_report(reference_report(env))
    clone = RescueParallelEnv()
    clone.restore(env.snapshot())
    assert clone.done and clone.truncated and not clone.terminated
    assert clone.final_audit == env.final_audit
    assert clone.episode_summary() == env.episode_summary()
    with pytest.raises(AssertionError, match="episode is over"):
        clone.step({})


def test_snapshot_requires_a_reset():
    with pytest.raises(RuntimeError, match="reset"):
        RescueParallelEnv().snapshot()
