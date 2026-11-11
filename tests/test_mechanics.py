import numpy as np
import pytest

from coop_rescue import RescueParallelEnv, fixture, sample_training_scenario
from coop_rescue.env import E, N, RESCUE, S, SHARE, WAIT, MEMORY_SIZE, EvidenceToken
from coop_rescue.oracle import earliest_patient_exit_bound
from coop_rescue.scripted import run_fixture


def gate_tokens(env, agent):
    return {(t.entity, t.predicate) for t in env.accessible(agent) if t.kind == "GATE"}


def test_local_views_at_t12():
    seen = {}

    def hook(env):
        if env.t == 12:
            seen.update({a: gate_tokens(env, a) for a in env.agents})

    run_fixture("B", on_tick=hook)
    # A1 glimpsed B open at t1 (from the kit cell) but has no current B fact at t12
    assert ("A", "SEALED") in seen["A1"] and ("B", "SEALED") not in seen["A1"]
    assert ("B", "SEALED") in seen["A2"]
    assert not any(p == "SEALED" for _, p in seen["A3"])  # commander sees neither seal


def test_share_arrives_next_tick():
    env = RescueParallelEnv(fixture(("A", "B")))
    env.reset(seed=1)
    for _ in range(12):
        env.step({})
    assert ("B", "SEALED") in gate_tokens(env, "A2")
    env.step({"A2": SHARE})
    assert env.t == 13 and ("B", "SEALED") in gate_tokens(env, "A3")
    assert env.ep_return == pytest.approx(-13 * 0.05 - 0.01)


def test_interrupted_rescue_resets():
    env = RescueParallelEnv(fixture(("A",)))
    env.reset()
    env.st["A1"].pos, env.st["A1"].has_kit, env.kit_pos = (4, 5), True, None
    env.st["A2"].pos = (5, 6)
    env.step({"A1": RESCUE, "A2": RESCUE})
    env.step({"A1": RESCUE, "A2": RESCUE})
    assert env.treatment == 2
    env.step({"A1": RESCUE, "A2": WAIT})
    assert env.treatment == 0 and env.patient_state == "waiting"
    for _ in range(3):
        env.step({"A1": RESCUE, "A2": RESCUE})
    assert env.patient_state == "carried" and env.carrier == "A1"


def test_same_cell_rescue_does_not_count():
    env = RescueParallelEnv(fixture(("A",)))
    env.reset()
    env.st["A1"].pos, env.st["A1"].has_kit, env.kit_pos = (4, 5), True, None
    env.st["A2"].pos = (4, 5)
    for _ in range(3):
        env.step({"A1": RESCUE, "A2": RESCUE})
    assert env.patient_state == "waiting"


def test_carrier_moves_every_other_tick():
    env = RescueParallelEnv(fixture(("A",)))
    env.reset()
    env.st["A1"].pos, env.st["A1"].has_kit, env.kit_pos = (4, 5), True, None
    env.st["A2"].pos = (5, 6)
    for _ in range(3):
        env.step({"A1": RESCUE, "A2": RESCUE})
    env.step({"A1": S})
    assert env.st["A1"].pos == (5, 5)
    assert not env.action_mask("A1")[S]
    env.step({"A1": S})  # blocked tick
    assert env.st["A1"].pos == (5, 5)
    env.step({"A1": S})
    assert env.st["A1"].pos == (6, 5) and env.patient_pos == (6, 5)


def test_fire_timing():
    env = RescueParallelEnv(fixture(("A", "B")))
    env.reset()
    for _ in range(9):
        env.step({})
    assert env.burning == {(7, 0)}
    while env.t <= 40:
        env.step({})
    assert (5, 2) in env.burning and (4, 1) in env.burning and (7, 4) not in env.burning


def test_memory_fifo():
    env = RescueParallelEnv()
    env.reset()
    s = env.st["A1"]
    for k in range(MEMORY_SIZE + 5):
        s.remember(EvidenceToken(f"x{k}", "GATE", "A", "OPEN", 0, "A1"))
    assert len(s.memory) == MEMORY_SIZE and "x0" not in s.memory


def test_foreign_ids_rejected():
    env = run_fixture("B")
    audit = env.audit({"status": "INFEASIBLE", "evidence_ids": ["deadbeef0000"]}, env.commander)
    assert not audit["supported"] and audit["foreign_ids"]


def test_timing_bound_limits_event_time():
    # On this 8x8 map the patient could in principle exit by tick 18, so only
    # early events (e.g. 12 or 16) yield a valid two-seal cut certificate.
    assert earliest_patient_exit_bound(fixture()) == 18
    env = RescueParallelEnv(fixture(("A", "B"), seal_tick=20))
    env.reset()
    assert not env.timing_bound_ok


def test_actor_obs_has_no_oracle_fields():
    env = RescueParallelEnv(fixture(("A", "B")))
    obs, _ = env.reset()
    o_i, _ = RescueParallelEnv(fixture(("A",))).reset()
    # before the event the feasible and infeasible worlds must look identical
    for a in env.agents:
        np.testing.assert_array_equal(obs[a]["obs"], o_i[a]["obs"])


def test_sampler_returns_certifiable():
    rng = np.random.default_rng(0)
    for _ in range(50):
        cfg = sample_training_scenario(rng, randomize_starts=True)
        assert earliest_patient_exit_bound(cfg) > cfg.seal_tick
