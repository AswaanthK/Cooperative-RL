"""The six scripted fixtures must reproduce the 8x8 report's rewards exactly (p.12)."""
import pytest

from coop_rescue.scripted import FIXTURES, run_fixture


@pytest.mark.parametrize("name", list(FIXTURES))
def test_fixture_reward_and_outcome(name):
    spec = FIXTURES[name]
    env = run_fixture(name)
    summ = env.episode_summary()
    assert summ["return"] == pytest.approx(spec["reward"], abs=1e-9), env.render_text()
    assert summ["mobile_safe"] == spec["mobile"]
    assert summ["patient_safe"] == spec["patient"]


def test_A_final_report_complete_after_receipts():
    env = run_fixture("A")
    assert env.ticks_charged == 44
    assert env.final_audit["status"] == "COMPLETE" and env.final_audit["supported"]


def test_B_supported_infeasible_at_16():
    env = run_fixture("B")
    by_tick = {r["tick"]: r for r in env.reports}
    assert by_tick[12]["status"] == "UNCERTAIN"
    assert by_tick[16]["status"] == "INFEASIBLE" and by_tick[16]["supported"]
    assert env.first_union_cert == 12  # both seals observed somewhere in the team at t12
    assert env.first_commander_cert == 13  # packets arrive one tick later


def test_C_I_diagnosis_waits_for_scouting():
    env = run_fixture("C-I")
    by_tick = {r["tick"]: r for r in env.reports}
    assert by_tick[16]["status"] == "UNCERTAIN"
    assert by_tick[20]["status"] == "INFEASIBLE" and by_tick[20]["supported"]


def test_D_one_token_is_unsupported():
    env = run_fixture("D")
    r16 = next(r for r in env.reports if r["tick"] == 16)
    assert r16["status"] == "INFEASIBLE" and not r16["supported"] and not r16["false"]
    assert env.deaths == [("A2", 40)]


def test_false_abandonment_is_false_and_unsupported():
    env = run_fixture("D-false")
    r16 = next(r for r in env.reports if r["tick"] == 16)
    assert not r16["supported"] and r16["false"]
