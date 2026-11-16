"""T43: teacher D's score, its paired probes, and end-to-end training."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from coop_rescue import ScenarioConfig, fixture
from coop_rescue.oracle import earliest_patient_exit_bound
from curriculum.samplers import SAMPLERS
from curriculum.teachers import TeacherD, context_bin, diagnostic_salvage_loss
from mappo.train import main

REPO = Path(__file__).resolve().parents[1]
SCENARIOS = {
    "p_infeasible": 0.5, "seal_ticks": [12, 16], "fire_intervals": [6, 8],
    "randomize_commander": True, "randomize_starts": True, "hide_gates_at_start": True,
}
F, I = fixture(("A",)), fixture(("A", "B"))


def episode(feasible, safe=3, union=None, supported=None, false_complete=False, false_inf=False, unsupported=False):
    return {"feasible": feasible, "mobile_safe": safe, "first_union_cert": union,
            "first_supported_infeasible": supported, "any_false_complete": false_complete,
            "any_false_infeasible": false_inf, "any_unsupported_infeasible": unsupported}


def test_perfect_probes_score_zero():
    got = diagnostic_salvage_loss([F, I], [episode(True), episode(False, union=14, supported=16)])
    assert got["loss"] == got["E"] == got["H"] == 0.0
    assert got["late_observed"] == 1.0 and got["no_evidence"] == 0.0


def test_loss_is_70_percent_error_and_30_percent_avoidable_harm():
    episodes = [
        episode(True, false_complete=True),                # false COMPLETE
        episode(True, false_inf=True, unsupported=True),   # one episode, counted once
        episode(False, safe=1, union=14, supported=30),    # report 16 ticks after the certificate: late
        episode(False, safe=3, union=14, supported=22),    # exactly 8 ticks: in time
    ]
    got = diagnostic_salvage_loss([F, F, I, I], episodes)
    assert got["false_complete"] == 0.25
    assert got["bad_infeasible"] == 0.25
    assert got["late_diagnosis"] == 0.5
    assert got["E"] == pytest.approx((0.25 + 0.25 + 0.5) / 3)
    assert got["H"] == pytest.approx(((3 - 1) / 3 + 0) / 2)  # I episodes only
    assert got["loss"] == pytest.approx(0.7 * got["E"] + 0.3 * got["H"])


def test_late_diagnosis_eligibility_and_prior():
    horizon = I.horizon  # 60: the certificate must arrive by tick 52
    never = episode(False, union=None)
    too_late = episode(False, union=horizon - 7)
    unreported = episode(False, union=horizon - 8)

    unobserved = diagnostic_salvage_loss([I, I], [never, too_late])
    assert unobserved["late_observed"] == 0.0 and unobserved["late_diagnosis"] == 1.0
    assert unobserved["no_evidence"] == 0.5
    assert diagnostic_salvage_loss([I, I], [never, too_late], prior_late=0.25)["late_diagnosis"] == 0.25

    observed = diagnostic_salvage_loss([I, I], [never, unreported], prior_late=0.25)
    assert observed["late_observed"] == 1.0 and observed["late_diagnosis"] == 1.0

    # A feasible world is never eligible, whatever its fields say.
    assert diagnostic_salvage_loss([F], [episode(True, union=14)])["late_observed"] == 0.0
    with pytest.raises(ValueError):
        diagnostic_salvage_loss([F, I], [episode(True)])


def test_probes_are_fixed_matched_pairs_in_every_bin():
    teacher = TeacherD(SCENARIOS)
    assert list(teacher.probes) == [(12, 6), (12, 8), (16, 6), (16, 8)]
    assert teacher.probes == TeacherD(SCENARIOS).probes
    for b, scenarios in teacher.probes.items():
        feasible, twins = scenarios[:4], scenarios[4:]
        assert len(twins) == 4
        for f, i in zip(feasible, twins):
            assert context_bin(f) == context_bin(i) == b
            assert f.stratum == "F" and f.feasible_by_construction
            assert i.stratum == "I" and not i.feasible_by_construction
            assert earliest_patient_exit_bound(i) > i.seal_tick
            # identical apart from the last seal
            assert ScenarioConfig(**{**vars(i), "seals": f.seals, "stratum": "F"}) == f


def test_samples_stay_in_the_configured_family():
    teacher = TeacherD(SCENARIOS)
    rng = np.random.default_rng(0)
    draws = [teacher.sample(rng) for _ in range(400)]
    assert {context_bin(s) for s in draws} == set(teacher.probes)
    assert 0.4 < np.mean([s.stratum == "I" for s in draws]) < 0.6
    assert all(earliest_patient_exit_bound(s) > s.seal_tick for s in draws)

    again = np.random.default_rng(0)
    assert [TeacherD(SCENARIOS).sample(again) for _ in range(20)] == draws[:20]


def _summaries(teacher, losses):
    """Probe summaries whose I episodes lose `losses[bin]` of the mobile agents."""
    out = []
    for b, scenarios in teacher.probes.items():
        safe = 3 - round(3 * losses[b])
        eps = [episode(s.stratum == "F", safe=3 if s.stratum == "F" else safe, union=14, supported=15)
               for s in scenarios]
        out.append({"bin": b, "episode_summaries": eps})
    return out


def test_update_moves_sampling_toward_the_bin_that_is_improving():
    teacher = TeacherD(SCENARIOS)
    bins = list(teacher.probes)
    assert teacher.priority.probabilities() == pytest.approx(dict.fromkeys(bins, 0.25))
    assert np.isnan(teacher.state()["teacher_ema_s12_f6"])

    flat = dict.fromkeys(bins, 1.0)
    teacher.update(_summaries(teacher, flat))
    assert teacher.priority.probabilities() == pytest.approx(dict.fromkeys(bins, 0.25))

    teacher.update(_summaries(teacher, {**flat, (16, 8): 0.0}))  # only (16, 8) improves
    p = teacher.priority.probabilities()
    assert p[(16, 8)] == pytest.approx(0.25)  # held by the cap
    assert teacher.priority.scores[(16, 8)].progress == pytest.approx(0.3 * 0.3)  # EMA of L = 0.3 * H
    # Without the cap the improving bin would dominate.
    teacher.priority.cap = 1.0
    p = teacher.priority.probabilities()
    improving, stalled = 0.21 * (0.09 + 0.02), 0.3 * 0.02  # EMA 0.21 after progress 0.09; EMA 0.3, no progress
    assert p[(16, 8)] == pytest.approx(0.05 + 0.8 * improving / (improving + 3 * stalled))
    assert p[(16, 8)] > 2.5 * p[(12, 6)]
    state = teacher.state()
    assert state["teacher_H_s16_f8"] == 0.0 and state["teacher_H_s12_f6"] == 1.0
    assert state["teacher_p_s16_f8"] == pytest.approx(p[(16, 8)])


def test_teacher_d_trains_end_to_end_and_charges_its_probes(tmp_path, monkeypatch):
    cfg = yaml.safe_load((REPO / "configs" / "mappo_8x8.yaml").read_text())
    cfg.update(episodes_per_iter=4, ppo_epochs=1, num_minibatches=1, probe_every=150, save_every=100)
    cfg["scenarios"]["fire_intervals"] = [6, 8]
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    assert "teacher_d" in SAMPLERS

    run = main(["--config", str(path), "--sampler", "teacher_d", "--iterations", "4", "--threads", "1"])
    assert yaml.safe_load((run / "config.yaml").read_text())["sampler"] == "teacher_d"
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and (run / "checkpoint.pt").is_file()

    probe_steps = [r["probe_steps"] for r in rows]
    assert probe_steps == sorted(probe_steps) and probe_steps[-1] > 0
    assert not np.isnan(rows[-1]["teacher_ema_s12_f6"])
    assert sum(rows[-1][f"teacher_p_s{s}_f{f}"] for s in (12, 16) for f in (6, 8)) == pytest.approx(1.0)
    # Probe steps are part of the charged total: rollout steps alone fall short of it.
    rollout_steps = sum(round(r["episode_ticks"] * 4) for r in rows)
    assert rows[-1]["joint_steps"] == rollout_steps + probe_steps[-1]

    # The uniform sampler has no probes and logs no teacher columns.
    base = main(["--config", str(path), "--run-name", "uniform", "--iterations", "1", "--threads", "1"])
    row = json.loads((base / "metrics.jsonl").read_text().splitlines()[0])
    assert "probe_steps" not in row and not any(k.startswith("teacher_") for k in row)
