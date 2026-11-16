"""T39 context bins and T41 learning-progress priorities."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from coop_rescue import ScenarioConfig, fixture
from curriculum.bins import (ContextBin, all_bins, bin_of, constant_axes, format_report, main as bins_main,
                             occupancy)
from curriculum.priority import PROGRESS_FLOOR, PriorityTable, cap_probabilities
from curriculum.probes import build_probe_set
from curriculum.samplers import UniformSampler

ROOT = Path(__file__).resolve().parents[1]
HARD = yaml.safe_load(open(ROOT / "configs" / "mappo_8x8.yaml", encoding="utf-8"))["scenarios"]


# ---------------------------------------------------------------- T39 bins

def test_bin_of_reads_teacher_fields():
    assert bin_of(fixture(seals=("A",))) == ContextBin("F", 12, 8, "near")
    assert bin_of(fixture(seals=("A", "B"), seal_tick=16, fire_interval=6)) == ContextBin("I", 16, 6, "near")
    far = replace(ScenarioConfig(), agent_starts=((1, 0), (6, 0), (3, 0)))
    assert bin_of(far).evidence_band == "far"
    assert bin_of(far, near_max=1).evidence_band == "near"


def test_all_bins_grid_and_strata():
    bins = all_bins(HARD)
    assert len(bins) == 2 * 2 * 1 * 2 and len(set(bins)) == len(bins)
    assert {b.stratum for b in all_bins({**HARD, "p_infeasible": 0.0})} == {"F"}
    assert {b.stratum for b in all_bins({**HARD, "p_infeasible": 1.0})} == {"I"}


def test_hard_config_occupancy():
    counts = occupancy(UniformSampler(HARD).sample, all_bins(HARD), samples=400, seed=1)
    occupied = {b for b, n in counts.items() if n}
    assert occupied == {b for b in all_bins(HARD) if b.evidence_band == "far"}  # T30: hidden gates => far
    assert constant_axes(counts) == ["fire_interval", "evidence_band"]
    report = format_report(counts)
    assert "occupied bins: 4/8" in report and "constant axes" in report


def test_occupancy_rejects_undeclared_bins():
    with pytest.raises(ValueError):
        occupancy(UniformSampler(HARD).sample, [ContextBin("F", 12, 6, "far")], samples=50)


def test_occupancy_is_deterministic():
    a = occupancy(UniformSampler(HARD).sample, all_bins(HARD), samples=100, seed=5)
    b = occupancy(UniformSampler(HARD).sample, all_bins(HARD), samples=100, seed=5)
    assert a == b


def test_bins_plug_into_probe_set():
    occupied = [b for b in all_bins(HARD) if b.evidence_band == "far"]
    probes = build_probe_set(UniformSampler(HARD).sample, bin_of, occupied, per_bin=2, seed=0)
    assert all(bin_of(s) == b for b, ss in probes.items() for s in ss)


def test_cli_prints_counts(capsys):
    bins_main(["--samples", "50"])
    out = capsys.readouterr().out
    assert "F/seal12/fire6/far" in out and "occupied bins" in out


# ---------------------------------------------------------------- T41 priority

def test_toy_loss_sequence():
    """Hand-computed: EMA(0.3), progress = drop in EMA clipped at 0, priority = ema * (progress + 0.02)."""
    t = PriorityTable(["x"])
    expected = [  # (loss, ema, progress)
        (0.8, 0.8, 0.0),     # first visit initializes, no spurious progress
        (0.4, 0.68, 0.12),   # 0.7 * 0.8 + 0.3 * 0.4
        (0.4, 0.596, 0.084),
        (1.0, 0.7172, 0.0),  # EMA rose: progress clipped to 0
        (None, 0.7172, 0.0),  # unobserved: keep prior estimate
        (float("nan"), 0.7172, 0.0),
    ]
    for loss, ema, prog in expected:
        t.update("x", loss)
        s = t.scores["x"]
        assert s.ema == pytest.approx(ema) and s.progress == pytest.approx(prog)
        assert s.priority() == pytest.approx(ema * (prog + PROGRESS_FLOOR))
    assert t.scores["x"].visits == 4


def test_unvisited_bins_start_uniform():
    t = PriorityTable(list("abcd"))
    assert list(t.probabilities().values()) == pytest.approx([0.25] * 4)
    assert t.priorities()["a"] == pytest.approx(1.0 * PROGRESS_FLOOR)


def test_mixture_is_20_uniform_80_priority():
    t = PriorityTable(list("abcdefgh"), cap=1.0)
    t.scores["a"].ema, t.scores["a"].progress = 1.0, 0.98  # priority 1.0
    for b in "bcdefgh":
        t.scores[b].ema, t.scores[b].progress = 0.0, 0.0  # priority 0
    p = t.probabilities()
    assert p["a"] == pytest.approx(0.2 / 8 + 0.8)
    assert p["b"] == pytest.approx(0.2 / 8)


def test_progressing_bin_beats_stalled_and_solved_bins():
    t = PriorityTable(["learning", "stalled", "solved", "unvisited"], cap=1.0)
    for loss in (0.9, 0.6, 0.3):
        t.update("learning", loss)
    for _ in range(3):
        t.update("stalled", 0.9)
    for _ in range(3):
        t.update("solved", 0.0)
    p = t.probabilities()
    assert p["learning"] > p["unvisited"] > p["stalled"] > p["solved"]
    assert p["stalled"] > 0.2 / 4  # +0.02 keeps stalled bins in rotation
    assert p["solved"] == pytest.approx(0.2 / 4)


def test_cap_holds_and_redistributes():
    t = PriorityTable(list("abcdefgh"))  # cap 0.25
    t.scores["a"].ema, t.scores["a"].progress = 1.0, 0.98
    p = t.probabilities()
    assert p["a"] == pytest.approx(0.25)
    assert sum(p.values()) == pytest.approx(1.0)
    assert max(p.values()) <= 0.25 + 1e-9
    assert len({round(v, 12) for k, v in p.items() if k != "a"}) == 1


def test_cap_relaxes_to_one_over_n_with_few_bins():
    t = PriorityTable(["seal12", "seal16"])  # the hard config has 2 bins per stratum
    t.update("seal12", 0.9)
    t.update("seal12", 0.1)
    p = t.probabilities()
    assert sum(p.values()) == pytest.approx(1.0)
    assert max(p.values()) <= 0.5 + 1e-9


def test_cap_probabilities_cascades():
    p = cap_probabilities(np.array([0.5, 0.3, 0.1, 0.05, 0.05]), 0.25)
    assert p.sum() == pytest.approx(1.0) and p.max() <= 0.25 + 1e-12
    assert p[0] == pytest.approx(0.25) and p[1] == pytest.approx(0.25)
    assert p[2] / p[3] == pytest.approx(2.0)  # proportions kept below the cap
    with pytest.raises(ValueError):
        cap_probabilities(np.ones(3), 0.25)


def test_per_stratum_sampling_matches_probabilities():
    bins = [ContextBin(s, t, 6, "far") for s in "FI" for t in (12, 16)]
    table = PriorityTable(bins)
    table.update(bins[0], 0.9)
    table.update(bins[0], 0.2)
    f_bins = [b for b in bins if b.stratum == "F"]
    rng = np.random.default_rng(0)
    draws = [table.sample(rng, f_bins) for _ in range(4000)]
    assert {b.stratum for b in draws} == {"F"}
    p = table.probabilities(f_bins)
    assert draws.count(bins[0]) / len(draws) == pytest.approx(p[bins[0]], abs=0.03)


def test_rejects_bad_losses():
    t = PriorityTable(["x"])
    with pytest.raises(ValueError):
        t.update("x", 1.5)
    with pytest.raises(KeyError):
        t.update("y", 0.5)
