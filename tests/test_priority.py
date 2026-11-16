"""T41: the proposal's priority rule on hand-computed toy loss sequences."""
import numpy as np
import pytest

from curriculum.priority import BinPriority

BINS = ["a", "b", "c", "d", "e"]


def test_ema_progress_and_priority_follow_the_toy_sequence():
    pr = BinPriority(BINS)
    pr.update("a", 1.0)  # first loss sets the EMA; no progress yet
    assert pr.ema["a"] == 1.0 and pr.progress["a"] == 0.0
    assert pr.priorities()["a"] == pytest.approx(1.0 * 0.02)

    pr.update("a", 0.5)  # 0.7 * 1.0 + 0.3 * 0.5 = 0.85, progress 0.15
    assert pr.ema["a"] == pytest.approx(0.85)
    assert pr.progress["a"] == pytest.approx(0.15)
    assert pr.priorities()["a"] == pytest.approx(0.85 * (0.15 + 0.02))

    pr.update("a", 1.0)  # 0.7 * 0.85 + 0.3 * 1.0 = 0.895: got worse, progress clips to 0
    assert pr.ema["a"] == pytest.approx(0.895)
    assert pr.progress["a"] == 0.0
    assert pr.priorities()["a"] == pytest.approx(0.895 * 0.02)


def test_unvisited_bins_start_level():
    pr = BinPriority(BINS)
    assert pr.probabilities() == pytest.approx(dict.fromkeys(BINS, 0.2))
    pr.update("a", 0.6)
    pr.update("b", 0.2)
    pri = pr.priorities()
    assert pri["c"] == pri["d"] == pri["e"] == pytest.approx((0.6 * 0.02 + 0.2 * 0.02) / 2)


def test_mix_is_20_percent_uniform_and_80_percent_priority():
    pr = BinPriority(BINS, cap=1.0)
    for b, loss in zip(BINS, (0.5, 0.25, 0.125, 0.0625, 0.0625)):
        pr.update(b, loss)  # priorities are loss * 0.02, so shares are loss / 1.0
    p = pr.probabilities()
    assert p == pytest.approx({"a": 0.04 + 0.8 * 0.5, "b": 0.04 + 0.8 * 0.25, "c": 0.04 + 0.8 * 0.125,
                               "d": 0.04 + 0.8 * 0.0625, "e": 0.04 + 0.8 * 0.0625})


def test_cap_holds_a_bin_to_25_percent_and_keeps_the_others_in_proportion():
    pr = BinPriority(BINS)
    for b, loss in zip(BINS, (0.5, 0.25, 0.125, 0.0625, 0.0625)):
        pr.update(b, loss)
    p = pr.probabilities()
    assert sum(p.values()) == pytest.approx(1.0)
    assert p["a"] == pytest.approx(0.25)  # 0.44 before the cap
    # b is 0.24 before the cap and would pass it once a's excess is spread, so it is capped too.
    assert p["b"] == pytest.approx(0.25)
    assert max(p.values()) <= 0.25 + 1e-9
    assert p["c"] / p["d"] == pytest.approx((0.04 + 0.8 * 0.125) / (0.04 + 0.8 * 0.0625))
    assert p["d"] == pytest.approx(p["e"])

    rng = np.random.default_rng(0)
    draws = [pr.sample(rng) for _ in range(20_000)]
    for b in BINS:
        assert draws.count(b) / len(draws) == pytest.approx(p[b], abs=0.01)


def test_all_zero_losses_fall_back_to_uniform():
    pr = BinPriority(BINS)
    for b in BINS:
        pr.update(b, 0.0)
    assert pr.probabilities() == pytest.approx(dict.fromkeys(BINS, 0.2))


def test_fewer_than_four_bins_makes_the_25_percent_cap_force_uniform():
    """Documents a real limit: the cap cannot bind below 1/len(bins)."""
    pr = BinPriority(["x", "y"])
    pr.update("x", 1.0)
    pr.update("y", 0.01)
    assert pr.effective_cap == 0.5
    assert pr.probabilities() == pytest.approx({"x": 0.5, "y": 0.5})
    loose = BinPriority(["x", "y"], cap=1.0)
    loose.update("x", 1.0)
    loose.update("y", 0.01)
    assert loose.probabilities()["x"] == pytest.approx(0.1 + 0.8 * 1.0 / 1.01)


def test_sample_uses_one_draw_from_the_trainer_rng():
    pr = BinPriority(BINS)
    rng, twin = np.random.default_rng(4), np.random.default_rng(4)
    pr.sample(rng)
    twin.choice(len(BINS), p=[0.2] * 5)
    assert rng.integers(1 << 30) == twin.integers(1 << 30)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        BinPriority([])
    with pytest.raises(ValueError):
        BinPriority(["a", "a"])
    with pytest.raises(ValueError):
        BinPriority(BINS, cap=0.0)
    with pytest.raises(ValueError):
        BinPriority(BINS).update("a", 1.5)
