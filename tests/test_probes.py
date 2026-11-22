"""T40: probes are fixed per bin, charge their steps, and never touch the student."""
import copy
import math

import numpy as np
import pytest
import torch

from coop_rescue import NUM_ACTIONS, RescueParallelEnv
from curriculum.probes import build_probe_set, run_probes
from curriculum.samplers import UniformSampler
from mappo.model import Actor, Critic
from mappo.rollout import collect, summarize

SCENARIOS = {
    "p_infeasible": 0.5, "seal_ticks": [12, 16], "fire_intervals": [6],
    "randomize_commander": True, "randomize_starts": True, "hide_gates_at_start": True,
}
BINS = [("F", 12), ("F", 16), ("I", 12), ("I", 16)]


def bin_of(scenario):
    return scenario.stratum, scenario.seal_tick


def _networks(seed=0):
    torch.manual_seed(seed)
    env = RescueParallelEnv()
    env.reset()
    return Actor(env.obs_dim, NUM_ACTIONS), Critic(env.state().shape[0])


def _probe_set(per_bin=3, seed=0):
    return build_probe_set(UniformSampler(SCENARIOS).sample, bin_of, BINS, per_bin, seed=seed)


def _same(a, b):
    """Dict equality that treats NaN as equal to NaN."""
    return a.keys() == b.keys() and all(
        a[k] == b[k] or (isinstance(a[k], float) and math.isnan(a[k]) and math.isnan(b[k])) for k in a)


def test_probe_set_is_fixed_and_fills_every_bin():
    probes = _probe_set()
    assert list(probes) == BINS
    for b, scenarios in probes.items():
        assert len(scenarios) == 3
        assert all(bin_of(s) == b for s in scenarios)
    assert probes == _probe_set()
    assert probes != _probe_set(seed=1)


def test_probe_set_reports_bins_it_cannot_fill():
    with pytest.raises(RuntimeError, match=r"\('F', 14\)"):
        build_probe_set(UniformSampler(SCENARIOS).sample, bin_of, [("F", 12), ("F", 14)], 2, max_draws=200)
    with pytest.raises(ValueError):
        build_probe_set(UniformSampler(SCENARIOS).sample, bin_of, [], 2)
    with pytest.raises(ValueError):
        build_probe_set(UniformSampler(SCENARIOS).sample, bin_of, BINS, 0)


def test_run_probes_returns_one_summary_per_bin_and_charges_steps():
    actor, critic = _networks()
    probes = _probe_set()
    result = run_probes(actor, critic, probes, seed=7)

    assert [s["bin"] for s in result.summaries] == BINS
    assert all(s["episodes"] == 3 for s in result.summaries)
    assert all(0 < s["joint_steps"] <= 3 * 60 for s in result.summaries)
    assert result.joint_steps == sum(s["joint_steps"] for s in result.summaries)
    for s in result.summaries:
        feasible = s["bin"][0] == "F"
        assert math.isnan(s["feasible_completion"]) != feasible
        assert math.isnan(s["infeasible_salvage"]) == feasible
    UniformSampler(SCENARIOS).update(result.summaries)

    # Each bin's numbers come from that bin's own episodes: compare with one
    # rollout over the flattened probe set under the same seeds.
    flat = [s for scenarios in probes.values() for s in scenarios]
    torch.manual_seed(7)
    batch = collect(actor, critic, flat, seed=7)
    assert result.joint_steps == int(batch.valid.sum())
    for i, got in enumerate(result.summaries):
        want = summarize(batch.summaries[3 * i: 3 * i + 3])
        assert _same({k: got[k] for k in want}, want)
        assert got["joint_steps"] == int(batch.valid[:, 3 * i: 3 * i + 3].sum())


def test_probes_repeat_exactly_and_ignore_the_trainer_rng():
    actor, critic = _networks()
    probes = _probe_set(per_bin=2)
    torch.manual_seed(1)
    first = run_probes(actor, critic, probes)
    torch.manual_seed(2)
    second = run_probes(actor, critic, probes)
    assert first.joint_steps == second.joint_steps
    assert all(_same(a, b) for a, b in zip(first.summaries, second.summaries))


def test_probing_leaves_the_student_and_the_trainer_rng_untouched():
    actor, critic = _networks()
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4)
    before = copy.deepcopy((actor.state_dict(), critic.state_dict(), opt.state_dict()))
    torch.manual_seed(5)
    expected_next = torch.rand(4)

    torch.manual_seed(5)
    run_probes(actor, critic, _probe_set(per_bin=2))
    np.testing.assert_array_equal(torch.rand(4).numpy(), expected_next.numpy())

    for old, new in zip(before[:2], (actor.state_dict(), critic.state_dict())):
        assert old.keys() == new.keys()
        assert all(torch.equal(old[k], new[k]) for k in old)
    assert opt.state_dict()["state"] == before[2]["state"] == {}
    assert all(p.grad is None for p in list(actor.parameters()) + list(critic.parameters()))


def test_run_probes_rejects_empty_input():
    actor, critic = _networks()
    with pytest.raises(ValueError, match="empty"):
        run_probes(actor, critic, {})
    with pytest.raises(ValueError, match="without probe scenarios"):
        run_probes(actor, critic, {("F", 12): ()})


def test_context_rng_keeps_retained_probes_fixed_when_new_stages_unlock():
    actor, critic = _networks()
    probes = _probe_set(per_bin=2)
    first_key = next(iter(probes))
    isolated = run_probes(actor, critic, {first_key: probes[first_key]}, seed=9, context_rng=True)
    expanded = run_probes(actor, critic, probes, seed=9, context_rng=True)
    reordered = run_probes(actor, critic, dict(reversed(list(probes.items()))), seed=9, context_rng=True)
    assert _same(isolated.summaries[0], expanded.summaries[0])
    assert _same(isolated.summaries[0], reordered.summaries[-1])
