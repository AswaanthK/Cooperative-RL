"""T28/T29/T56: the harder training setting stays certifiable and fair."""
import numpy as np
import pytest
import yaml

from baselines.evacuate import AlwaysEvacuatePolicy
from baselines.oracle_policy import OraclePolicy
from coop_rescue import ScenarioConfig, sample_training_scenario
from coop_rescue.config import start_cells
from coop_rescue.oracle import earliest_patient_exit_bound
from dataclasses import replace
from eval.policy import run_episode
from eval.worlds import load_suite


def hard_sampler_kwargs():
    sc = yaml.safe_load(open("configs/mappo_8x8.yaml"))["scenarios"]
    return dict(p_infeasible=sc["p_infeasible"], seal_ticks=tuple(sc["seal_ticks"]),
                fire_intervals=tuple(sc["fire_intervals"]), randomize_commander=sc["randomize_commander"],
                randomize_starts=sc["randomize_starts"], hide_gates_at_start=sc["hide_gates_at_start"])


def test_seal_tick_16_certifiable_from_every_hidden_start():
    """T28: every hidden-gate start set keeps the timing bound above tick 16."""
    base = ScenarioConfig()
    cells = start_cells(base, hide_gates=True)
    for a in cells:
        for b in cells:
            for c in cells:
                if len({a, b, c}) == 3:
                    assert earliest_patient_exit_bound(replace(base, agent_starts=(a, b, c))) > 16


@pytest.mark.parametrize("fire_interval", [4, 6])
def test_evacuation_always_achievable(fire_interval):
    """T29: scripted evacuation shelters all three mobile agents in every sampled scenario."""
    rng = np.random.default_rng(fire_interval)
    for k in range(30):
        cfg = sample_training_scenario(rng, seal_ticks=(12, 16), fire_intervals=(fire_interval,),
                                       randomize_starts=True, hide_gates_at_start=True)
        assert run_episode(AlwaysEvacuatePolicy(), cfg, k).episode_summary()["mobile_safe"] == 3, cfg


def test_training_config_feasible_worlds_have_witness():
    """Feasible-by-construction labels stay true under the hard config: the oracle
    completes every sampled F world (fire 4 would break this; see AGENTS.md)."""
    rng = np.random.default_rng(1)
    kwargs = hard_sampler_kwargs()
    n = 0
    while n < 25:
        cfg = sample_training_scenario(rng, **kwargs)
        if cfg.stratum != "F":
            continue
        n += 1
        assert run_episode(OraclePolicy(), cfg, n).episode_summary()["full_completion"], cfg


def test_hard_suite_matches_training_distribution():
    worlds = load_suite("hard")
    assert len(worlds) == 90
    kwargs = hard_sampler_kwargs()
    ticks = [w.scenario.seal_tick for w in worlds]
    assert set(ticks) == set(kwargs["seal_ticks"]) and ticks.count(12) == ticks.count(16)
    assert {w.scenario.fire_interval for w in worlds} == set(kwargs["fire_intervals"])
    assert not {w.seed for w in worlds} & {w.seed for w in load_suite("random")}
