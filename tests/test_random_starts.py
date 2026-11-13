"""T27: randomized starts with both gates out of initial view (opt-in)."""
import numpy as np

from coop_rescue import RescueParallelEnv, ScenarioConfig, sample_training_scenario
from coop_rescue.config import gates_visible_from, start_cells


def test_hidden_gate_cells_are_column_zero():
    cells = start_cells(ScenarioConfig(), hide_gates=True)
    assert cells and all(not gates_visible_from(ScenarioConfig(), p) for p in cells)
    assert {c for _, c in cells} == {0}


def test_no_agent_sees_a_gate_at_t0():
    rng = np.random.default_rng(7)
    for _ in range(100):
        cfg = sample_training_scenario(rng, randomize_starts=True, hide_gates_at_start=True)
        assert len(set(cfg.agent_starts)) == 3
        env = RescueParallelEnv(cfg)
        env.reset(seed=0)
        for a in env.agents:
            assert not any(t.kind == "GATE" for t in env.accessible(a)), (cfg.agent_starts, a)


def test_defaults_keep_fixture_starts():
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert sample_training_scenario(rng).agent_starts == ScenarioConfig().agent_starts
