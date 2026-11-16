"""T30: evaluator-only evidence-distance label (min ticks for the team to observe both gates)."""
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from coop_rescue import RescueParallelEnv, ScenarioConfig, fixture, sample_training_scenario
from coop_rescue.config import start_cells
from coop_rescue.oracle import evidence_distance, evidence_distances, gate_view_cells

ROOT = Path(__file__).resolve().parents[1]


def first_full_gate_tick(cfg: ScenarioConfig, plans: dict) -> int:
    """Run the real env with scripted moves; return the first tick at which the
    union of agents' own GATE tokens covers every gate."""
    env = RescueParallelEnv(cfg)
    env.reset(seed=0)
    need = set(cfg.gate_map)
    for t in range(cfg.horizon):
        seen = {tok.entity for a in env.agents for tok in env.accessible(a) if tok.kind == "GATE"}
        if seen >= need:
            return t
        env.step({a: plans.get(a, [])[t] if t < len(plans.get(a, [])) else 4 for a in env.agents})
    raise AssertionError("gates never observed")


def test_fixture_starts_see_both_gates_at_t0():
    d = evidence_distances(fixture())
    assert d["team"] == 0
    assert d["per_agent"][0]["A"] == 0 and d["per_agent"][1]["B"] == 0


def test_label_is_seal_and_stratum_invariant():
    base = fixture(seals=("A",))
    for cfg in (fixture(seals=("B",)), fixture(seals=("A", "B")), replace(base, seal_tick=16, fire_interval=6)):
        assert evidence_distances(cfg) == evidence_distances(base)


def test_hand_checked_far_start():
    # (6,2) needs 2 moves north to bring Gate A (2,3) into its 5x5 window; (7,1) needs 3.
    cfg = replace(ScenarioConfig(), agent_starts=((6, 2), (7, 1), (5, 0)))
    d = evidence_distances(cfg)
    assert d["per_agent"][0] == {"A": 2, "B": 0, "all": 2}
    assert d["per_agent"][1] == {"A": 3, "B": 0, "all": 3}
    assert d["team"] == 2


def test_single_agent_sequential_route():
    # One agent alone: a cell in rows 3-4, cols 1-5 sees both gates at once.
    cfg = replace(ScenarioConfig(), agent_starts=((1, 0), (6, 0), (3, 0)))
    assert evidence_distances(cfg)["per_agent"][2]["all"] == 1
    assert (3, 1) in gate_view_cells(cfg, "A") & gate_view_cells(cfg, "B")


def test_label_matches_env_with_witness_plan():
    """The label is achievable: scripted moves reach full gate coverage at exactly that tick."""
    N, S, E = 0, 1, 2
    cases = [
        (((6, 2), (7, 1), (5, 0)), {"A1": [N, N]}, 2),
        (((1, 0), (6, 0), (3, 0)), {"A1": [E], "A2": [E]}, 1),
    ]
    for starts, plan, expect in cases:
        cfg = replace(ScenarioConfig(), agent_starts=starts)
        assert evidence_distance(cfg) == expect
        assert first_full_gate_tick(cfg, plan) == expect


def test_label_is_a_lower_bound_under_random_play():
    rng = np.random.default_rng(3)
    for _ in range(30):
        cfg = sample_training_scenario(rng, randomize_starts=True)
        env = RescueParallelEnv(cfg)
        env.reset(seed=int(rng.integers(1 << 30)))
        label = evidence_distance(cfg)
        for t in range(label):
            seen = {tok.entity for a in env.agents for tok in env.accessible(a) if tok.kind == "GATE"}
            assert seen != set(cfg.gate_map), (cfg.agent_starts, t, label)
            masks = {a: env.action_mask(a) for a in env.agents}
            env.step({a: int(rng.choice(np.flatnonzero(masks[a][:5]))) for a in env.agents})


def test_hidden_gate_starts_all_have_distance_one():
    """Documents the current degeneracy: column-0 starts always see a gate after one move east."""
    cells = start_cells(ScenarioConfig(), hide_gates=True)
    rng = np.random.default_rng(0)
    for _ in range(50):
        idx = rng.choice(len(cells), size=3, replace=False)
        cfg = replace(ScenarioConfig(), agent_starts=tuple(cells[i] for i in idx))
        assert evidence_distance(cfg) == 1


def test_never_reaches_actor_or_config():
    assert "evidence" not in {f.name for f in fields(ScenarioConfig)}
    for path in [ROOT / "coop_rescue" / "env.py", *sorted((ROOT / "mappo").glob("*.py"))]:
        assert "evidence_distance" not in path.read_text(encoding="utf-8"), path


def test_unobservable_gate_raises():
    walls = frozenset((r, c) for r in range(8) for c in range(8) if c >= 1)  # agents boxed into column 0
    cfg = replace(ScenarioConfig(), walls=walls, agent_starts=((5, 0), (6, 0), (7, 0)), fire_ignition=())
    with pytest.raises(ValueError):
        evidence_distance(cfg)
