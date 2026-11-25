from dataclasses import replace

import pytest

from baselines.faster_scout import SharedStagingScoutPolicy
from coop_rescue import RescueParallelEnv
from eval.grid_size_pilot import GRID_SIZES, certify_cut, grid_worlds
from eval.policy import run_episode
from eval.worlds import EvalWorld
from test_rule_baselines import ActorInputsOnly


def test_16x16_preserves_the_cut_and_rejects_padding_the_old_wall():
    small = next(world for world in grid_worlds(8, "test") if len(world.scenario.seals) == 2)
    large = next(world for world in grid_worlds(16, "test") if len(world.scenario.seals) == 2)
    assert certify_cut((large,)) >= large.scenario.seal_tick
    bare_resize = EvalWorld(replace(small.scenario, size=16), small.seed)
    with pytest.raises(ValueError, match="isolate the patient"):
        certify_cut((bare_resize,))


def test_grid_pairs_preserve_cases_and_hold_out_start_groups():
    for split in ("train", "validation", "test"):
        original, expanded = (grid_worlds(size, split) for size in GRID_SIZES)
        for left, right in zip(original, expanded, strict=True):
            cfg, larger = left.scenario, right.scenario
            assert left.seed == right.seed and cfg.pair_id == larger.pair_id
            assert (cfg.seals, cfg.seal_tick, cfg.commander) == (larger.seals, larger.seal_tick, larger.commander)
            assert cfg.horizon == larger.horizon and cfg.fire_interval == larger.fire_interval
    for size in GRID_SIZES:
        starts = lambda split: {frozenset(w.scenario.agent_starts) for w in grid_worlds(size, split)}
        assert starts("train").isdisjoint(starts("validation") | starts("test"))
        assert starts("validation").isdisjoint(starts("test"))


def test_shared_scout_witnesses_both_layouts_with_the_same_actor_input_width():
    widths = []
    for size in GRID_SIZES:
        worlds = grid_worlds(size, "test")
        a_seal = next(w for w in worlds if w.scenario.seals == ("A",) and w.scenario.seal_tick == 16)
        both = next(w for w in worlds if w.scenario.pair_id == a_seal.scenario.pair_id and len(w.scenario.seals) == 2)
        scout = ActorInputsOnly(SharedStagingScoutPolicy())
        outcome = run_episode(scout, a_seal.scenario, a_seal.seed)
        widths.append(outcome.obs_dim)
        assert outcome.episode_summary()["full_completion"]
        assert run_episode(scout, both.scenario, both.seed).episode_summary()["mobile_safe"] == 3
    assert widths[0] == widths[1]
