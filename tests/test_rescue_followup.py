from dataclasses import replace

import numpy as np
import torch

from baselines.crossing_guard import GateCrossingGuard
from baselines.faster_scout import FasterScoutRulePolicy, SharedStagingScoutPolicy
from coop_rescue import AGENT_IDS, RescueParallelEnv
from coop_rescue.env import E
from eval.policy import Policy
from eval.publication_worlds import BASE
from eval.rescue_followup import (
    TEST_LAYOUTS, TRAIN_LAYOUTS, blueprint, evaluate_layout, evaluation_worlds, training_worlds,
)
from eval.worlds import EvalWorld
from mappo.demonstration import record_demonstrations
from test_rule_baselines import ActorInputsOnly


class MoveEast(Policy):
    def act(self, env, obs):
        return dict.fromkeys(AGENT_IDS, E), None


def test_crossing_guard_prevents_stranding_and_cut_retreat_recovers_salvage():
    cfg = replace(BASE, seals=("A", "B"), stratum="I", agent_starts=((2, 2), (3, 2), (4, 2)))
    world = EvalWorld(cfg, 42)
    original = evaluate_layout(MoveEast(), [world], (0,))[0]
    guarded = evaluate_layout(GateCrossingGuard(MoveEast(), retreat_on_cut=True), [world], (0,))[0]
    assert original["patient_side_at_seal"] == ["A1"]
    assert original["patient_side_at_horizon"] == ["A1"]
    assert guarded["patient_side_at_seal"] == guarded["on_gate_at_seal"] == []
    assert guarded["mobile_safe"] >= 2


def test_shared_post_recovers_late_gate_a_without_hidden_schedule_access():
    worlds = evaluation_worlds("validation", "nominal")
    late_a = next(w for w in worlds if w.scenario.seal_tick == 16 and w.scenario.seals == ("A",))
    late_cut = next(w for w in worlds if w.scenario.pair_id == late_a.scenario.pair_id
                    and w.scenario.seals == ("A", "B"))
    original = evaluate_layout(ActorInputsOnly(FasterScoutRulePolicy()), (late_a,), (0,))[0]
    improved, cut = evaluate_layout(ActorInputsOnly(SharedStagingScoutPolicy()), (late_a, late_cut), (0,))
    assert not original["full_completion"]
    assert improved["full_completion"] and improved["safe_carry"]
    assert improved["carry_tick"] == original["carry_tick"] - 1
    assert cut["mobile_safe"] == len(AGENT_IDS) and not cut["patient_side_at_seal"]


def test_blueprint_independent_of_hidden_state_and_training_uses_the_same_context():
    twin = replace(BASE, seals=("A", "B"), stratum="I", pair_id="hidden", seal_tick=16)
    public = blueprint(BASE, True)
    np.testing.assert_array_equal(public, blueprint(twin, True))
    assert not blueprint(twin, False).any()
    assert blueprint(twin, False).shape == public.shape
    base_obs, _ = RescueParallelEnv(BASE).reset()
    original_width = base_obs[AGENT_IDS[0]]["obs"].shape[-1]
    data = record_demonstrations((EvalWorld(BASE, 17),), FasterScoutRulePolicy(),
                                 context=lambda cfg: blueprint(cfg, True))
    assert data.obs.shape[-1] == original_width + public.size
    torch.testing.assert_close(data.obs[0, 0, 0, original_width:], torch.from_numpy(public))


def test_matched_layouts_hold_out_starts_and_placement_combinations():
    train, varied = training_worlds(False), training_worlds(True)
    assert len(train) == len(varied) == 1080
    assert {(w.scenario.kit, w.scenario.patient) for w in varied} == set(TRAIN_LAYOUTS)
    assert set(TRAIN_LAYOUTS) & set(TEST_LAYOUTS.values()) == {TEST_LAYOUTS["nominal"]}
    key = lambda w: (w.seed, w.scenario.agent_starts, w.scenario.pair_id, w.scenario.seals)
    assert [key(w) for w in train] == [key(w) for w in varied]
    grid = evaluation_worlds("nominal", "nominal")
    shifted = evaluation_worlds("nominal", "shifted")
    assert [key(w) for w in grid] == [key(w) for w in shifted]
    assert not {tuple(sorted(w.scenario.agent_starts)) for w in grid} & {
        tuple(sorted(w.scenario.agent_starts)) for w in varied
    }
