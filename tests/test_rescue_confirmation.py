from dataclasses import replace

from baselines.crossing_guard import FireRetreatGuard, GateCrossingGuard
from baselines.evacuate import AlwaysEvacuatePolicy
from baselines.oracle_policy import OraclePolicy
from baselines.planned_navigation import CoordinatedStagingScout, PlannedNavigationPolicy
from coop_rescue.env import WAIT
from eval.policy import run_episode
from eval.publication_worlds import BASE
from eval.rescue_confirmation import EVAL_SEED_OFFSET, FRESH_LAYOUTS, confirmation_worlds, postseal_carry_bound
from eval.rescue_followup import TEST_LAYOUTS, TRAIN_LAYOUTS, evaluation_worlds
from test_rule_baselines import ActorInputsOnly


class LingerBesidesFire(AlwaysEvacuatePolicy):
    def act(self, env, obs):
        actions, report = super().act(env, obs)
        actions["A1"] = WAIT
        return actions, report


def test_fire_retreat_uses_local_fire_even_with_only_one_seal_observed():
    cfg = replace(BASE, seals=("A", "B"), stratum="I", seal_tick=16,
                  agent_starts=((7, 2), (0, 1), (0, 2)))
    control = run_episode(ActorInputsOnly(GateCrossingGuard(LingerBesidesFire(), retreat_on_cut=True)), cfg, 42)
    revised = run_episode(ActorInputsOnly(FireRetreatGuard(LingerBesidesFire())), cfg, 42)
    assert control.deaths == [("A1", 20)]
    assert revised.episode_summary()["mobile_safe"] == 3


def test_planned_navigation_leaves_pickup_and_joint_treatment_to_the_actor():
    cfg = next(w.scenario for w in evaluation_worlds("validation", "shifted")
               if w.scenario.seals == ("A",) and w.scenario.seal_tick == 12)
    guide = ActorInputsOnly(PlannedNavigationPolicy(CoordinatedStagingScout()))
    assert run_episode(guide, cfg, 42).episode_summary()["full_completion"]
    evacuator = ActorInputsOnly(PlannedNavigationPolicy(AlwaysEvacuatePolicy()))
    assert run_episode(evacuator, cfg, 42).kit_pos == cfg.kit


def test_shifted_late_gate_a_misses_deadline_even_from_ideal_shelter_side_cells():
    w = next(w for w in confirmation_worlds("shifted") if w.scenario.seals == ("A",) and w.scenario.seal_tick == 16)
    staged = postseal_carry_bound(w.scenario, staging=((4, 2),))
    optimistic = postseal_carry_bound(w.scenario)
    assert (staged["first_carry"], optimistic["first_carry"], optimistic["last_safe_carry"]) == (25, 24, 22)
    assert not optimistic["possible_by_bound"]
    assert run_episode(OraclePolicy(), w.scenario, w.seed).episode_summary()["full_completion"]


def test_confirmation_uses_new_placements_and_paired_environment_seeds():
    assert set(FRESH_LAYOUTS.values()).isdisjoint((*TRAIN_LAYOUTS, *TEST_LAYOUTS.values()))
    previous = evaluation_worlds("nominal", "nominal")
    for name in FRESH_LAYOUTS:
        current = confirmation_worlds(name)
        assert len(current) == len(previous)
        for new, old in zip(current, previous):
            assert new.seed == old.seed + EVAL_SEED_OFFSET
            assert new.scenario.agent_starts == old.scenario.agent_starts
            assert new.scenario.seals == old.scenario.seals
            assert new.scenario.pair_id == old.scenario.pair_id
