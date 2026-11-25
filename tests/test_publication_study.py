from dataclasses import replace

import numpy as np

from coop_rescue import AGENT_IDS, RescueParallelEnv
from coop_rescue.env import WAIT
from curriculum.samplers import UniformSampler
from curriculum.teachers import TeacherP
from eval.publication_worlds import SUITES, excluded_layouts, start_groups, suite_worlds
from scripts.publication_study import PHASES, assignments, prepare_manifest


def test_all_roles_and_seals_stay_in_their_declared_split():
    groups = start_groups()
    assert [len(groups[name]) for name in ("train", "validation", "test")] == [10, 4, 6]
    suites = {name: suite_worlds(groups, name) for name in SUITES}
    assert [len(suites[name]) for name in SUITES] == [1080, 144, 216, 216]
    layouts = {name: {tuple(sorted(w.scenario.agent_starts)) for w in worlds}
               for name, worlds in suites.items()}
    assert not layouts["training"] & (layouts["validation"] | layouts["nominal"])
    assert not layouts["validation"] & layouts["nominal"]
    assert layouts["nominal"] == layouts["shifted"]
    for original, shifted in zip(suites["nominal"], suites["shifted"], strict=True):
        assert replace(original.scenario, kit=(4, 1), patient=(3, 6), name=shifted.scenario.name) == shifted.scenario
        assert original.seed == shifted.seed


def test_matched_world_observations_agree_before_the_seal():
    worlds = suite_worlds(start_groups(), "nominal")
    for cases in (worlds[:3], worlds[3:6]):
        envs = [RescueParallelEnv() for _ in cases]
        observations = [env.reset(seed=w.seed, options={"scenario": w.scenario})[0]
                        for env, w in zip(envs, cases, strict=True)]
        for _ in range(cases[0].scenario.seal_tick):
            for agent in AGENT_IDS:
                for key in ("obs", "action_mask"):
                    for obs in observations[1:]:
                        np.testing.assert_array_equal(observations[0][agent][key], obs[agent][key])
            observations = [env.step(dict.fromkeys(AGENT_IDS, WAIT))[0] for env in envs]


def test_ppo_and_teacher_probes_cannot_sample_a_reserved_start_group():
    manifest = prepare_manifest(smoke=True)
    cfg = manifest["mappo"]["scenarios"]
    excluded = {tuple(map(tuple, order)) for order in excluded_layouts(manifest["start_groups"])}
    assert len(excluded) == 60
    rng = np.random.default_rng(234)
    samplers = (UniformSampler(cfg), TeacherP(cfg, sampling_cap=0.8))
    for sampler in samplers:
        assert all(sampler.sample(rng).agent_starts not in excluded for _ in range(200))
    assert all(probe.agent_starts not in excluded for probes in samplers[1].probes.values() for probe in probes)
    assert {batch: len(assignments(manifest, batch)) for batch in PHASES} == {
        "core": 4, "long": 1, "pilot": 2, "faster": 1, "rules": 5,
    }
