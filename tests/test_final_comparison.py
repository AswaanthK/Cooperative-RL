"""Check the comparison gate and dependence on matched training seeds."""

import json

import numpy as np
import pytest

from analysis.final_comparison import METRICS, guardrail, paired_differences
from curriculum.samplers import UniformSampler
from curriculum.teachers import TeacherP
from eval.worlds import load_suite
from scripts.comparison import REPO, demonstration_config, pilot_screen, prepare_plan, require_pilot_screen


def test_current_retention_pilot_cannot_authorize_a_final_comparison():
    with pytest.raises(ValueError, match="0/3 seeds rescued from tick zero and 3/3 met 95% salvage"):
        pilot_screen(REPO / "docs" / "t45-retention" / "retention-summary.json", "retained")


def test_pilot_threshold_requires_every_seed_to_meet_salvage(tmp_path):
    rows = [{"name": f"candidate_s{seed}", "seed": seed, "sampler": "teacher_fbc_retained",
             "source_revision": "pilot", "feasible_rescues": int(seed < 2), "feasible_episodes": 60,
             "infeasible_episodes": 30, "evaluation": {"feasible_completion": int(seed < 2) / 60,
                                                       "infeasible_salvage": 0.95}}
            for seed in range(3)]
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps({"runs": rows}), encoding="utf-8")
    passing = pilot_screen(path, "candidate")
    assert passing["sampler"] == "teacher_fbc_retained"
    passing["seeds"][2]["infeasible_salvage"] = 0.94
    with pytest.raises(ValueError, match="2/3 met 95% salvage"):
        require_pilot_screen("candidate", passing["seeds"])


def test_paired_interval_aligns_by_seed_before_resampling():
    def run(seed, completion):
        return {"seed": seed, "rescues": int(completion * 60),
                "metrics": {**dict.fromkeys(METRICS, 1.0), "feasible_completion": completion}}

    baseline = [run(0, 0.1), run(1, 0.3), run(2, 0.5), run(3, 0.7), run(4, 0.9)]
    # Identical paired differences give a point interval despite large between-seed spread.
    method = list(reversed([run(row["seed"], row["metrics"]["feasible_completion"] - 0.05)
                            for row in baseline]))
    result = paired_differences(method, baseline, samples=400, seed=0)
    assert result["feasible_completion"]["ci95"] == pytest.approx((-0.05, -0.05))
    check = guardrail(method, result["feasible_completion"])
    assert check["passes"] and check["lower_ci_clears_margin"]
    assert not check["feasible_completion_improved_over_uniform"]
    with pytest.raises(ValueError, match="matching training seed"):
        paired_differences(method[:-1], baseline, samples=400, seed=0)


def test_demonstration_plan_holds_out_frozen_start_assignments():
    screen = pilot_screen(REPO / "docs/t45-demonstration/unweighted-summary.json", "unweighted")
    plan = prepare_plan(REPO / "configs/mappo_8x8.yaml", steps=120_000, probe_every=2_500,
                        threads=1, ablation="teacher_fbc_onestep", screen=screen, recipe="imitation")
    method = demonstration_config(plan, "method", 2)
    ablation = demonstration_config(plan, "ablation", 2)
    assert method["rescue_weight"] == 1.0
    assert ablation == {**method, "rescue_weight": 0.0}

    held_out = {world.scenario.agent_starts for world in load_suite("hard")}
    rng = np.random.default_rng(42)
    options = plan["config"]["scenarios"]
    uniform, adaptive = UniformSampler(options), TeacherP(options, sampling_cap=0.8)
    assert all(sample.agent_starts not in held_out for group in adaptive.probes.values() for sample in group)
    for sampler in (uniform, adaptive):
        assert all(sampler.sample(rng).agent_starts not in held_out for _ in range(120))
