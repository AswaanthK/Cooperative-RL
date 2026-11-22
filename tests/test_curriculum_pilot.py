"""The exploratory readiness screen requires rescue across independent seeds."""

import pytest

from analysis.curriculum_pilot import build_report


def record(seed, rescues, salvage=1.0):
    return {"name": f"refined_s{seed}", "seed": seed, "feasible_rescues": rescues,
            "evaluation": {"infeasible_salvage": salvage}}


def test_screen_requires_multiple_rescue_seeds_and_survival_in_every_seed():
    screen = lambda records: build_report(records, "matched")["conditions"]["refined"]["T49_ready"]
    assert not screen([record(0, 1), record(1, 1)])
    assert not screen([record(0, 60), record(1, 0), record(2, 0)])
    assert not screen([record(0, 1), record(1, 1), record(2, 0, 0.94)])
    assert screen([record(0, 1), record(1, 1), record(2, 0, 0.95)])
    with pytest.raises(ValueError, match="unique"):
        screen([record(0, 1), record(0, 1), record(2, 1)])


def test_sweep_selection_uses_validation_progress():
    runs = [
        {**record(0, 60), "name": "sweep0_s0", "stage": "treatment_finish",
         "validation_completion": 0.0, "lr": 0.0003, "entropy_coef": 0.01},
        {**record(0, 0), "name": "sweep1_s0", "stage": "joint_treatment",
         "validation_completion": 0.5, "lr": 0.0001, "entropy_coef": 0.03},
    ]
    assert build_report(runs, "sweep")["selection"]["name"] == "sweep1_s0"
