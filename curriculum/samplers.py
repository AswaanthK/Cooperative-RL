"""T37: the baseline sampler and the interface for curriculum teachers."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol

import numpy as np

from coop_rescue import ScenarioConfig, sample_training_scenario


class Sampler(Protocol):
    """Draw training scenarios with the trainer's RNG; accept probe results."""

    def sample(self, rng: np.random.Generator) -> ScenarioConfig: ...

    def update(self, probe_summaries: list[dict]) -> None: ...


class UniformSampler:
    """The existing U condition: use the configured, static F/I mix."""

    def __init__(self, scenarios: Mapping[str, Any]):
        self._options = {
            **_scenario_options(scenarios),
            "seal_ticks": tuple(scenarios["seal_ticks"]),
            "fire_intervals": tuple(scenarios["fire_intervals"]),
        }
        if scenarios.get("placements"):  # optional (kit, patient) randomization; YAML lists -> tuples
            self._options["placements"] = tuple((tuple(kit), tuple(patient)) for kit, patient in scenarios["placements"])

    def sample(self, rng: np.random.Generator) -> ScenarioConfig:
        return sample_training_scenario(rng, **self._options)

    def update(self, probe_summaries: list[dict]) -> None:
        """Uniform draws do not adapt to the probe results."""


from .teachers import TeacherD, TeacherFBC, TeacherP, _scenario_options  # noqa: E402
from .staged import TeacherRefinedFBC, TeacherRetainedFBC, TeacherStagedFBC, TeacherStepFBC  # noqa: E402

# A sampler with a `probes` attribute is adaptive: the trainer runs those probe
# episodes on a schedule, charges their steps and passes the results to update().
SAMPLERS: dict[str, Callable[[Mapping[str, Any]], Sampler]] = {
    "uniform": UniformSampler,
    "teacher_d": TeacherD,
    "teacher_p": TeacherP,
    "teacher_fbc": TeacherFBC,
    "teacher_fbc_staged": TeacherStagedFBC,
    "teacher_fbc_refined": TeacherRefinedFBC,
    "teacher_fbc_onestep": TeacherStepFBC,
    "teacher_fbc_retained": TeacherRetainedFBC,
}

from .layout_teacher import TeacherDLayouts  # noqa: E402

SAMPLERS["teacher_d_layouts"] = TeacherDLayouts
