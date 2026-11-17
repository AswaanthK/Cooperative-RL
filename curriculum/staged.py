"""Move feasible training starts earlier as rescue completion improves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from coop_rescue import ScenarioConfig, sample_training_scenario
from eval.worlds import load_suite

from .checkpoints import CheckpointStart
from .teachers import TrainingStart, _scenario_options, _timing_bins, rescue_witnesses

STAGES = ("treatment_finish", "joint_treatment", "kit_pickup", "tick_zero")


class TeacherStagedFBC:
    """Keep the stratum mix fixed and scaffold feasible episodes at one stage.

    Each stage advances after full rescues on at least half the fixed probes
    in every timing context. Probe layouts and the frozen hard test layouts
    are excluded from training, including ordinary tick-zero starts.
    """

    def __init__(
        self,
        scenarios: Mapping[str, Any],
        checkpoints_per_context: int = 16,
        probes_per_context: int = 8,
        checkpoint_fraction: float = 0.8,
        advance_completion: float = 0.5,
        bank_seed: int = 0,
        probe_seed: int = 1,
    ):
        if checkpoints_per_context < 1 or probes_per_context < 1:
            raise ValueError("staged FBC needs training checkpoints and validation probes")
        if not 0 <= checkpoint_fraction <= 1 or not 0 < advance_completion <= 1:
            raise ValueError("invalid staged FBC checkpoint fraction or completion threshold")
        self._options = _scenario_options(scenarios)
        if not self._options["randomize_starts"] or not 0 <= self._options["p_infeasible"] < 1:
            raise ValueError("staged FBC needs randomized starts and some feasible training episodes")
        self._seal_ticks = tuple(scenarios["seal_ticks"])
        self._fire_intervals = tuple(scenarios["fire_intervals"])
        self.checkpoint_fraction = checkpoint_fraction
        self.advance_completion = advance_completion
        self._stage_index = 0
        self._last_stage: str | None = None
        self._last_completion: dict[tuple[int, int], float] = {}
        self._checkpoints: dict[str, list[CheckpointStart]] = {stage: [] for stage in STAGES[:-1]}
        self._probes: dict[str, dict[tuple[int, int], tuple[TrainingStart, ...]]] = {stage: {} for stage in STAGES}
        self._reserved_layouts = {world.scenario.agent_starts for world in load_suite("hard")}

        timings = _timing_bins(scenarios)
        probe_rng = np.random.default_rng(probe_seed)
        for timing in timings:
            cases = rescue_witnesses(
                probe_rng, self._options, timing, probes_per_context, include_treatment_finish=True,
                excluded_layouts=self._reserved_layouts, unique_layouts=True,
            )
            worlds = tuple(case[0].scenario for case in cases)
            self._reserved_layouts.update(world.agent_starts for world in worlds)
            self._probes["tick_zero"][timing] = worlds
            for starts in zip(*cases, strict=True):
                stage = starts[0].stage
                if stage in self._checkpoints:
                    self._probes[stage][timing] = starts

        bank_rng = np.random.default_rng(bank_seed)
        for timing in timings:
            cases = rescue_witnesses(
                bank_rng, self._options, timing, checkpoints_per_context, include_treatment_finish=True,
                excluded_layouts=self._reserved_layouts, unique_layouts=True,
            )
            for starts in zip(*cases, strict=True):
                stage = starts[0].stage
                if stage in self._checkpoints:
                    self._checkpoints[stage].extend(starts)

    @property
    def stage(self) -> str:
        return STAGES[self._stage_index]

    @property
    def probes(self) -> dict[tuple[int, int], tuple[TrainingStart, ...]]:
        return self._probes[self.stage]

    def sample(self, rng: np.random.Generator) -> ScenarioConfig:
        start = self.sample_start(rng)
        return start.scenario if isinstance(start, CheckpointStart) else start

    def sample_start(self, rng: np.random.Generator) -> TrainingStart:
        infeasible = rng.random() < self._options["p_infeasible"]
        if not infeasible and self.stage != "tick_zero" and rng.random() < self.checkpoint_fraction:
            bank = self._checkpoints[self.stage]
            return bank[int(rng.integers(len(bank)))]
        options = {**self._options, "p_infeasible": float(infeasible)}
        for _ in range(1000):
            scenario = sample_training_scenario(
                rng, seal_ticks=self._seal_ticks, fire_intervals=self._fire_intervals, **options,
            )
            if scenario.agent_starts not in self._reserved_layouts:
                return scenario
        raise RuntimeError("could not draw a training start outside the reserved layouts")

    def update(self, probe_summaries: list[dict]) -> None:
        completion = {summary["bin"]: summary["feasible_completion"] for summary in probe_summaries}
        if completion.keys() != self.probes.keys() or len(completion) != len(probe_summaries):
            raise ValueError("staged FBC needs one summary for each current probe context")
        self._last_stage = self.stage
        self._last_completion = completion
        if self.stage != "tick_zero" and all(rate >= self.advance_completion for rate in completion.values()):
            self._stage_index += 1

    def state(self) -> dict:
        return {
            "curriculum_stage": self.stage,
            "probed_stage": self._last_stage,
            "probe_completion": {f"s{seal}_f{fire}": rate for (seal, fire), rate in self._last_completion.items()},
        }


def summarize_starts(starts: Sequence[TrainingStart], episodes: Sequence[dict]) -> dict[str, dict[str, int]]:
    """Report actual training outcomes by episode start, excluding probe rollouts."""
    counts: dict[str, dict[str, int]] = {}
    for start, episode in zip(starts, episodes, strict=True):
        if isinstance(start, CheckpointStart):
            label = start.stage
        else:
            label = "tick_zero_feasible" if episode["feasible"] else "tick_zero_infeasible"
        group = counts.setdefault(label, {"episodes": 0, "full_completion": 0, "patient_sheltered": 0, "all_mobile_safe": 0})
        group["episodes"] += 1
        group["full_completion"] += int(episode["full_completion"])
        group["patient_sheltered"] += int(episode["patient_safe"])
        group["all_mobile_safe"] += int(episode["mobile_safe"] == 3)
    return counts
