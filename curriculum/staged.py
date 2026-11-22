"""Move feasible training starts earlier as rescue completion improves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from coop_rescue import ScenarioConfig, sample_training_scenario
from baselines.always_rescue import AlwaysRescuePolicy
from eval.worlds import load_suite

from .checkpoints import CheckpointStart, decision_path_from_policy
from .teachers import TrainingStart, _scenario_options, _timing_bins, rescue_witnesses

STAGES = ("treatment_finish", "joint_treatment", "kit_pickup", "tick_zero")


class TeacherStagedFBC:
    """Keep the stratum mix fixed and scaffold feasible episodes at one stage.

    Each stage advances after full rescues on at least half the fixed probes
    in every timing context. Probe layouts and the frozen hard test layouts
    are excluded from training, including ordinary tick-zero starts.
    """

    stages = STAGES
    include_intermediate = False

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
        self._checkpoints: dict[str, list[CheckpointStart]] = {stage: [] for stage in self.stages[:-1]}
        self._probes: dict[str, dict[tuple[int, int], tuple[TrainingStart, ...]]] = {stage: {} for stage in self.stages}
        self._reserved_layouts = {world.scenario.agent_starts for world in load_suite("hard")}

        timings = _timing_bins(scenarios)
        probe_rng = np.random.default_rng(probe_seed)
        for timing in timings:
            cases = rescue_witnesses(
                probe_rng, self._options, timing, probes_per_context, include_treatment_finish=True,
                include_intermediate=self.include_intermediate,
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
                include_intermediate=self.include_intermediate,
                excluded_layouts=self._reserved_layouts, unique_layouts=True,
            )
            for starts in zip(*cases, strict=True):
                stage = starts[0].stage
                if stage in self._checkpoints:
                    self._checkpoints[stage].extend(starts)

    @property
    def stage(self) -> str:
        return self.stages[self._stage_index]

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


class TeacherRefinedFBC(TeacherStagedFBC):
    """Use smaller reverse steps and rehearse the stages already mastered.

    A stage advances after two consecutive probe passes reach the completion
    threshold in each context. One quarter of checkpoint draws revisit an
    earlier stage, with the same fraction of feasible draws rehearsed after
    reaching tick zero. All unlocked stages remain in the fixed probe set.
    """

    stages = ("treatment_finish", "treatment_two_remaining", "joint_treatment",
              "patient_approach_near", "patient_approach_far", "kit_departure", "kit_pickup", "tick_zero")
    include_intermediate = True

    def __init__(self, scenarios: Mapping[str, Any], *, rehearsal_fraction: float = 0.25,
                 advance_confirmations: int = 2, **kwargs):
        if not 0 <= rehearsal_fraction <= 1 or advance_confirmations < 1:
            raise ValueError("invalid refined curriculum rehearsal fraction or confirmations")
        super().__init__(scenarios, **kwargs)
        self.rehearsal_fraction = rehearsal_fraction
        self.advance_confirmations = advance_confirmations
        self._confirmed = 0
        self._retention: dict[str, float] = {}

    @property
    def probes(self) -> dict[tuple[str, int, int], tuple[TrainingStart, ...]]:
        return {(stage, *timing): starts
                for stage in self.stages[:self._stage_index + 1]
                for timing, starts in self._probes[stage].items()}

    def sample_start(self, rng: np.random.Generator) -> TrainingStart:
        start = super().sample_start(rng)
        feasible = start.scenario.stratum == "F" if isinstance(start, CheckpointStart) else start.stratum == "F"
        eligible = isinstance(start, CheckpointStart) or self.stage == "tick_zero"
        if feasible and eligible and self._stage_index and rng.random() < self.rehearsal_fraction:
            stage = self.stages[int(rng.integers(self._stage_index))]
            bank = self._checkpoints[stage]
            return bank[int(rng.integers(len(bank)))]
        return start

    def update(self, probe_summaries: list[dict]) -> None:
        scores = {summary["bin"]: summary["feasible_completion"] for summary in probe_summaries}
        if scores.keys() != self.probes.keys() or len(scores) != len(probe_summaries):
            raise ValueError("refined FBC needs one summary for each unlocked probe context")
        completion = {timing: scores[(self.stage, *timing)] for timing in self._probes[self.stage]}
        self._last_stage = self.stage
        self._last_completion = completion
        self._retention = {f"{stage}_s{seal}_f{fire}": rate for (stage, seal, fire), rate in scores.items()}
        passed = all(np.isfinite(rate) and rate >= self.advance_completion for rate in completion.values())
        self._confirmed = self._confirmed + 1 if passed else 0
        if self.stage != "tick_zero" and self._confirmed >= self.advance_confirmations:
            self._stage_index += 1
            self._confirmed = 0

    def state(self) -> dict:
        return {**super().state(), "probe_retention": self._retention, "stage_confirmations": self._confirmed}


class TeacherStepFBC(TeacherRefinedFBC):
    """Replay the same witness bank with one earlier decision at every stage."""

    def __init__(self, scenarios: Mapping[str, Any], **kwargs):
        super().__init__(scenarios, **kwargs)
        initial_probes = self._probes["tick_zero"]
        bank_paths = [decision_path_from_policy(AlwaysRescuePolicy(), start.scenario, start.seed)
                      for start in self._checkpoints["joint_treatment"]]
        probe_paths = {
            timing: [decision_path_from_policy(AlwaysRescuePolicy(), start.scenario, start.seed)
                     for start in starts]
            for timing, starts in self._probes["joint_treatment"].items()
        }
        paths = bank_paths + [path for group in probe_paths.values() for path in group]
        latest_treatment = max(path["joint_treatment"].tick for path in paths)
        self.stages = ("treatment_finish", "treatment_two_remaining", "joint_treatment") + tuple(
            f"before_treatment_{offset}" for offset in range(1, latest_treatment)
        ) + ("tick_zero",)
        self._checkpoints = {}
        self._probes = {"tick_zero": initial_probes}
        for stage in self.stages[:-1]:
            self._checkpoints[stage] = [path.get(stage) or replace(path["tick_zero"], stage=stage)
                                        for path in bank_paths]
            self._probes[stage] = {
                timing: tuple(path.get(stage) or replace(path["tick_zero"], stage=stage) for path in group)
                for timing, group in probe_paths.items()
            }


class TeacherRetainedFBC(TeacherStepFBC):
    """Protect validated rescue skills with stage revisits and checkpoint recovery.

    Best-policy ranking uses the number of consecutive solved stages,
    progress at the first unsolved stage, the weakest retained success rate,
    and infeasible mobile salvage. Probes choose the action.
    The trainer saves or restores policy, critic, and optimizer state.
    """

    def __init__(self, scenarios: Mapping[str, Any], **kwargs):
        super().__init__(scenarios, **kwargs)
        self._furthest_index = 0
        self._mastered_prefix = 0
        self._best_quality: tuple | None = None
        self._best_stage: str | None = None
        self._validation_salvage = float("nan")
        self._revisits = 0
        self._recoveries = 0
        self.checkpoint_action: str | None = None
        self._infeasible_probes = {
            timing: tuple(replace(scenario, seals=tuple(scenario.gate_map), stratum="I") for scenario in starts)
            for timing, starts in self._probes["tick_zero"].items()
        }

    @property
    def probes(self) -> dict[tuple[str, int, int], tuple[TrainingStart, ...]]:
        probes = {(stage, *timing): starts
                  for stage in self.stages[:self._furthest_index + 1]
                  for timing, starts in self._probes[stage].items()}
        probes.update({("infeasible", *timing): starts for timing, starts in self._infeasible_probes.items()})
        return probes

    def sample_start(self, rng: np.random.Generator) -> TrainingStart:
        start = TeacherStagedFBC.sample_start(self, rng)
        feasible = start.scenario.stratum == "F" if isinstance(start, CheckpointStart) else start.stratum == "F"
        earlier = [stage for stage in self.stages[:self._mastered_prefix] if stage != self.stage]
        eligible = isinstance(start, CheckpointStart) or self.stage == "tick_zero"
        if feasible and eligible and earlier and rng.random() < self.rehearsal_fraction:
            bank = self._checkpoints[earlier[int(rng.integers(len(earlier)))]]
            return bank[int(rng.integers(len(bank)))]
        return start

    def update(self, probe_summaries: list[dict]) -> None:
        observations = {summary["bin"]: summary for summary in probe_summaries}
        if observations.keys() != self.probes.keys() or len(observations) != len(probe_summaries):
            raise ValueError("retention control requires every unlocked probe context")
        scores = {key: float(summary["feasible_completion"]) for key, summary in observations.items()
                  if key[0] != "infeasible"}
        salvage = min(float(summary["infeasible_salvage"]) for key, summary in observations.items()
                      if key[0] == "infeasible")
        if not all(np.isfinite(rate) and 0 <= rate <= 1 for rate in [*scores.values(), salvage]):
            raise ValueError("retention probe rates must be finite values in [0, 1]")

        rates = [[scores[(stage, *timing)] for timing in self._probes[stage]]
                 for stage in self.stages[:self._furthest_index + 1]]
        passed = [min(values) >= self.advance_completion for values in rates]
        prefix = next((index for index, success in enumerate(passed) if not success), len(passed))
        progress = float(np.mean(rates[prefix])) if prefix < len(rates) else 0.0
        retained = min(min(values) for values in rates[:prefix]) if prefix else 0.0
        quality = (prefix, progress, retained, salvage)

        self._last_stage = self.stage
        self._last_completion = {timing: scores[(self.stage, *timing)] for timing in self._probes[self.stage]}
        self._retention = {f"{stage}_s{seal}_f{fire}": rate for (stage, seal, fire), rate in scores.items()}
        self._validation_salvage = salvage
        self.checkpoint_action = None
        if self._best_quality is None or quality > self._best_quality:
            self._best_quality, self._best_stage = quality, self.stage
            self.checkpoint_action = "save"
        elif quality < self._best_quality and any(value > 0 for value in self._best_quality):
            self.checkpoint_action = "restore"
            self._recoveries += 1

        failed = next((index for index in range(self._mastered_prefix) if not passed[index]), None)
        if failed is not None and failed != self._stage_index:
            self._stage_index = failed
            self._revisits += 1
        if failed is not None or self.checkpoint_action == "restore":
            self._confirmed = 0
            return

        self._confirmed = self._confirmed + 1 if all(passed[:self._stage_index + 1]) else 0
        if self.stage != "tick_zero" and self._confirmed >= self.advance_confirmations:
            self._mastered_prefix = max(self._mastered_prefix, self._stage_index + 1)
            self._stage_index += 1
            self._furthest_index = max(self._furthest_index, self._stage_index)
            self._confirmed = 0

    def state(self) -> dict:
        return {**super().state(), "furthest_stage": self.stages[self._furthest_index],
                "mastered_stage_count": self._mastered_prefix, "best_probed_stage": self._best_stage,
                "best_validation_score": self._best_quality, "validation_infeasible_salvage": self._validation_salvage,
                "stage_revisits": self._revisits, "checkpoint_recoveries": self._recoveries,
                "last_checkpoint_action": self.checkpoint_action}


def summarize_starts(
    starts: Sequence[TrainingStart], episodes: Sequence[dict], milestones: Sequence[dict] | None = None,
) -> dict[str, dict[str, int]]:
    """Report actual training outcomes by episode start, excluding probe rollouts."""
    counts: dict[str, dict[str, int]] = {}
    progress = [{} for _ in episodes] if milestones is None else milestones
    for start, episode, events in zip(starts, episodes, progress, strict=True):
        if isinstance(start, CheckpointStart):
            label = start.stage
        else:
            label = "tick_zero_feasible" if episode["feasible"] else "tick_zero_infeasible"
        group = counts.setdefault(label, {"episodes": 0, "full_completion": 0, "patient_sheltered": 0,
                                           "all_mobile_safe": 0, "kit_pickup": 0,
                                           "treatment_started": 0, "treatment_completed": 0,
                                           "treatment_positioned": 0, "initial_treatment_positioned": 0})
        group["episodes"] += 1
        group["full_completion"] += int(episode["full_completion"])
        group["patient_sheltered"] += int(episode["patient_safe"])
        group["all_mobile_safe"] += int(episode["mobile_safe"] == 3)
        for milestone in ("kit_pickup", "treatment_started", "treatment_completed",
                          "treatment_positioned", "initial_treatment_positioned"):
            group[milestone] += int(events.get(milestone, False))
    return counts
