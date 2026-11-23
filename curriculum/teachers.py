"""Adaptive teachers: samplers that reweight context bins from probe results.

Teacher D combines diagnostic error E and avoidable mobile loss H.
FBC also measures feasible rescue completion on curriculum checkpoints.

Teachers choose certified scenarios and start states using evaluator-only
probe summaries. The actor receives the simulator's observations.

Teacher D uses the following choices on the 8x8 family:
- Context bins are seal tick x fire interval. The layout family is single and
  the evidence-distance band is constant on the current config (T30).
- Every bin is probed at every update, instead of four rotating bins.
- The F/I mix is drawn per episode with `p_infeasible`, as in the uniform
  sampler, instead of exact batch quotas; there is no A stratum. One priority
  table is shared by both strata, because each bin's loss is measured on
  matched F/I probe pairs.
"""
from __future__ import annotations

from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from baselines.always_rescue import AlwaysRescuePolicy
from coop_rescue import ScenarioConfig, sample_training_scenario
from coop_rescue.config import Pos

from .bins import ContextBin, all_bins, bin_of
from .checkpoints import CheckpointStart, Stage, UnsuccessfulRescue, checkpoints_from_policy
from .priority import BIN_CAP, PriorityTable

MOBILE_AGENTS = 3  # planner maximum of mobile survivors on this map
REPORT_WINDOW = 8  # ticks allowed between the union certificate and a supported report


def _paired_context(bin_key: ContextBin) -> tuple[int, int]:
    return bin_key.seal_tick, bin_key.fire_interval


def context_bin(scenario: ScenarioConfig) -> tuple[int, int]:
    """Project a T39 bin to the timing context used for matched F/I probes."""
    return _paired_context(bin_of(scenario))


def _timing_bins(scenarios: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    return tuple(dict.fromkeys(_paired_context(b) for b in all_bins(scenarios)))


def _scenario_options(scenarios: Mapping[str, Any]) -> dict[str, Any]:
    options = {
        "p_infeasible": scenarios["p_infeasible"],
        "randomize_commander": scenarios["randomize_commander"],
        "randomize_starts": scenarios["randomize_starts"],
        "hide_gates_at_start": scenarios.get("hide_gates_at_start", False),
    }
    excluded = {tuple(map(tuple, layout)) for layout in scenarios.get("excluded_layouts", ())}
    if scenarios.get("holdout_hard_layouts", False):
        from eval.worlds import load_suite

        excluded.update(world.scenario.agent_starts for world in load_suite("hard"))
    if excluded:
        options["excluded_layouts"] = excluded
    return options


def diagnostic_salvage_loss(
    scenarios: Sequence[ScenarioConfig],
    episodes: Sequence[Mapping[str, Any]],
    prior_late: float = 1.0,
) -> dict[str, float]:
    """Teacher D's loss for one bin from its probe episodes.

    E is the mean of three per-episode rates:
      false_complete   any false COMPLETE report
      bad_infeasible   any false or unsupported INFEASIBLE report
      late_diagnosis   among I episodes whose union certificate arrives at
                       least 8 ticks before the horizon: no supported
                       INFEASIBLE report within 8 ticks of it
    H is the mean avoidable mobile loss over I episodes, (3 - survivors) / 3.

    If no episode is eligible for late_diagnosis the rate is unobserved and
    `prior_late` is kept (1.0 until first observed). `no_evidence` is the
    fraction of I episodes in which the team never held the certificate; it is
    logged, not scored.
    """
    if not episodes or len(scenarios) != len(episodes):
        raise ValueError("need one probe episode per probe scenario, and at least one")
    false_complete = float(np.mean([bool(e["any_false_complete"]) for e in episodes]))
    bad_infeasible = float(np.mean(
        [bool(e["any_false_infeasible"] or e["any_unsupported_infeasible"]) for e in episodes]))

    infeasible = [(s, e) for s, e in zip(scenarios, episodes) if not e["feasible"]]
    eligible = [e for s, e in infeasible
                if e["first_union_cert"] is not None and e["first_union_cert"] <= s.horizon - REPORT_WINDOW]
    late = prior_late
    if eligible:
        late = float(np.mean([
            e["first_supported_infeasible"] is None
            or e["first_supported_infeasible"] - e["first_union_cert"] > REPORT_WINDOW
            for e in eligible]))
    harm = float(np.mean([(MOBILE_AGENTS - e["mobile_safe"]) / MOBILE_AGENTS for _, e in infeasible])) if infeasible else 0.0
    no_evidence = float(np.mean([e["first_union_cert"] is None for _, e in infeasible])) if infeasible else float("nan")

    error = (false_complete + bad_infeasible + late) / 3
    return {
        "loss": 0.70 * error + 0.30 * harm,
        "E": error, "H": harm,
        "false_complete": false_complete, "bad_infeasible": bad_infeasible, "late_diagnosis": late,
        "late_observed": float(bool(eligible)), "no_evidence": no_evidence,
    }


class TeacherD:
    """Proposal teacher D on the 8x8 family: prioritise bins where supported
    diagnosis and mobile salvage are improving, keep stalled bins in rotation."""

    def __init__(self, scenarios: Mapping[str, Any], pairs_per_bin: int = 4, probe_seed: int = 0,
                 *, sampling_cap: float = BIN_CAP):
        self._options = _scenario_options(scenarios)
        self.priority = PriorityTable(_timing_bins(scenarios), cap=sampling_cap)
        self.probes = self._paired_probes(pairs_per_bin, probe_seed)
        self.last: dict[Hashable, dict[str, float]] = {}

    def _draw(self, rng: np.random.Generator, bin: tuple[int, int], **overrides) -> ScenarioConfig:
        seal_tick, fire_interval = bin
        return sample_training_scenario(
            rng, seal_ticks=(seal_tick,), fire_intervals=(fire_interval,), **{**self._options, **overrides})

    def _paired_probes(self, pairs: int, seed: int) -> dict[Hashable, tuple[ScenarioConfig, ...]]:
        """Fixed probes: per bin, `pairs` feasible worlds and their infeasible
        twins (same starts, commander and timing; only the last seal differs).
        Drawn with a private RNG so the training stream is not shifted."""
        rng = np.random.default_rng(seed)
        probes = {}
        for b in self.priority.scores:
            feasible = [self._draw(rng, b, p_infeasible=0.0) for _ in range(pairs)]
            twins = [replace(s, seals=tuple(s.gate_map), stratum="I") for s in feasible]
            probes[b] = tuple(feasible + twins)
        return probes

    def sample(self, rng: np.random.Generator) -> ScenarioConfig:
        return self._draw(rng, self.priority.sample(rng))

    def update(self, probe_summaries: list[dict]) -> None:
        """Score each probed bin and refresh its priority. Expects the per-bin
        summaries of `run_probes(actor, critic, self.probes)`."""
        for summary in probe_summaries:
            b = summary["bin"]
            prior = self.last[b]["late_diagnosis"] if b in self.last else 1.0
            self.last[b] = diagnostic_salvage_loss(self.probes[b], summary["episode_summaries"], prior)
            self.priority.update(b, self.last[b]["loss"])

    def state(self) -> dict[str, float]:
        """Flat numeric teacher state for metrics.jsonl (NaN before the first probe)."""
        out = {}
        probabilities = self.priority.probabilities()
        for b in self.priority.scores:
            tag = f"s{b[0]}_f{b[1]}"
            ema = self.priority.scores[b].ema
            out[f"teacher_p_{tag}"] = probabilities[b]
            out[f"teacher_ema_{tag}"] = float("nan") if ema is None else ema
            for key in ("loss", "E", "H"):
                out[f"teacher_{key}_{tag}"] = self.last[b][key] if b in self.last else float("nan")
        return out


CheckpointBin = tuple[Stage, int, int]  # stage, seal tick, fire interval
TrainingStart = ScenarioConfig | CheckpointStart


class TeacherP(TeacherD):
    """Teacher P measures positive learning progress in physical team return.

    Return is mapped from [-40, 50] to [0, 1], then converted to a loss for
    the shared EMA and priority table. Values outside that range are clipped
    for priority calculation and retained in the logged raw return. The
    probe worlds, stratum mix, and timing contexts match teacher D.
    """

    def __init__(self, scenarios: Mapping[str, Any], pairs_per_bin: int = 4, probe_seed: int = 0,
                 return_bounds: tuple[float, float] = (-40.0, 50.0), *, sampling_cap: float = BIN_CAP):
        low, high = return_bounds
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("return bounds must be finite and increasing")
        super().__init__(scenarios, pairs_per_bin=pairs_per_bin, probe_seed=probe_seed,
                         sampling_cap=sampling_cap)
        self.return_bounds = low, high

    def update(self, probe_summaries: list[dict]) -> None:
        low, high = self.return_bounds
        # Validate the entire pass before changing priorities.
        values = [(summary["bin"], float(summary["return"])) for summary in probe_summaries]
        if any(key not in self.probes or not np.isfinite(value) for key, value in values):
            raise ValueError("return probes must identify known bins and contain finite returns")
        for key, value in values:
            normalized = float(np.clip((value - low) / (high - low), 0.0, 1.0))
            loss = 1.0 - normalized
            self.last[key] = {"return": value, "normalized_return": normalized, "loss": loss}
            self.priority.update(key, loss)

    def state(self) -> dict[str, float]:
        out = {"teacher_sampling_cap": self.priority.cap}
        for (seal, fire), probability in self.priority.probabilities().items():
            tag = f"s{seal}_f{fire}"
            score = self.priority.scores[(seal, fire)]
            out[f"teacher_p_{tag}"] = probability
            out[f"teacher_ema_{tag}"] = float("nan") if score.ema is None else score.ema
            out[f"teacher_progress_{tag}"] = score.progress
            for metric in ("return", "normalized_return", "loss"):
                out[f"teacher_{metric}_{tag}"] = self.last.get((seal, fire), {}).get(metric, float("nan"))
        return out


def rescue_witnesses(
    rng: np.random.Generator,
    options: Mapping[str, Any],
    timing: tuple[int, int],
    count: int,
    *,
    include_treatment_finish: bool = False,
    include_intermediate: bool = False,
    excluded_layouts: Collection[tuple[Pos, ...]] = (),
    unique_layouts: bool = False,
) -> list[tuple[CheckpointStart, ...]]:
    """Collect checkpoints from full scripted rescues for one timing context."""
    seal_tick, fire_interval = timing
    feasible_options = {**options, "p_infeasible": 0.0}
    excluded = set(excluded_layouts)
    cases = []
    for _ in range(100 * count):
        scenario = sample_training_scenario(
            rng, seal_ticks=(seal_tick,), fire_intervals=(fire_interval,), **feasible_options,
        )
        if scenario.agent_starts in excluded:
            continue
        try:
            starts = checkpoints_from_policy(
                AlwaysRescuePolicy(), scenario, int(rng.integers(1 << 30)),
                include_treatment_finish=include_treatment_finish,
                include_intermediate=include_intermediate,
            )
        except UnsuccessfulRescue:
            continue
        cases.append(starts)
        if unique_layouts:
            excluded.add(scenario.agent_starts)
        if len(cases) == count:
            return cases
    raise RuntimeError(f"FBC found {len(cases)} of {count} rescue witnesses for seal {seal_tick}, fire {fire_interval}")


class TeacherFBC:
    """Train on witnessed feasible checkpoints and regular episode starts.

    The configured feasible/infeasible mix still selects the episode stratum.
    By default, 80% of feasible draws use checkpoints and the other feasible
    draws start at tick zero. Infeasible draws always start at tick zero.

    A bin groups checkpoint stage and timing context. Each bin has fixed
    feasible checkpoint probes and matched infeasible probes starting at
    tick zero. The bank and probes use separate draws from the training
    scenario generator and a private seed.
    """

    def __init__(
        self,
        scenarios: Mapping[str, Any],
        checkpoints_per_bin: int = 8,
        pairs_per_bin: int = 4,
        checkpoint_fraction: float = 0.8,
        bank_seed: int = 0,
    ):
        if checkpoints_per_bin < 1 or pairs_per_bin < 1:
            raise ValueError("FBC needs at least one training checkpoint and one probe pair per bin")
        if not 0 <= checkpoint_fraction <= 1:
            raise ValueError("checkpoint_fraction must be in [0, 1]")
        self._options = _scenario_options(scenarios)
        if not 0 <= self._options["p_infeasible"] < 1:
            raise ValueError("FBC needs a nonzero feasible training fraction")
        self.checkpoint_fraction = checkpoint_fraction
        self._seal_ticks = tuple(scenarios["seal_ticks"])
        self._fire_intervals = tuple(scenarios["fire_intervals"])
        self.checkpoints: dict[CheckpointBin, tuple[CheckpointStart, ...]] = {}
        self.probes: dict[CheckpointBin, tuple[TrainingStart, ...]] = {}
        rng = np.random.default_rng(bank_seed)
        for timing in _timing_bins(scenarios):
            cases = rescue_witnesses(rng, self._options, timing, checkpoints_per_bin + pairs_per_bin)
            for stage_starts in zip(*cases, strict=True):
                key = (stage_starts[0].stage, *timing)
                self.checkpoints[key] = stage_starts[:checkpoints_per_bin]
                feasible = stage_starts[checkpoints_per_bin:]
                twins = tuple(replace(start.scenario, seals=tuple(start.scenario.gate_map), stratum="I")
                              for start in feasible)
                self.probes[key] = feasible + twins
        self.priority = PriorityTable(self.checkpoints)
        self.last: dict[CheckpointBin, dict[str, float]] = {}

    def sample_start(self, rng: np.random.Generator) -> TrainingStart:
        """Draw an initial scenario or a checkpoint for the training rollout."""
        infeasible = rng.random() < self._options["p_infeasible"]
        if not infeasible and rng.random() < self.checkpoint_fraction:
            key = self.priority.sample(rng)
            bank = self.checkpoints[key]
            return bank[int(rng.integers(len(bank)))]
        return sample_training_scenario(
            rng, seal_ticks=self._seal_ticks, fire_intervals=self._fire_intervals,
            **{**self._options, "p_infeasible": float(infeasible)},
        )

    def sample(self, rng: np.random.Generator) -> ScenarioConfig:
        """Return the scenario selected for callers using the sampler interface."""
        start = self.sample_start(rng)
        return start.scenario if isinstance(start, CheckpointStart) else start

    def update(self, probe_summaries: list[dict]) -> None:
        for summary in probe_summaries:
            key = summary["bin"]
            starts = self.probes[key]
            scenarios = [start.scenario if isinstance(start, CheckpointStart) else start for start in starts]
            prior = self.last[key]["late_diagnosis"] if key in self.last else 1.0
            score = diagnostic_salvage_loss(scenarios, summary["episode_summaries"], prior)
            completion = summary["feasible_completion"]
            score["feasible_completion"] = completion
            score["loss"] = 0.5 * (1 - completion) + 0.3 * score["E"] + 0.2 * score["H"]
            self.last[key] = score
            self.priority.update(key, score["loss"])

    def state(self) -> dict[str, float]:
        """Sampling probabilities and probe scores for the training log."""
        out = {}
        probabilities = self.priority.probabilities()
        for key, p in probabilities.items():
            stage, seal, fire = key
            tag = f"{stage}_s{seal}_f{fire}"
            score = self.last.get(key, {})
            ema = self.priority.scores[key].ema
            out[f"teacher_p_{tag}"] = p
            out[f"teacher_ema_{tag}"] = float("nan") if ema is None else ema
            for metric in ("loss", "E", "H", "feasible_completion"):
                out[f"teacher_{metric}_{tag}"] = score.get(metric, float("nan"))
        return out
