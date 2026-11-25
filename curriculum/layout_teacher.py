"""Teacher D over (kit/patient placement x seal timing) bins.

On the hard 8x8 config, plain Teacher D has only two bins (seal tick 12 or 16).
With so few bins the 25% cap relaxes to 1/n = 50%, which forces uniform sampling,
so D cannot express a preference. Adding the training placements as a bin axis
gives the proposal's intended structure: several layout families x event times,
a 25% cap, and the diagnostic/salvage loss L = 0.7 E + 0.3 H (Section 7).

Opt-in only: select with `sampler: teacher_d_layouts` and give
`scenarios.placements`. The physical reward, observations and timing
certificate are unchanged; only which training worlds are drawn adapts.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from coop_rescue import ScenarioConfig, sample_training_scenario

from .priority import BIN_CAP, PriorityTable
from .teachers import TeacherD, _scenario_options

LayoutBin = tuple[int, int, int]  # seal tick, fire interval, placement index


class TeacherDLayouts(TeacherD):
    """Teacher D whose bins also select the (kit, patient) placement."""

    def __init__(self, scenarios: Mapping[str, Any], pairs_per_bin: int = 2, probe_seed: int = 0,
                 *, sampling_cap: float = BIN_CAP):
        placements = scenarios.get("placements") or ()
        if len(placements) < 2:
            raise ValueError("teacher_d_layouts needs at least two scenarios.placements")
        self._placements = tuple((tuple(kit), tuple(patient)) for kit, patient in placements)
        self._options = _scenario_options(scenarios)
        bins = [(int(s), int(f), i) for s in scenarios["seal_ticks"] for f in scenarios["fire_intervals"]
                for i in range(len(self._placements))]
        self.priority = PriorityTable(bins, cap=sampling_cap)
        self.probes = self._paired_probes(pairs_per_bin, probe_seed)
        self.last = {}

    def _draw(self, rng: np.random.Generator, bin: LayoutBin, **overrides) -> ScenarioConfig:
        seal_tick, fire_interval, index = bin
        return sample_training_scenario(
            rng, seal_ticks=(seal_tick,), fire_intervals=(fire_interval,),
            placements=(self._placements[index],), **{**self._options, **overrides})

    def state(self) -> dict[str, float]:
        out = {}
        probabilities = self.priority.probabilities()
        for b in self.priority.scores:
            tag = f"s{b[0]}_f{b[1]}_p{b[2]}"
            ema = self.priority.scores[b].ema
            out[f"teacher_p_{tag}"] = probabilities[b]
            out[f"teacher_ema_{tag}"] = float("nan") if ema is None else ema
            for key in ("loss", "E", "H"):
                out[f"teacher_{key}_{tag}"] = self.last[b][key] if b in self.last else float("nan")
        return out


__all__ = ["TeacherDLayouts", "replace"]
