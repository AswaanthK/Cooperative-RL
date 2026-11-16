"""T39: context bins for curriculum teachers, plus an occupancy report.

A bin is stratum x seal tick x fire interval x evidence band (proposal Section 7,
adapted to the 8x8 map: no layout families, no A stratum). Bins read
evaluator-only fields (`stratum`, `seal_tick`, the T30 evidence label), so they
belong to the teacher and never enter actor observations.

`bin_of` plugs into `curriculum.probes.build_probe_set`. Teachers keep separate
distributions per stratum, so `stratum` comes first in the key.

Occupancy report for the training config:

    python -m curriculum.bins --config configs/mappo_8x8.yaml --samples 5000
"""
from __future__ import annotations

import argparse
import itertools
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import yaml

from coop_rescue import ScenarioConfig
from coop_rescue.oracle import evidence_distance

STRATA = ("F", "I")
EVIDENCE_BANDS = ("near", "far")
# "near": the team sees both gates at t=0 without moving. Any scouting is "far".
# T30: every hidden-gate start has distance 1, so on the hard config all bins are "far".
EVIDENCE_NEAR_MAX = 0


class ContextBin(NamedTuple):
    stratum: str
    seal_tick: int
    fire_interval: int
    evidence_band: str

    def label(self) -> str:
        return f"{self.stratum}/seal{self.seal_tick}/fire{self.fire_interval}/{self.evidence_band}"


def evidence_band(cfg: ScenarioConfig, near_max: int = EVIDENCE_NEAR_MAX) -> str:
    return "near" if evidence_distance(cfg) <= near_max else "far"


def bin_of(cfg: ScenarioConfig, near_max: int = EVIDENCE_NEAR_MAX) -> ContextBin:
    """The teacher's context bin for one scenario (evaluator-only fields)."""
    return ContextBin(cfg.stratum, int(cfg.seal_tick), int(cfg.fire_interval), evidence_band(cfg, near_max))


def all_bins(scenarios: Mapping[str, Any]) -> tuple[ContextBin, ...]:
    """Every declared bin for a training `scenarios` config block, in a fixed order.

    Declared is not the same as occupied: check `occupancy` before probing,
    because `build_probe_set` fails on bins the sampler never produces.
    """
    p = scenarios.get("p_infeasible", 0.5)
    strata = tuple(s for s, keep in (("F", p < 1), ("I", p > 0)) if keep)
    return tuple(ContextBin(*key) for key in itertools.product(
        strata, sorted(int(t) for t in scenarios["seal_ticks"]),
        sorted(int(f) for f in scenarios["fire_intervals"]), EVIDENCE_BANDS))


def occupancy(
    sample: Callable[[np.random.Generator], ScenarioConfig],
    bins: Iterable[ContextBin],
    samples: int,
    seed: int = 0,
    near_max: int = EVIDENCE_NEAR_MAX,
) -> dict[ContextBin, int]:
    """Count `samples` draws per declared bin. Draws outside `bins` raise, since
    they mean the bin grid does not match the sampler."""
    counts = {b: 0 for b in bins}
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        b = bin_of(sample(rng), near_max)
        if b not in counts:
            raise ValueError(f"sampled bin {b.label()} is not declared")
        counts[b] += 1
    return counts


def constant_axes(counts: Mapping[ContextBin, int]) -> list[str]:
    """Axes that take only one value over the occupied bins (they add no information)."""
    occupied = [b for b, n in counts.items() if n]
    return [axis for axis in ContextBin._fields if len({getattr(b, axis) for b in occupied}) <= 1]


def format_report(counts: Mapping[ContextBin, int]) -> str:
    total = sum(counts.values())
    width = max(len(b.label()) for b in counts)
    lines = [f"{'bin':<{width}}  {'count':>7}  {'share':>6}"]
    for b, n in counts.items():
        lines.append(f"{b.label():<{width}}  {n:>7}  {n / total:>6.1%}")
    by_stratum = Counter()
    for b, n in counts.items():
        by_stratum[b.stratum] += n
    lines.append("strata: " + ", ".join(f"{s} {n / total:.1%}" for s, n in sorted(by_stratum.items())))
    empty = [b.label() for b, n in counts.items() if not n]
    occupied = len(counts) - len(empty)
    lines.append(f"occupied bins: {occupied}/{len(counts)}")
    if empty:
        lines.append("empty bins: " + ", ".join(empty))
    const = constant_axes(counts)
    if const:
        lines.append("constant axes (no information): " + ", ".join(const))
    return "\n".join(lines)


def main(argv=None) -> None:
    from curriculum.samplers import UniformSampler

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "mappo_8x8.yaml"))
    ap.add_argument("--samples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--near-max", type=int, default=EVIDENCE_NEAR_MAX,
                    help="largest evidence distance counted as the near band")
    args = ap.parse_args(argv)
    scenarios = yaml.safe_load(open(args.config, encoding="utf-8"))["scenarios"]
    counts = occupancy(UniformSampler(scenarios).sample, all_bins(scenarios), args.samples, args.seed, args.near_max)
    print(f"{args.samples} draws from {args.config} (seed {args.seed})")
    print(format_report(counts))


if __name__ == "__main__":
    main()
