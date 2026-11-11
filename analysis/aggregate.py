"""Aggregate eval.json files across independent training seeds.

  python -m analysis.aggregate runs/seed0 runs/seed1

Each run contributes one value per metric. Missing values are excluded, and
the percentile bootstrap resamples runs to estimate a 95% CI for the mean.
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BOOTSTRAP_SAMPLES = 10_000


@dataclass(frozen=True)
class MetricStats:
    n: int
    mean: float | None = None
    std: float | None = None
    ci95: tuple[float, float] | None = None


def _stats(values: list[float], rng: np.random.Generator, bootstrap_samples: int) -> MetricStats:
    n = len(values)
    if n < 2:
        return MetricStats(n=n, mean=values[0] if values else None)
    data = np.asarray(values, dtype=float)
    resampled_means = rng.choice(data, size=(bootstrap_samples, n)).mean(axis=1)
    lower, upper = np.quantile(resampled_means, [0.025, 0.975])
    return MetricStats(
        n=n,
        mean=float(data.mean()),
        std=float(data.std(ddof=1)),
        ci95=(float(lower), float(upper)),
    )


def _aggregate_metrics(
    rows: Iterable[dict[str, float | None]],
    rng: np.random.Generator,
    bootstrap_samples: int,
) -> dict[str, MetricStats]:
    by_metric: dict[str, list[float]] = {}
    for row in rows:
        for metric, value in row.items():
            values = by_metric.setdefault(metric, [])
            if value is not None and math.isfinite(value):
                values.append(value)
    return {metric: _stats(values, rng, bootstrap_samples) for metric, values in by_metric.items()}


def aggregate_runs(
    run_dirs: Sequence[str | Path], *, bootstrap_samples: int = BOOTSTRAP_SAMPLES, seed: int = 0
) -> dict:
    """Return counts, means, sample standard deviations, and CIs per metric."""
    directories = sorted(Path(path).resolve() for path in run_dirs)
    if len(directories) < 2 or len(set(directories)) != len(directories):
        raise ValueError("provide at least two distinct run directories")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap sample count must be positive")

    overall = []
    by_scenario: dict[str, list[dict]] = {}
    for directory in directories:
        path = directory / "eval.json"
        try:
            with path.open(encoding="utf-8") as stream:
                result = json.load(stream)
            overall.append(result["overall"])
            for scenario, metrics in result["by_scenario"].items():
                by_scenario.setdefault(scenario, []).append(metrics)
        except (ValueError, KeyError, AttributeError, TypeError) as error:
            raise ValueError(f"{path} must contain JSON from eval.run") from error

    rng = np.random.default_rng(seed)
    return {
        "overall": _aggregate_metrics(overall, rng, bootstrap_samples),
        "by_scenario": {
            scenario: _aggregate_metrics(rows, rng, bootstrap_samples)
            for scenario, rows in by_scenario.items()
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Aggregate eval.json metrics across training seeds.")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="Run directories, one per training seed")
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap random seed")
    args = parser.parse_args(argv)
    try:
        result = aggregate_runs(args.run_dirs, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))

    print(f"{'Scenario':<10} {'Metric':<25} {'n':>3} {'Mean ± std':>20} {'Bootstrap 95% CI':>24}")
    groups = [("Overall", result["overall"]), *result["by_scenario"].items()]
    for scenario, metrics in groups:
        for metric, stats in metrics.items():
            mean_std = "—" if stats.mean is None else f"{stats.mean:.4g}"
            if stats.std is not None:
                mean_std += f" ± {stats.std:.4g}"
            interval = "—"
            if stats.ci95 is not None:
                lower, upper = stats.ci95
                interval = f"[{lower:.4g}, {upper:.4g}]"
            print(f"{scenario:<10} {metric:<25} {stats.n:>3} {mean_std:>20} {interval:>24}")


if __name__ == "__main__":
    main()
