"""Plot every numeric metric in one or more runs' metrics.jsonl files.

  python -m pip install matplotlib
  python -m analysis.plot_curves runs/seed0 runs/seed1 --output-dir runs/plots

Seed traces use logged joint steps. The mean and one sample standard
deviation use linear interpolation within the common range of the seed traces.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import quote

import numpy as np

STEP_FIELDS = {"iter", "joint_steps"}


def _read_metrics(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                step = row["joint_steps"]
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{path}:{number} needs a JSON object with joint_steps") from error
            if type(step) is not int or step < 0:
                raise ValueError(f"{path}:{number} joint_steps must be a nonnegative integer")
            # The trainer appends to the log when a run name is reused.
            if rows and step <= rows[-1]["joint_steps"]:
                rows.clear()
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no metrics")

    steps = np.asarray([row["joint_steps"] for row in rows])
    names = {
        key for row in rows for key, value in row.items()
        if key not in STEP_FIELDS and (value is None or type(value) in (int, float))
    }
    curves = {}
    for name in names:
        values = [row.get(name) for row in rows]
        series = np.asarray(
            [value if type(value) in (int, float) else np.nan for value in values], dtype=float
        )
        series[~np.isfinite(series)] = np.nan
        curves[name] = series
    return steps, curves


def _mean_band(
    series: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if len(series) < 2:
        return None
    start = max(steps[0] for steps, _ in series)
    end = min(steps[-1] for steps, _ in series)
    if start > end:
        return None

    grid = np.unique(np.concatenate([steps for steps, _ in series]))
    grid = grid[(grid >= start) & (grid <= end)]
    aligned = np.stack([np.interp(grid, steps, values) for steps, values in series])
    return grid, aligned.mean(axis=0), aligned.std(axis=0, ddof=1)


def plot_curves(run_dirs: Sequence[str | Path], output_dir: str | Path) -> list[Path]:
    """Write one headless PNG per metric and return the paths."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    directories = [Path(path).resolve() for path in run_dirs]
    if not directories or len(set(directories)) != len(directories):
        raise ValueError("provide one or more distinct run directories")
    runs = {directory: _read_metrics(directory / "metrics.jsonl") for directory in directories}
    metric_names = sorted({name for _, curves in runs.values() for name in curves})
    if not metric_names:
        raise ValueError("run logs have no numeric metrics")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for metric in metric_names:
        figure = Figure(figsize=(8, 4.5), layout="constrained")
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        seed_series = []
        for run, (steps, curves) in runs.items():
            if metric not in curves:
                continue
            values = curves[metric]
            finite = np.isfinite(values)
            if finite.any():
                marker = "." if finite.sum() <= 30 else None
                ax.plot(steps, values, label=run.name, alpha=0.65, marker=marker)
                seed_series.append((steps[finite], values[finite]))

        band = _mean_band(seed_series)
        if band is not None:
            steps, mean, std = band
            if len(steps) == 1:
                ax.errorbar(steps, mean, yerr=std, color="#20252b", fmt="o", label="Mean ± 1 std")
            else:
                ax.plot(steps, mean, color="#20252b", linewidth=2, label="Mean")
                ax.fill_between(steps, mean - std, mean + std, color="#20252b", alpha=0.15, label="±1 std")
        if seed_series:
            ax.legend(frameon=False)
        else:
            ax.text(0.5, 0.5, "No finite values logged", ha="center", va="center", transform=ax.transAxes)
        ax.set(xlabel="Joint steps", ylabel=metric.replace("_", " "))
        ax.grid(alpha=0.2)

        path = output / f"{quote(metric, safe='')}.png"
        figure.savefig(path, dpi=150)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot per-seed learning curves from metrics.jsonl.")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="Run directories, one per training seed")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/plots"), help="PNG output directory")
    args = parser.parse_args(argv)
    try:
        paths = plot_curves(args.run_dirs, args.output_dir)
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            parser.error("plotting requires Matplotlib. Install it with python -m pip install matplotlib")
        raise
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(paths)} PNGs to {args.output_dir}")


if __name__ == "__main__":
    main()
