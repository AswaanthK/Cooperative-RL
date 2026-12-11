"""Verify the packaged checkpoints and regenerate the publication tables."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

from analysis import final_comparison, publication_report, rescue_confirmation, rescue_followup
from analysis.aggregate import BOOTSTRAP_SAMPLES
from analysis.curriculum_pilot import trajectory_counts
from eval.trajectory import read_episodes, replay_episode
from eval.worlds import load_suite
from scripts.comparison import REPO, assignments, digest
from scripts.rescue_confirmation import SEEDS, TRAIN_CONDITION
from scripts.rescue_followup import ORIGINAL_SEEDS, PILOT_CONDITIONS, PILOT_SEEDS

ARTIFACTS = REPO / "artifacts" / "paper"
STUDIES = ("publication-study", "t49-t50", "rescue-followup", "rescue-confirmation")
GUARDED = ("shared_nominal_local", "shared_varied_local", "shared_varied_blueprint")


def extract_evidence(archive: Path, destination: Path) -> None:
    """Extract regular files into an isolated output directory."""
    with tarfile.open(archive, "r:gz") as payload:
        for item in payload:
            relative = PurePosixPath(item.name)
            target = destination.joinpath(*relative.parts)
            if (relative.is_absolute() or ".." in relative.parts or "\\" in item.name
                    or not target.resolve().is_relative_to(destination.resolve())):
                raise ValueError(f"{archive.name}: unexpected archive entry {item.name}")
            if item.isdir():
                continue
            if not item.isfile():
                raise ValueError(f"{archive.name}: expected a regular file at {item.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with payload.extractfile(item) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def verify_hashes() -> set[str]:
    checksums = ARTIFACTS / "SHA256SUMS"
    actual = {p.relative_to(ARTIFACTS).as_posix() for p in ARTIFACTS.rglob("*") if p.is_file() and p != checksums}
    declared = {}
    for line in checksums.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        declared[name] = expected
    if actual != declared.keys():
        raise ValueError("the files in artifacts/paper differ from SHA256SUMS")
    for name, expected in declared.items():
        if digest(ARTIFACTS / name) != expected:
            raise ValueError(f"artifact hash differs for {name}")
    return actual


def study_checkpoint_targets(roots: dict[str, Path]) -> dict[str, Path]:
    publication = roots["publication-study"]
    manifest = publication_report._read_json(publication / "manifest.json")
    targets = {}
    for phase, condition, seed in publication_report.expected_jobs(manifest):
        if seed is None:
            continue
        slot = f"{phase}/{condition}_s{seed}"
        run_dir = "runs/policy" if condition in ("uniform", "teacher_p") else "demonstration"
        targets[f"publication-study/{slot}/checkpoint.pt"] = publication / "jobs" / slot / run_dir / "checkpoint.pt"

    comparison = roots["t49-t50"]
    plan = final_comparison.read_json(comparison / "comparison-plan.json")
    for condition, seed in assignments(plan):
        slot = f"{condition}_s{seed}"
        targets[f"t49-t50/{slot}/checkpoint.pt"] = comparison / "runs" / slot / "checkpoint.pt"

    for study, conditions, seeds in (("rescue-followup", PILOT_CONDITIONS, PILOT_SEEDS),
                                     ("rescue-confirmation", (TRAIN_CONDITION,), SEEDS)):
        for condition in conditions:
            for seed in seeds:
                slot = f"{condition}_s{seed}"
                targets[f"{study}/{slot}/checkpoint.pt"] = roots[study] / "training" / slot / "checkpoint.pt"
    return targets


def unpack_studies(destination: Path) -> tuple[dict[str, Path], int]:
    files = verify_hashes()
    roots = {study: destination / study for study in STUDIES}
    for study, root in roots.items():
        root.mkdir(parents=True, exist_ok=False)
        extract_evidence(ARTIFACTS / "evidence" / f"{study}.tar.gz", root)
    targets = study_checkpoint_targets(roots)
    expected = {f"checkpoints/{name}" for name in targets} | {f"evidence/{study}.tar.gz" for study in STUDIES}
    if files != expected:
        raise ValueError("the artifact package differs from the evaluated study slots")
    for name, target in targets.items():
        copy(ARTIFACTS / "checkpoints" / name, target)

    publication = roots["publication-study"]
    original = roots["rescue-followup"] / "original"
    copy(publication / "manifest.json", original / "manifest.json")
    for seed in ORIGINAL_SEEDS:
        slot = Path("jobs/confirmation") / f"faster_scout_imitation_s{seed}"
        for filename in ("receipt.json", "result.json", "demonstration/checkpoint.pt"):
            copy(publication / slot / filename, original / slot / filename)

    archived = roots["rescue-confirmation"] / "archived"
    for relative in ("training/shared_varied_local_s302/checkpoint.pt", "scores/shared_varied_local_guarded_s302.json.gz"):
        copy(roots["rescue-followup"] / relative, archived / relative)
    return roots, len(targets)


def write_report(study: str, name: str, data: dict, table: str, destination: Path) -> None:
    expected = REPO / "docs" / study / f"{name}.md"
    if expected.read_text(encoding="utf-8").rstrip() != table.rstrip():
        raise ValueError(f"regenerated table differs from {expected.relative_to(REPO)}")
    out = destination / study
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.md").write_text(table, encoding="utf-8", newline="\n")
    (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8", newline="\n")


def verify_replays(roots: dict[str, Path]) -> int:
    paths = list(roots["publication-study"].rglob("replay-examples.jsonl"))
    paths.extend((roots["rescue-followup"] / "replays").glob("*.jsonl"))
    paths.extend((roots["rescue-confirmation"] / "diagnosis").glob("*.jsonl"))
    count = 0
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for rows in read_episodes(stream):
                replay_episode(rows)
                count += 1
    worlds = load_suite(final_comparison.WORLD_SUITE)
    for run in sorted((roots["t49-t50"] / "runs").iterdir()):
        counts = trajectory_counts(run / "final.jsonl", final_comparison.read_json(run / "eval.json"), worlds=worlds)
        count += sum(group["episodes"] for group in counts.values())
    return count


def verify(destination: Path, *, figures: bool, replays: bool) -> None:
    roots, checkpoint_count = unpack_studies(destination / "studies")
    reports = destination / "reports"
    publication = publication_report.build_report(roots["publication-study"], final_checkpoints_only=True)
    write_report("publication-study", "publication-results", publication, publication_report.markdown(publication), reports)
    if figures:
        publication_report.plot_figures(publication, reports / "publication-study")

    root = roots["t49-t50"]
    comparison = final_comparison.build_report(root / "comparison-plan.json", root / "runs", samples=BOOTSTRAP_SAMPLES, seed=0)
    write_report("t49-t50", "comparison-results", comparison, final_comparison.markdown(comparison), reports)

    root = roots["rescue-followup"]
    followup = rescue_followup.build_report(root, root / "original", GUARDED)
    write_report("rescue-followup", "results", followup, rescue_followup.markdown(followup), reports)

    root = roots["rescue-confirmation"]
    confirmation = rescue_confirmation.build_report(root)
    audit = confirmation["diagnosis"]
    checkpoint = root / "archived" / "training" / "shared_varied_local_s302" / "checkpoint.pt"
    if digest(checkpoint) != audit["checkpoint_sha256"]:
        raise ValueError("lower-kit replay diagnosis differs from its archived actor")
    write_report("rescue-confirmation", "results", confirmation, rescue_confirmation.markdown(confirmation), reports)
    print(f"Verified {checkpoint_count} final checkpoints and regenerated four sets of results")
    if replays:
        print(f"Verified {verify_replays(roots):,} recorded trajectories")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new output directory for extracted evidence and reports")
    parser.add_argument("--figures", action="store_true", help="regenerate the held-out comparison figures with Matplotlib")
    parser.add_argument("--replay", action="store_true", help="verify each recorded trajectory")
    args = parser.parse_args(argv)
    if args.replay and os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0 to replay recorded trajectories")
    try:
        if args.out is None:
            with tempfile.TemporaryDirectory(prefix="cooprl-paper-") as temporary:
                verify(Path(temporary), figures=args.figures, replays=args.replay)
        else:
            args.out.mkdir(parents=True, exist_ok=False)
            verify(args.out, figures=args.figures, replays=args.replay)
    except (OSError, KeyError, ValueError, tarfile.TarError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
