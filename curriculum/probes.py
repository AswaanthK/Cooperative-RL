"""T40: fixed probe episodes per context bin, for curriculum teachers.

A teacher needs a comparable reading of the student in every bin, however
rarely that bin is currently trained on. The probe set is drawn once and then
replayed unchanged: same scenarios, same environment seeds and same action
noise, so a change between two probes comes from the student, not the draw.

Probing never updates the student and leaves the trainer's torch RNG stream
where it found it. The joint steps it consumes are returned so the trainer can
charge them to the training budget.

Bins are opaque here: any hashable key works, so T39's context bins plug in
through `bin_of` without changes to this module.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

import numpy as np
import torch

from coop_rescue import ScenarioConfig
from mappo.rollout import collect, summarize

if TYPE_CHECKING:
    from .checkpoints import CheckpointStart

ProbeSet = dict[Hashable, tuple[ScenarioConfig, ...]]


@dataclass(frozen=True)
class ProbeResult:
    """One probe pass: a summary per bin (in probe-set order) and its cost."""

    summaries: list[dict]  # pass to Sampler.update()
    joint_steps: int  # add to the trainer's joint-step count


def build_probe_set(
    sample: Callable[[np.random.Generator], ScenarioConfig],
    bin_of: Callable[[ScenarioConfig], Hashable],
    bins: Iterable[Hashable],
    per_bin: int,
    seed: int = 0,
    max_draws: int = 10_000,
) -> ProbeSet:
    """Draw `per_bin` scenarios for every bin by rejection from `sample`.

    `sample` is usually `UniformSampler(...).sample`. The draw uses its own
    RNG, so building a probe set does not shift the training scenario stream.
    """
    if per_bin < 1:
        raise ValueError("per_bin must be at least 1")
    found: dict[Hashable, list[ScenarioConfig]] = {b: [] for b in bins}
    if not found:
        raise ValueError("at least one bin is required")
    rng = np.random.default_rng(seed)
    missing = len(found)
    for _ in range(max_draws):
        scenario = sample(rng)
        bucket = found.get(bin_of(scenario))
        if bucket is None or len(bucket) == per_bin:
            continue
        bucket.append(scenario)
        if len(bucket) == per_bin:
            missing -= 1
            if not missing:
                return {b: tuple(v) for b, v in found.items()}
    short = {b: len(v) for b, v in found.items() if len(v) < per_bin}
    raise RuntimeError(f"{max_draws} draws left bins short of {per_bin} probe scenarios: {short}")


def run_probes(
    actor,
    critic,
    probes: Mapping[Hashable, Sequence[ScenarioConfig | CheckpointStart]],
    seed: int = 0,
    greedy: bool = False,
    context_rng: bool = False,
) -> ProbeResult:
    """Run fixed probes from their supplied scenarios or checkpoints.

    Each summary holds `bin`, `episodes`, `joint_steps`, the `summarize()`
    metrics for that bin's episodes, and the raw `episode_summaries` for
    teachers whose score needs per-episode fields. Metrics that do not apply to a bin (for
    example `feasible_completion` in an all-I bin) are NaN. Actions are sampled
    as in training unless `greedy` is set.
    """
    if not probes:
        raise ValueError("the probe set is empty")
    empty = [b for b, scenarios in probes.items() if not scenarios]
    if empty:
        raise ValueError(f"bins without probe scenarios: {empty}")

    if context_rng:
        # Adding a new stage must not change action noise in retained stages.
        results = []
        for key, scenarios in probes.items():
            context_seed = int.from_bytes(sha256(f"{seed}:{key!r}".encode()).digest()[:4], "little")
            results.append(run_probes(actor, critic, {key: scenarios}, seed=context_seed, greedy=greedy))
        return ProbeResult([summary for result in results for summary in result.summaries],
                           sum(result.joint_steps for result in results))

    flat = [scenario for scenarios in probes.values() for scenario in scenarios]
    trainer_rng = torch.get_rng_state()
    torch.manual_seed(seed)
    try:
        batch = collect(actor, critic, flat, seed=seed, greedy=greedy)
    finally:
        torch.set_rng_state(trainer_rng)

    summaries, start = [], 0
    for b, scenarios in probes.items():
        stop = start + len(scenarios)
        progress = batch.milestones[start:stop] if batch.milestones is not None else []
        counts = {name: sum(episode[name] for episode in progress) for name in progress[0]} if progress else {}
        summaries.append({
            "bin": b,
            "episodes": len(scenarios),
            "joint_steps": int(batch.valid[:, start:stop].sum().item()),
            **summarize(batch.summaries[start:stop]),
            "episode_summaries": batch.summaries[start:stop],  # evaluator-only, in probe order
            "milestones": counts,
        })
        start = stop
    return ProbeResult(summaries, int(batch.valid.sum().item()))
