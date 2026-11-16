"""T41: learning-progress priorities over context bins (proposal Section 7).

For each bin the teacher feeds a loss L in [0, 1] after every probe pass (teacher D:
L = 0.7 E + 0.3 H; FBC: L = 0.5 (1 - F-completion) + 0.3 E + 0.2 H). This module
only turns those losses into sampling probabilities:

    ema'      = (1 - alpha) * ema + alpha * L          alpha = 0.30
    progress  = max(0, ema - ema')                      positive learning progress
    priority  = ema' * (progress + 0.02)

Choices the proposal leaves open, made explicit here:
* A bin's first loss initializes its EMA directly and records zero progress, so the
  first visit is not mistaken for learning.
* Unvisited bins score as if their EMA were 1.0 (the proposal initializes missing
  rates at 1.0): priority 1.0 * 0.02, the same for every unvisited bin, so they
  start uniform and stay in rotation.
* A missing loss (None or NaN: no eligible probe) leaves the bin unchanged.
* The 25% cap is applied to the sampling probabilities by water-filling: capped
  bins are pinned at the cap and the excess is spread over the rest in proportion
  to their uncapped mass. With fewer than 4 bins the cap rises to 1/n.

Probabilities are computed per stratum: call `probabilities` / `sample` with the
bins of one stratum. Strata quotas (e.g. 50/50 F/I) belong to the teacher.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

EMA_ALPHA = 0.30
PROGRESS_FLOOR = 0.02
UNIFORM_FRACTION = 0.20
BIN_CAP = 0.25
UNVISITED_EMA = 1.0


@dataclass
class BinScore:
    ema: float | None = None  # None until the first observed loss
    progress: float = 0.0
    visits: int = 0

    def priority(self) -> float:
        ema = UNVISITED_EMA if self.ema is None else self.ema
        return ema * (self.progress + PROGRESS_FLOOR)


class PriorityTable:
    """Per-bin EMA, learning progress and priority, with capped mixture sampling."""

    def __init__(self, bins: Iterable[Hashable], alpha: float = EMA_ALPHA,
                 uniform_fraction: float = UNIFORM_FRACTION, cap: float = BIN_CAP):
        self.scores: dict[Hashable, BinScore] = {b: BinScore() for b in bins}
        if not self.scores:
            raise ValueError("at least one bin is required")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not 0 <= uniform_fraction <= 1:
            raise ValueError("uniform_fraction must be in [0, 1]")
        if not 0 < cap <= 1:
            raise ValueError("cap must be in (0, 1]")
        self.alpha, self.uniform_fraction, self.cap = alpha, uniform_fraction, cap

    def update(self, bin_key: Hashable, loss: float | None) -> None:
        """Fold one probe loss into a bin. None/NaN keeps the prior estimate."""
        if loss is None or math.isnan(loss):
            return
        if not 0 <= loss <= 1:
            raise ValueError(f"loss must be in [0, 1], got {loss}")
        s = self.scores[bin_key]
        if s.ema is None:
            s.ema, s.progress = float(loss), 0.0
        else:
            new = (1 - self.alpha) * s.ema + self.alpha * float(loss)
            s.ema, s.progress = new, max(0.0, s.ema - new)
        s.visits += 1

    def update_many(self, losses: Mapping[Hashable, float | None]) -> None:
        for b, loss in losses.items():
            self.update(b, loss)

    def priorities(self, bins: Sequence[Hashable] | None = None) -> dict[Hashable, float]:
        keys = list(self.scores) if bins is None else list(bins)
        return {b: self.scores[b].priority() for b in keys}

    def probabilities(self, bins: Sequence[Hashable] | None = None) -> dict[Hashable, float]:
        """Mixture of uniform and priority-proportional draws, capped per bin."""
        keys = list(self.scores) if bins is None else list(bins)
        if not keys:
            raise ValueError("no bins to sample from")
        pri = np.array([self.scores[b].priority() for b in keys], dtype=float)
        n = len(keys)
        prop = pri / pri.sum() if pri.sum() > 0 else np.full(n, 1 / n)
        p = self.uniform_fraction / n + (1 - self.uniform_fraction) * prop
        return dict(zip(keys, cap_probabilities(p, max(self.cap, 1 / n))))

    def sample(self, rng: np.random.Generator, bins: Sequence[Hashable] | None = None) -> Hashable:
        probs = self.probabilities(bins)
        keys = list(probs)
        return keys[int(rng.choice(len(keys), p=np.fromiter(probs.values(), float)))]


def cap_probabilities(p: np.ndarray, cap: float) -> np.ndarray:
    """Clip a distribution at `cap`, redistributing the excess proportionally
    over the uncapped entries until none exceeds the cap (needs cap * n >= 1)."""
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    if cap * len(p) < 1 - 1e-12:
        raise ValueError(f"cap {cap} cannot hold {len(p)} bins")
    base = p.copy()
    capped = np.zeros(len(p), dtype=bool)
    while True:
        over = (p > cap + 1e-12) & ~capped
        if not over.any():
            return p
        capped |= over
        free = 1 - cap * capped.sum()  # mass left for the uncapped bins
        mass = base[~capped].sum()
        p = np.full(len(p), cap)
        if mass > 0:
            p[~capped] = base[~capped] / mass * free
        else:
            p[~capped] = free / (~capped).sum()
