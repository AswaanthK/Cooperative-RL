"""T41: learning-progress priorities over bins (proposal Section 7).

For each bin the teacher keeps an EMA of a loss in [0, 1]:

    ema      <- (1 - 0.30) * ema + 0.30 * loss        (first loss: ema = loss)
    progress  = max(previous ema - new ema, 0)
    priority  = ema * (progress + 0.02)

Bins are then sampled 20% uniformly and 80% in proportion to priority, with
no bin above 25% of the samples. The 0.02 term keeps stalled bins in rotation.

The loss itself is the teacher's business (T42, T43, T45); this module only
turns a sequence of losses into sampling probabilities.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable

import numpy as np


class BinPriority:
    """EMA learning-progress priorities and capped sampling for one stratum."""

    def __init__(
        self,
        bins: Iterable[Hashable],
        ema: float = 0.30,
        floor: float = 0.02,
        uniform: float = 0.20,
        cap: float = 0.25,
    ):
        self.bins = list(bins)
        if not self.bins or len(set(self.bins)) != len(self.bins):
            raise ValueError("bins must be non-empty and distinct")
        if not (0 < ema <= 1 and floor >= 0 and 0 <= uniform <= 1 and 0 < cap <= 1):
            raise ValueError("need 0 < ema <= 1, floor >= 0, 0 <= uniform <= 1 and 0 < cap <= 1")
        self.ema_coef, self.floor, self.uniform, self.cap = ema, floor, uniform, cap
        self.ema: dict[Hashable, float | None] = {b: None for b in self.bins}
        self.progress: dict[Hashable, float] = {b: 0.0 for b in self.bins}

    @property
    def effective_cap(self) -> float:
        """The cap actually applied. A cap below 1/len(bins) cannot be met, so
        with fewer than four bins the 25% cap relaxes to the uniform share and
        sampling is uniform whatever the priorities are."""
        return max(self.cap, 1.0 / len(self.bins))

    def update(self, bin: Hashable, loss: float) -> None:
        """Fold one probe loss for `bin` into its EMA and learning progress."""
        if not 0.0 <= loss <= 1.0:
            raise ValueError(f"loss must be in [0, 1], got {loss}")
        previous = self.ema[bin]
        if previous is None:
            self.ema[bin], self.progress[bin] = float(loss), 0.0
            return
        current = (1 - self.ema_coef) * previous + self.ema_coef * loss
        self.ema[bin], self.progress[bin] = current, max(previous - current, 0.0)

    def priorities(self) -> dict[Hashable, float]:
        """Priority score per bin. Bins never probed take the mean score of the
        probed bins, so they start level with the rest (all 1 before any probe)."""
        seen = {b: e * (self.progress[b] + self.floor) for b, e in self.ema.items() if e is not None}
        default = float(np.mean(list(seen.values()))) if seen else 1.0
        return {b: seen.get(b, default) for b in self.bins}

    def probabilities(self) -> dict[Hashable, float]:
        """Sampling probability per bin: the uniform/priority mix, then the cap.
        Probability above the cap is spread over the uncapped bins in proportion."""
        n = len(self.bins)
        score = np.array(list(self.priorities().values()), dtype=float)
        share = score / score.sum() if score.sum() > 0 else np.full(n, 1.0 / n)
        p = self.uniform / n + (1 - self.uniform) * share

        cap = self.effective_cap
        capped = np.zeros(n, dtype=bool)
        while True:
            over = (p > cap + 1e-12) & ~capped
            if not over.any():
                break
            capped |= over
            p[capped] = cap
            free = ~capped
            if not free.any():
                break
            p[free] *= (1 - cap * capped.sum()) / p[free].sum()
        return dict(zip(self.bins, (p / p.sum()).tolist()))

    def sample(self, rng: np.random.Generator) -> Hashable:
        """Draw one bin with the trainer's RNG (exactly one draw)."""
        p = list(self.probabilities().values())
        return self.bins[int(rng.choice(len(self.bins), p=p))]
