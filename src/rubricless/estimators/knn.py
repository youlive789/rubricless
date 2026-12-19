"""Offline baseline: weighted mean reward of similar inputs where the reward of `y` is known.

A neighbour tells us what `y` earns when it logged `y` itself, or when a person
corrected it to something other than `y` (then `y` is wrong there and earned what
the wrong logged output earned). Without the second case, wrong outputs only
find neighbours where they were right and get optimistic rewards.
"""
from __future__ import annotations

import statistics
from typing import Sequence

from ..schema import LogRecord
from ..utils import jaccard, tokens


class KNNEstimator:
    def __init__(self, k: int = 15):
        self.k = k
        self.name = f"knn-v2-k{k}"

    def predict(self, x: str, y: str,
                ctx: Sequence[LogRecord], rewards: Sequence[float]) -> float:
        if not rewards:
            raise ValueError("KNNEstimator needs at least one context record")
        tx = tokens(x)
        # Nearest inputs first, then keep those that say something about `y`.
        # Filtering first would reach far-away inputs where `y` happened to be right.
        # ponytail: full scan per call, O(n_sample * n_logs); index tokens if logs get large
        near = sorted(((jaccard(tx, tokens(r.input)), r, rw) for r, rw in zip(ctx, rewards)),
                      key=lambda t: t[0], reverse=True)[: self.k]
        same = [(s, rw) for s, r, rw in near
                if r.output == y or (r.gold is not None and r.gold != y)]
        if same:
            wsum = sum(s for s, _ in same)
            if wsum > 0:
                return sum(s * rw for s, rw in same) / wsum
            return statistics.mean(rw for _, rw in same)
        return statistics.mean(rewards)
