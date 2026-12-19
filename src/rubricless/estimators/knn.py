"""Offline baseline: weighted mean reward of similar inputs that got the same output."""
from __future__ import annotations

import statistics
from typing import Sequence

from ..schema import LogRecord
from ..utils import jaccard, tokens


class KNNEstimator:
    def __init__(self, k: int = 15):
        self.k = k
        self.name = f"knn-v1-k{k}"

    def predict(self, x: str, y: str,
                ctx: Sequence[LogRecord], rewards: Sequence[float]) -> float:
        if not rewards:
            raise ValueError("KNNEstimator needs at least one context record")
        tx = tokens(x)
        same = sorted(
            ((jaccard(tx, tokens(r.input)), rw) for r, rw in zip(ctx, rewards) if r.output == y),
            key=lambda t: t[0], reverse=True,
        )[: self.k]
        if same:
            wsum = sum(s for s, _ in same)
            if wsum > 0:
                return sum(s * rw for s, rw in same) / wsum
            return statistics.mean(rw for _, rw in same)
        return statistics.mean(rewards)
