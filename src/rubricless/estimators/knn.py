"""Offline baseline: weighted mean reward of the nearest inputs that logged the same output.

Known bias: differences between right and wrong outputs come out too small. Do not
patch it here with rules tuned on one dataset (v2 counted neighbours corrected to
another label as evidence against `y`; with 77 labels that marked right answers
wrong). PPI in calibration.py corrects it with gold labels.
"""
from __future__ import annotations

import statistics
from typing import Sequence

from ..schema import LogRecord
from ..utils import jaccard, tokens


class KNNEstimator:
    def __init__(self, k: int = 15):
        self.k = k
        self.name = f"knn-v3-k{k}"

    def predict(self, x: str, y: str,
                ctx: Sequence[LogRecord], rewards: Sequence[float]) -> float:
        if not rewards:
            raise ValueError("KNNEstimator needs at least one context record")
        tx = tokens(x)
        # Nearest inputs first, then keep those that logged `y`.
        # Filtering first would reach far-away inputs where `y` happened to be right.
        # ponytail: full scan per call, O(n_sample * n_logs); index tokens if logs get large
        near = sorted(((jaccard(tx, tokens(r.input)), r, rw) for r, rw in zip(ctx, rewards)),
                      key=lambda t: t[0], reverse=True)[: self.k]
        same = [(s, rw) for s, r, rw in near if r.output == y]
        if same:
            wsum = sum(s for s, _ in same)
            if wsum > 0:
                return sum(s * rw for s, rw in same) / wsum
            return statistics.mean(rw for _, rw in same)
        return statistics.mean(rewards)
