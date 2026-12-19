"""Calibration against a small gold set.

v0: rank agreement (Kendall tau) between estimated values and gold accuracy.
Planned (roadmap phase 1): PPI bias correction with confidence intervals.
"""
from __future__ import annotations

from typing import Callable, Sequence

from .utils import kendall_tau

GoldSet = Sequence[tuple[str, str]]  # (input, correct output)


def gold_accuracy(predict: Callable[[str], str], gold_set: GoldSet) -> float:
    if not gold_set:
        raise ValueError("gold_set is empty")
    hits = sum(predict(x) == y for x, y in gold_set)
    return hits / len(gold_set)


def rank_agreement(estimated: dict[str, float], accuracy: dict[str, float],
                   trust_threshold: float = 0.6) -> dict:
    names = sorted(estimated)
    tau = kendall_tau([estimated[n] for n in names], [accuracy[n] for n in names])
    return {
        "gold_accuracy": {n: round(accuracy[n], 4) for n in names},
        "rank_agreement_kendall_tau": round(tau, 3),
        "trust_threshold": trust_threshold,
        "trusted": tau >= trust_threshold,
    }
