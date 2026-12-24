"""Calibration against a small gold set.

- rank agreement (Kendall tau) between estimated values and gold accuracy
- PPI: the paired delta vs the logged policy, bias-corrected with gold labels
"""
from __future__ import annotations

import random
from statistics import fmean
from typing import Callable, NamedTuple, Optional, Sequence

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


MIN_LABELS_PER_CLASS = 10  # fewer right (or wrong) logged outputs cannot give a usable CI


class LabeledDelta(NamedTuple):
    """One judged record whose correct output is known."""
    estimated: float            # candidate reward (router) - logged reward
    logged: float               # observed reward of the logged output
    logged_ok: bool
    candidate_ok: bool
    fixed: Optional[float] = None  # reward set by a hard constraint, not by correctness


def _ppi_point(unlabeled: Sequence[float], labeled: Sequence[LabeledDelta]
               ) -> Optional[tuple[float, float]]:
    right = [r.logged for r in labeled if r.logged_ok]
    wrong = [r.logged for r in labeled if not r.logged_ok]
    if not right or not wrong:
        return None
    earned = {True: fmean(right), False: fmean(wrong)}  # from the logs, never assumed
    true = [(earned[r.candidate_ok] if r.fixed is None else r.fixed) - earned[r.logged_ok]
            for r in labeled]
    est = [r.estimated for r in labeled]
    mt, me = fmean(true), fmean(est)
    var = sum((e - me) ** 2 for e in est)
    cov = sum((e - me) * (t - mt) for e, t in zip(est, true))
    # Power tuning: how far to trust the estimator. 0 = use the labels only.
    lam = min(1.0, max(0.0, cov / var)) if var > 0 else 0.0
    return mt + lam * (fmean([*unlabeled, *est]) - me), lam


def ppi_delta(unlabeled: Sequence[float], labeled: Sequence[LabeledDelta],
              n_bootstrap: int, rng: random.Random) -> dict:
    """Prediction-powered estimate of the mean delta, with a percentile bootstrap CI.

    Assumes the labeled records are a random draw from the same logs (not the label
    queue, which holds only disagreements), and that reward depends on the output
    only through being right or wrong. The bootstrap redoes every step, so the CI
    includes estimator error and the uncertainty of what right/wrong outputs earn.
    """
    n_ok = sum(r.logged_ok for r in labeled)
    if min(n_ok, len(labeled) - n_ok) < MIN_LABELS_PER_CLASS:
        raise ValueError(f"PPI needs at least {MIN_LABELS_PER_CLASS} labeled records where the logged "
                         f"output is right and {MIN_LABELS_PER_CLASS} where it is wrong; "
                         f"got {n_ok} and {len(labeled) - n_ok}")
    value, lam = _ppi_point(unlabeled, labeled)
    boots = []
    for _ in range(n_bootstrap):
        point = _ppi_point(rng.choices(unlabeled, k=len(unlabeled)) if unlabeled else [],
                           rng.choices(labeled, k=len(labeled)))
        if point is not None:
            boots.append(point[0])
    boots.sort()
    return {"delta": round(value, 4),
            "ci95": [round(boots[int(0.025 * len(boots))], 4),
                     round(boots[int(0.975 * len(boots)) - 1], 4)],
            "lambda": round(lam, 3)}
