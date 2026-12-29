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
    logged_cost: float = 1.0       # how bad the mistake is; read only when the output is wrong
    candidate_cost: float = 1.0


def _ppi_point(unlabeled: Sequence[float], labeled: Sequence[LabeledDelta]
               ) -> Optional[tuple[float, float]]:
    right = [r.logged for r in labeled if r.logged_ok]
    wrong = [r.logged for r in labeled if not r.logged_ok]
    mean_cost = fmean([r.logged_cost for r in labeled if not r.logged_ok] or [0.0])
    if not right or not mean_cost:
        return None
    top = fmean(right)                          # from the logs, never assumed
    per_cost = (top - fmean(wrong)) / mean_cost  # what a mistake of cost 1 loses

    def earned(ok: bool, cost: float) -> float:
        return top if ok else top - per_cost * cost

    true = [(earned(r.candidate_ok, r.candidate_cost) if r.fixed is None else r.fixed)
            - earned(r.logged_ok, r.logged_cost) for r in labeled]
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
    only through being right or wrong, or, with costs, that a mistake loses reward in
    proportion to its cost. The bootstrap redoes every step, so the CI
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


MIN_OVERLAP = 0.9


class ServedDelta(NamedTuple):
    """One judged record of a log where several policies were mixed with known probabilities."""
    guess: float     # estimator's reward for the candidate's output
    logged: float    # observed reward of the logged output
    weight: float    # 1 / propensity when the candidate gives the logged output, else 0
    fixed: bool = False  # reward set by a hard constraint: nothing to correct


def dr_delta(rows: Sequence[ServedDelta], n_bootstrap: int, rng: random.Random) -> dict:
    """Doubly robust delta vs the logged mix: the estimator's bias cancels, without any gold label.

    Holds only if the propensities are right and every output of the candidate had a chance to be
    logged. The mean weight shows the second: it is 1 on average with full support, and roughly the
    supported share of the candidate's outputs otherwise.
    """
    diffs = [r.guess + r.weight * (r.logged - r.guess) - r.logged for r in rows]
    boots = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n_bootstrap))
    weights = [r.weight for r in rows if not r.fixed] or [0.0]
    squares = sum(w * w for w in weights)
    return {"delta": round(fmean(diffs), 4),
            "ci95": [round(boots[int(0.025 * n_bootstrap)], 4), round(boots[int(0.975 * n_bootstrap) - 1], 4)],
            "overlap": round(fmean(weights), 3),
            "effective_n": round(sum(weights) ** 2 / squares, 1) if squares else 0.0}


def decide(ppi: Optional[dict], dr: Optional[dict] = None) -> Optional[str]:
    """Release decision from a corrected delta only: PPI, or DR when the logs could show the candidate's outputs."""
    if ppi is None and (dr is None or dr["overlap"] < MIN_OVERLAP):
        return None
    lo, hi = (ppi or dr)["ci95"]
    return "pass" if lo > 0 else "fail" if hi < 0 else "undecided"
