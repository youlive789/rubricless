"""Disagreement audit: label only where the candidate and production disagree.

For tasks with a fixed set of outputs (classification, extraction to a label), if the
loss depends only on the output and the correct label, two models that give the same
output on an input have the same loss there, whatever the label. So

    delta = E[loss(candidate) - loss(production)] = E[disagree * loss difference],

and records where the outputs agree contribute 0 without a label. This module streams
records, asks for a correct label only on disagreements, and keeps anytime-valid
confidence sequences for the disagreement rate and for delta. It issues one of

- "safe":       delta < epsilon (the candidate is not worse by epsilon or more)
- "regression": delta > 0       (the candidate is worse)

and the verdict stays valid even if you look after every record and stop at the first
verdict. Method: DISCERN, "Pay Only for Disagreement" (arXiv 2609.17560); confidence
sequence: predictable plug-in empirical Bernstein (Waudby-Smith & Ramdas, 2024).

Assumptions: records arrive i.i.d. (a random order of logs is fine); labels on
disagreements are correct; the cost depends only on (output, label). Several
candidates audited at once need a split delta (e.g. delta / n_candidates).

Separate from the router/estimator engine: no estimator is involved here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

from .schema import LogRecord

UNSURE = "__unsure__"  # a person could not tell what is right
CostFn = Callable[[str, str], float]   # (output, correct label) -> cost, 0 when right


def zero_one(output: str, label: str) -> float:
    return 0.0 if output == label else 1.0


def cost_matrix(costs: Mapping[tuple[str, str], float], default: float = 1.0) -> CostFn:
    """Cost of predicting `output` when `label` is correct. Right answers cost 0.

    `costs` lists exceptions, e.g. {("delivery", "refund"): 2.0}: sending a refund
    request to delivery costs twice a usual mistake.
    """
    def fn(output: str, label: str) -> float:
        if output == label:
            return 0.0
        return float(costs.get((output, label), default))
    return fn


class ConfidenceSequence:
    """Anytime-valid two-sided confidence sequence for the mean of values in [0, 1].

    Predictable plug-in empirical Bernstein (Waudby-Smith & Ramdas 2024, Thm 2).
    The returned interval is the running intersection, so it only shrinks.
    """

    def __init__(self, alpha: float = 0.05, c: float = 0.5):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha, self.c = alpha, c
        self.t = 0
        self._sum_x = 0.0          # for the plug-in mean
        self._sum_sq = 0.0         # sum (x_i - mu_hat_i)^2
        self._mu_prev = 0.5        # mu_hat_{t-1}
        self._var_prev = 0.25      # sigma_hat^2_{t-1}
        self._sum_l = 0.0
        self._sum_lx = 0.0
        self._sum_vpsi = 0.0
        self.lo, self.hi = 0.0, 1.0

    def update(self, x: float) -> tuple[float, float]:
        if not -1e-12 <= x <= 1 + 1e-12:
            raise ValueError(f"value {x} outside [0, 1]")
        self.t += 1
        t = self.t
        log_term = math.log(2 / self.alpha)
        lam = min(math.sqrt(2 * log_term / (self._var_prev * t * math.log(1 + t))), self.c)
        v = 4 * (x - self._mu_prev) ** 2
        psi = (-math.log(1 - lam) - lam) / 4
        self._sum_l += lam
        self._sum_lx += lam * x
        self._sum_vpsi += v * psi
        center = self._sum_lx / self._sum_l
        width = (log_term + self._sum_vpsi) / self._sum_l
        self.lo, self.hi = max(self.lo, center - width), min(self.hi, center + width)
        # plug-in estimates for the next step
        self._sum_x += x
        mu = (0.5 + self._sum_x) / (t + 1)
        self._sum_sq += (x - mu) ** 2
        self._mu_prev = mu
        self._var_prev = (0.25 + self._sum_sq) / (t + 1)
        return self.lo, self.hi


@dataclass
class AuditStep:
    disagree: bool
    verdict: Optional[str]


@dataclass
class DisagreementAudit:
    """Stream (candidate output, production output[, label]) and get a verdict.

    epsilon: tolerated increase in mean cost (with 0/1 cost: error rate, e.g. 0.02).
    delta:   error probability per confidence sequence (two-sided), as in the paper.
    bound:   largest cost difference |cost(c) - cost(p)|; 1 for 0/1 cost.
    """
    epsilon: float
    delta: float = 0.05
    cost: CostFn = zero_one
    bound: float = 1.0
    n: int = 0
    disagreements: int = 0
    labels: dict = field(default_factory=dict)        # source -> count
    verdict: Optional[str] = None
    verdict_at: Optional[int] = None
    verdict_tier: Optional[int] = None

    def __post_init__(self):
        if self.epsilon <= 0 or self.bound <= 0:
            raise ValueError("epsilon and bound must be positive")
        self._rho = ConfidenceSequence(self.delta)
        self._delta_cs = ConfidenceSequence(self.delta)

    @staticmethod
    def needs_label(candidate_output: str, production_output: str) -> bool:
        return candidate_output != production_output

    def observe(self, candidate_output: str, production_output: str,
                label: Optional[str] = None, source: str = "human") -> AuditStep:
        """Add one record. `label` is required only when the outputs disagree.

        UNSURE counts as no difference: leaving the record out would drop disagreements only
        and distort the rate. It is counted apart, because many of them can hide a difference.
        """
        disagree = self.needs_label(candidate_output, production_output)
        if disagree:
            if label is None:
                raise ValueError("outputs disagree: a correct label is needed")
            if label == UNSURE:
                z, source = 0.0, UNSURE
            else:
                z = self.cost(candidate_output, label) - self.cost(production_output, label)
            if abs(z) > self.bound + 1e-9:
                raise ValueError(f"cost difference {z} exceeds bound {self.bound}")
            self.disagreements += 1
            self.labels[source] = self.labels.get(source, 0) + 1
        else:
            z = 0.0
        self.n += 1
        self._rho.update(1.0 if disagree else 0.0)
        self._delta_cs.update((z + self.bound) / (2 * self.bound))
        if self.verdict is None:
            self._decide()
        return AuditStep(disagree, self.verdict)

    def _decide(self) -> None:
        lo, hi = self.delta_interval()
        if self.bound * self._rho.hi < self.epsilon:
            self.verdict, self.verdict_tier = "safe", 0
        elif hi < self.epsilon:
            self.verdict, self.verdict_tier = "safe", 1
        elif lo > 0:
            self.verdict, self.verdict_tier = "regression", 1
        if self.verdict:
            self.verdict_at = self.n

    def delta_interval(self) -> tuple[float, float]:
        b = self.bound
        return 2 * b * self._delta_cs.lo - b, 2 * b * self._delta_cs.hi - b

    def rho_interval(self) -> tuple[float, float]:
        return self._rho.lo, self._rho.hi

    def report(self) -> dict:
        lo, hi = self.delta_interval()
        rlo, rhi = self.rho_interval()
        return {
            "verdict": self.verdict, "verdict_at": self.verdict_at,
            "verdict_tier": self.verdict_tier,
            "n": self.n, "disagreements": self.disagreements,
            "labels": dict(self.labels),
            "delta_cs": [round(lo, 4), round(hi, 4)],
            "disagreement_rate_cs": [round(rlo, 4), round(rhi, 4)],
            "config": {"epsilon": self.epsilon, "delta": self.delta, "bound": self.bound,
                       "cost": getattr(self.cost, "__name__", "custom")},
        }


def label_from_signals(record: LogRecord, use_accepted: bool = False
                       ) -> Optional[tuple[str, str]]:
    """A correct label the logs already hold, as (label, source), or None.

    A person's correction is the label. `accepted` is used only when asked: a person
    who accepts without checking turns a wrong output into a "label", and the audit
    then blames candidates that were right (docs/experiments/disagreement-audit-replay.md).
    """
    if record.signal_status != "final":
        return None
    corrected = record.signals.get("corrected_output")
    if record.signals.get("override") and corrected is not None:
        return str(corrected), "correction"
    if use_accepted and record.signals.get("accepted"):
        return record.output, "accepted"
    return None
