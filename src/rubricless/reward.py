"""Reward definition: a few signal weights, versioned by hash. No per-case rules."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .utils import stable_hash


@dataclass(frozen=True)
class RewardDef:
    weights: dict[str, float]
    # Signals a constraint-violating output is assumed to receive.
    failure_signals: dict[str, Any] = field(default_factory=lambda: {"override": True})
    note: str = ""

    @property
    def version(self) -> str:
        return "rw-" + stable_hash([self.weights, self.failure_signals])

    def score(self, signals: dict[str, Any]) -> float:
        """Sum of weights for truthy boolean signals; numeric signals are multiplied.

        No signals at all (status "none") scores weights["none"], default 0. It is not
        success: give it a weight if silent outputs should count against a candidate.
        """
        if not signals:
            return float(self.weights.get("none", 0.0))
        total = 0.0
        for name, weight in self.weights.items():
            value = signals.get(name)
            if isinstance(value, bool):
                total += weight if value else 0.0
            elif isinstance(value, (int, float)):
                total += weight * float(value)
        return total

    @property
    def failure(self) -> float:
        return self.score(self.failure_signals)

    def to_dict(self) -> dict:
        return {"version": self.version, "weights": self.weights,
                "failure_signals": self.failure_signals, "note": self.note}
