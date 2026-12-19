"""Estimator plugin contract.

Every estimator predicts the reward a candidate output `y` would have received
for input `x`, given logged records and their rewards as context. It is never
refitted when candidates or the reward definition change: a new reward
definition only changes `rewards`.
"""
from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from ..schema import LogRecord


@runtime_checkable
class Estimator(Protocol):
    name: str  # include a version; it goes into the run manifest

    def predict(self, x: str, y: str,
                ctx: Sequence[LogRecord], rewards: Sequence[float]) -> float: ...
