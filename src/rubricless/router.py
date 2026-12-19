"""JudgmentRouter: decides the reward of one candidate output, in a fixed order.

1. hard constraint violated      -> failure reward          (kind="constraint")
2. output matches logged output  -> logged reward as-is      (kind="exact")
3. a person's correction exists  -> compare with it          (kind="gold")
     matches gold -> estimator's reward for the gold output (what a correct
                     output actually earns in the logs, not an assumed maximum)
     otherwise    -> this record's logged reward (what a wrong output earned here)
4. otherwise                     -> estimator prediction     (kind="estimated")

`match_fn` decides "matches". Default is string equality (classification);
generation tasks will plug in an embedding-similarity match.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .constraints import HardConstraint, must_be_valid_label
from .estimators.base import Estimator
from .reward import RewardDef
from .schema import LogRecord

MatchFn = Callable[[str, str], bool]
KINDS = ("exact", "gold", "estimated", "constraint")


def exact_match(a: str, b: str) -> bool:
    return a == b


@dataclass(frozen=True)
class Judgment:
    record_id: str
    output: str
    reward: float
    kind: str
    violation: Optional[str] = None


class JudgmentRouter:
    def __init__(self, reward_def: RewardDef, estimator: Estimator,
                 constraints: Optional[list[HardConstraint]] = None,
                 match_fn: MatchFn = exact_match):
        self.reward_def = reward_def
        self.estimator = estimator
        self.constraints = constraints if constraints is not None else [must_be_valid_label]
        self.match_fn = match_fn

    def judge(self, record: LogRecord, output: str,
              ctx: Sequence[LogRecord], ctx_rewards: Sequence[float]) -> Judgment:
        rd = self.reward_def
        for constraint in self.constraints:
            violation = constraint(record.input, output)
            if violation:
                return Judgment(record.id, output, rd.failure, "constraint", violation)
        if self.match_fn(output, record.output):
            return Judgment(record.id, output, rd.score(record.signals), "exact")
        if record.gold is not None:
            if self.match_fn(output, record.gold):
                reward = self.estimator.predict(record.input, record.gold, ctx, ctx_rewards)
            else:
                reward = rd.score(record.signals)
            return Judgment(record.id, output, reward, "gold")
        reward = self.estimator.predict(record.input, output, ctx, ctx_rewards)
        return Judgment(record.id, output, reward, "estimated")
