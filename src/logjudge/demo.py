"""Synthetic classification scenario — runs without API keys.

Ticket classification (billing / technical / account / other).
- Logs: a deployed model (~75% accurate) plus realistic feedback.
  correct -> 70% accepted, otherwise no signal
  wrong   -> 50% override with a correction, 25% escalated, 25% silent error
- Candidates: simulated models at ~75%, ~86%, ~62% accuracy.
- Reward definition changes from v1 to v2 without refitting the estimator.

The simulated models peek at a hidden truth table; a real system has none.
"""
from __future__ import annotations

import hashlib
import random
from datetime import datetime, timedelta

from .candidate import Candidate
from .schema import LogRecord
from .reward import RewardDef

LABELS = ["billing", "technical", "account", "other"]
WORDS = {
    "billing": ["결제", "환불", "청구서", "카드", "요금", "영수증", "이중결제"],
    "technical": ["오류", "접속", "앱", "버그", "로딩", "크래시", "업데이트"],
    "account": ["비밀번호", "로그인", "계정", "탈퇴", "인증", "이메일변경", "잠금"],
    "other": ["제휴", "채용", "칭찬", "제안", "문의", "이벤트", "주소"],
}
FILLER = ["안녕하세요", "빠른", "확인", "부탁드립니다", "어제부터", "계속", "혹시"]
T0 = datetime(2026, 1, 1)

REWARD_V1 = RewardDef({"accepted": 1, "override": -1, "escalated": -2}, note="v1: base")
REWARD_V2 = RewardDef({"accepted": 0.5, "override": -1, "escalated": -3},
                      note="v2: escalation costs more")


class Scenario:
    def __init__(self, n_logs: int = 1500, n_gold: int = 120, seed: int = 1):
        self.truth: dict[str, str] = {}
        self.logs = self._make_logs(n_logs, seed)
        rng = random.Random(seed + 6)
        self.gold_set = []
        for _ in range(n_gold):
            y = rng.choice(LABELS)
            self.gold_set.append((self._text(rng, y), y))
        self.candidates = [
            Candidate("v1-baseline", predict_fn=self.model("v1", 0.75)),
            Candidate("v2-fewshot", predict_fn=self.model("v2", 0.86)),
            Candidate("v3-cheap", predict_fn=self.model("v3", 0.62)),
        ]

    def _text(self, rng: random.Random, label: str) -> str:
        other = rng.choice([l for l in LABELS if l != label])
        words = rng.sample(WORDS[label], 3) + [rng.choice(WORDS[other])] + rng.sample(FILLER, 2)
        rng.shuffle(words)
        text = " ".join(words) + f" #{rng.randint(0, 10**6)}"
        self.truth[text] = label
        return text

    def model(self, name: str, acc: float):
        truth = self.truth

        def fn(text: str) -> str:
            r = random.Random(int(hashlib.md5((name + text).encode()).hexdigest(), 16))
            y = truth[text]
            return y if r.random() < acc else r.choice([l for l in LABELS if l != y])

        fn.__name__ = f"sim_{name}_{acc}"
        return fn

    def _make_logs(self, n: int, seed: int) -> list[LogRecord]:
        rng = random.Random(seed)
        prod = self.model("prod-v0", 0.75)
        logs = []
        for i in range(n):
            y = rng.choice(LABELS)
            x = self._text(rng, y)
            out = prod(x)
            if out == y:
                sig = {"accepted": True} if rng.random() < 0.7 else {}
            else:
                u = rng.random()
                if u < 0.5:
                    sig = {"override": True, "corrected_output": y}
                elif u < 0.75:
                    sig = {"escalated": True}
                else:
                    sig = {}  # silent error
            logs.append(LogRecord(
                id=f"log-{i}", input=x, output=out, policy_version="prod-v0",
                signals=sig, signal_status="final" if sig else "none",
                timestamp=T0 + timedelta(minutes=i), selection_reason="default-route",
            ))
        return logs


def run_demo(registry=None, print_fn=print) -> list[dict]:
    from .estimators import KNNEstimator
    from .evaluator import Evaluator, format_report

    sc = Scenario()
    ev = Evaluator(LABELS, estimator=KNNEstimator(k=15), registry=registry)
    manifests = []
    for rw in (REWARD_V1, REWARD_V2):
        m = ev.run(sc.candidates, sc.logs, rw, n_sample=400, seed=0, gold_set=sc.gold_set)
        if print_fn:
            print_fn(format_report(m) + "\n")
        manifests.append(m)
    return manifests
