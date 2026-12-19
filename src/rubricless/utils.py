"""Small shared helpers: stable hashing, tokenization, rank correlation."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Sequence


def stable_hash(obj: Any, length: int = 12) -> str:
    """Deterministic short hash of any JSON-serializable object."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha256(raw).hexdigest()[:length]


def tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def kendall_tau(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Kendall tau-a. Returns nan for fewer than two items."""
    n = len(xs)
    total, pairs = 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            a = (xs[i] > xs[j]) - (xs[i] < xs[j])
            b = (ys[i] > ys[j]) - (ys[i] < ys[j])
            total += a * b
            pairs += 1
    return total / pairs if pairs else float("nan")
