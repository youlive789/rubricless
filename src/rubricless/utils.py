"""Small shared helpers: stable hashing, tokenization, rank correlation."""
from __future__ import annotations

import functools
import hashlib
import json
import re
from math import sqrt
from pathlib import Path
from typing import Any, Sequence


def stable_hash(obj: Any, length: int = 12) -> str:
    """Deterministic short hash of any JSON-serializable object."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha256(raw).hexdigest()[:length]


@functools.lru_cache(maxsize=200_000)  # estimators compare every record with every log
def tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.lower()))


def jaccard(a: frozenset, b: frozenset) -> float:
    both = len(a & b)
    union = len(a) + len(b) - both
    return both / union if union else 0.0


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


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% interval of a share."""
    z, p = 1.96, k / n
    d, c, h = 1 + z * z / n, p + z * z / 2 / n, z * sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return (c - h) / d, (c + h) / d


def read_rows(path: str | Path, *texts: str) -> dict[str, dict]:
    """JSONL file -> {id: row}. Every row needs an `id` and the named string fields."""
    rows: dict[str, dict] = {}
    for i, line in enumerate(Path(path).read_text(encoding="utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key, values = str(row["id"]), [row[t] for t in texts]
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{path}, line {i}: needs a JSON object with id, {', '.join(texts)} ({e!r})") from None
        if not all(isinstance(v, str) for v in values):
            raise ValueError(f"{path}, line {i}: {' and '.join(texts)} must be strings")
        if key in rows:
            raise ValueError(f"{path}, line {i}: id {key!r} appears twice")
        rows[key] = row
    return rows
