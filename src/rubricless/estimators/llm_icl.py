"""API approximation of PFN-OPE: logged examples in context, predict the new reward.

Not a trained model — verify it with the calibration layer before trusting it.
"""
from __future__ import annotations

import re
import warnings
from typing import Optional, Sequence

from ..clients import LLMClient
from ..schema import LogRecord
from ..utils import jaccard, stable_hash, tokens
from .knn import KNNEstimator

SYSTEM = (
    "You estimate outcomes from logged data. You will see past cases: an input, "
    "the output a system produced, and the observed reward from real usage. "
    "Infer what the reward values (not any written rubric) imply, then predict "
    "the reward a NEW output would have received for a NEW input. "
    'Reply with JSON only: {"reward": <number>}'
)


class LLMInContextEstimator:
    def __init__(self, client: LLMClient, k: int = 12,
                 fallback: Optional[KNNEstimator] = None):
        self.client = client
        self.k = k
        self.fallback = fallback or KNNEstimator()
        self.fell_back = 0  # predictions that came from the fallback; many of them means this is not an LLM result
        self.name = f"llm-icl-v2:{client.name}:k{k}:{stable_hash(SYSTEM)}"

    def build_prompt(self, x: str, y: str,
                     ctx: Sequence[LogRecord], rewards: Sequence[float]) -> str:
        tx = tokens(x)
        scored = sorted(
            ((jaccard(tx, tokens(r.input)), r, rw) for r, rw in zip(ctx, rewards)),
            key=lambda t: t[0], reverse=True,
        )
        same = [t for t in scored if t[1].output == y][: self.k // 2]
        rest = [t for t in scored if t[1].output != y][: self.k - len(same)]
        lines = [f"- input: {r.input}\n  output: {r.output}\n  reward: {rw:+.2f}"
                 for _, r, rw in same + rest]
        return (
            f"Reward range observed: [{min(rewards):+.2f}, {max(rewards):+.2f}]\n\n"
            "Past cases:\n" + "\n".join(lines) +
            f"\n\nNEW input: {x}\nNEW output: {y}\nPredicted reward?"
        )

    def predict(self, x: str, y: str,
                ctx: Sequence[LogRecord], rewards: Sequence[float]) -> float:
        try:
            raw = self.client.complete(SYSTEM, self.build_prompt(x, y, ctx, rewards))
            # not json.loads: models copy the "+1.00" of the past cases, which is not JSON
            value = float(re.search(r'"reward"\s*:\s*"?([+-]?\d+(?:\.\d+)?)', raw).group(1))
            return max(min(rewards), min(max(rewards), value))
        except Exception as e:
            self.fell_back += 1
            warnings.warn(f"{self.client.name}: no usable reward, KNN used instead (count in fell_back): {type(e).__name__}", stacklevel=2)
            return self.fallback.predict(x, y, ctx, rewards)
