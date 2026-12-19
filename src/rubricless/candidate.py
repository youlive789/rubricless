"""Candidates: prompt x model x settings, each with a version hash."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from .clients import LLMClient
from .utils import stable_hash

INVALID = "__invalid__"


@dataclass
class Candidate:
    name: str
    system_prompt: str = ""
    client: Optional[LLMClient] = None
    predict_fn: Optional[Callable[[str], str]] = None  # for tests and simulations

    def __post_init__(self):
        if (self.client is None) == (self.predict_fn is None):
            raise ValueError("Candidate needs exactly one of client or predict_fn")

    @property
    def version(self) -> str:
        return stable_hash({
            "name": self.name,
            "prompt": self.system_prompt,
            "client": getattr(self.client, "name", None),
            "fn": getattr(self.predict_fn, "__name__", None),
        })

    def raw_predict(self, text: str, labels: Optional[list[str]] = None) -> str:
        if self.predict_fn is not None:
            return self.predict_fn(text)
        system = self.system_prompt
        if labels:
            system += f"\n\nAllowed labels: {', '.join(labels)}\nReply with exactly one label."
        return self.client.complete(system, text)


def parse_label(raw: str, labels: list[str]) -> str:
    """Map a raw model reply to one of the labels, or INVALID."""
    s = raw.strip().lower()
    for lab in labels:
        if s == lab.lower():
            return lab
    for lab in labels:
        if re.search(rf"\b{re.escape(lab.lower())}\b", s):
            return lab
    return INVALID
