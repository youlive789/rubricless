"""Candidates: prompt x model x settings, each with a version hash."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from .clients import LLMClient
from .utils import stable_hash

INVALID = "__invalid__"


def label_instruction(labels: list[str], multiple: bool = False) -> str:
    """Follows every prompt of a label task. Production has to send it too, or it runs another prompt than the one tested."""
    return f"Allowed labels: {', '.join(labels)}\n" + (
        "Reply with every label that applies, separated by commas, and nothing else." if multiple else "Reply with exactly one label.")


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

    @property
    def file_name(self) -> str:
        """Where its answers are kept."""
        return re.sub(r"[^\w.@-]", "-", self.name) + f"-{self.version[:6]}.jsonl"

    def raw_predict(self, text: str, labels: Optional[list[str]] = None, multiple: bool = False) -> str:
        if self.predict_fn is not None:
            return self.predict_fn(text)
        system = self.system_prompt
        if labels:
            system += "\n\n" + label_instruction(labels, multiple)
        return self.client.complete(system, text)


def _said(raw: str) -> str:
    return re.sub(r"<think>.*?(</think>|$)", "", raw, flags=re.S).strip().lower()


def parse_label(raw: str, labels: list[str]) -> str:
    """Map a raw model reply to one of the labels, or INVALID.

    A reply naming several different labels is INVALID: guessing one would turn a
    format error into a plausible wrong answer. <think> blocks are ignored.
    """
    s = _said(raw)
    by_lower = {lab.lower(): lab for lab in labels}
    if s in by_lower:
        return by_lower[s]
    # longest first, so a label contained in a longer one does not match inside it
    alternatives = "|".join(re.escape(l) for l in sorted(by_lower, key=len, reverse=True))
    found = set(re.findall(rf"(?<!\w)(?:{alternatives})(?!\w)", s))
    return by_lower[found.pop()] if len(found) == 1 else INVALID


def parse_labels(raw: str, labels: list[str]) -> str:
    """Several labels, separated by commas or lines or as a JSON list, in the order of `labels`, joined by ", ".

    Anything else in the reply makes it INVALID: "not billing, only account" must not count as both.
    """
    by_lower = {lab.lower(): lab for lab in labels}
    parts = [p if p in by_lower else p.strip(" \t\"'`[].*-") for p in (x.strip() for x in re.split(r"[,;\n]", _said(raw)))]
    found = {by_lower.get(p) for p in parts if p}
    return ", ".join(x for x in labels if x in found) if found and None not in found else INVALID
