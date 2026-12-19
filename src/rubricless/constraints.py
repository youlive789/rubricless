"""Hard constraints: the few rules that must not be learned from data.

A constraint takes (input, output) and returns a violation reason, or None.
"""
from __future__ import annotations

from typing import Callable, Optional

from .candidate import INVALID

HardConstraint = Callable[[str, str], Optional[str]]


def must_be_valid_label(_input: str, output: str) -> Optional[str]:
    return "invalid_label" if output == INVALID else None
