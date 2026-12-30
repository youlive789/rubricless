"""Log schema v1 — the public data contract.

Any service that writes records in this shape can be evaluated by rubricless.
See docs/design.md ("데이터 계약") for the meaning of each field and signal.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.1"  # 1.1: optional propensity

SignalStatus = Literal["final", "pending", "none"]
"""
final   : feedback has arrived and is settled (signals is non-empty)
pending : feedback may still arrive (e.g. downstream outcome not known yet)
none    : settled, and no feedback was left (signals is empty).
          "none" is NOT success — it may be a silent error.
"""

# Signal names with a defined meaning. Services may add their own keys.
KNOWN_SIGNALS = {
    "accepted": "output used as-is",
    "override": "a person changed the output; see corrected_output",
    "corrected_output": "the output after a person's correction (acts as gold)",
    "escalated": "handed to a senior person or another team",
    "regenerated": "user asked for a new output",
    "discarded": "output thrown away",
    "edit_distance": "0 to 1: share of the output that was changed before sending; 0 = sent as it was",
    "outcome": "downstream result (task completed, reopened, ...)",
    "dwell": "seconds spent looking at the output",
}


class LogRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    input: str
    output: str
    policy_version: str
    signals: dict[str, Any] = Field(default_factory=dict)
    signal_status: SignalStatus
    timestamp: datetime
    selection_reason: Optional[str] = None
    actor_id: Optional[str] = None
    ui_version: Optional[str] = None
    # Probability that the logging policy produced this output. Needed for
    # confounding correction; a single deterministic policy has no overlap.
    propensity: Optional[float] = Field(default=None, gt=0, le=1)
    confidence: Optional[float] = None
    trace: Optional[list[dict[str, Any]]] = None

    @model_validator(mode="after")
    def _status_matches_signals(self) -> "LogRecord":
        if self.signal_status == "none" and self.signals:
            raise ValueError("signal_status='none' requires empty signals")
        if self.signal_status == "final" and not self.signals:
            raise ValueError("signal_status='final' requires at least one signal; "
                             "use 'none' when no feedback was left")
        if self.signals.get("override") and "corrected_output" not in self.signals:
            raise ValueError("override=True requires corrected_output")
        return self

    @property
    def gold(self) -> Optional[str]:
        """A person's corrected output — treated as ground truth."""
        return self.signals.get("corrected_output")


def json_schema() -> dict:
    schema = LogRecord.model_json_schema()
    schema["$comment"] = f"rubricless log schema v{SCHEMA_VERSION}"
    return schema
