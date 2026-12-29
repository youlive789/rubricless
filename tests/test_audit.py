import random

import pytest

from rubricless import LogRecord
from rubricless.audit import (ConfidenceSequence, DisagreementAudit, cost_matrix,
                              label_from_signals)


def test_confidence_sequence_holds_when_looking_after_every_value():
    # The interval must contain the mean at every step in at least 1 - alpha of streams.
    rng = random.Random(0)
    misses = 0
    for _ in range(300):
        cs = ConfidenceSequence(alpha=0.05)
        for _ in range(400):
            lo, hi = cs.update(1.0 if rng.random() < 0.3 else 0.0)
            if not lo <= 0.3 <= hi:
                misses += 1
                break
    assert misses <= 0.05 * 300


def test_confidence_sequence_shrinks():
    cs = ConfidenceSequence()
    rng = random.Random(1)
    widths = []
    for i in range(2000):
        lo, hi = cs.update(rng.random())
        if i in (99, 1999):
            widths.append(hi - lo)
    assert widths[1] < widths[0] / 2


def test_agreements_need_no_label_and_identical_models_are_safe_without_labels():
    audit = DisagreementAudit(epsilon=0.05)
    for _ in range(2000):
        audit.observe("a", "a")             # no label passed: must not be asked for one
    assert audit.verdict == "safe" and audit.verdict_tier == 0
    assert audit.labels == {}


def test_disagreement_without_label_is_an_error():
    with pytest.raises(ValueError):
        DisagreementAudit(epsilon=0.02).observe("a", "b")


def test_clearly_worse_candidate_is_a_regression():
    rng = random.Random(2)
    audit = DisagreementAudit(epsilon=0.02)
    for _ in range(5000):
        truth = "x"
        prod = truth if rng.random() < 0.9 else "y"
        cand = truth if rng.random() < 0.7 else "y"
        audit.observe(cand, prod, label=truth if cand != prod else None)
        if audit.verdict:
            break
    assert audit.verdict == "regression"


def test_equal_candidates_are_rarely_called_regression():
    rng = random.Random(3)
    wrong = 0
    for _ in range(100):
        audit = DisagreementAudit(epsilon=0.02)
        for _ in range(3000):
            prod = "x" if rng.random() < 0.85 else "y"
            cand = "x" if rng.random() < 0.85 else "y"
            audit.observe(cand, prod, label="x" if cand != prod else None)
            if audit.verdict:
                break
        wrong += audit.verdict == "regression"
    assert wrong <= 5


def test_cost_matrix_weights_mistakes():
    cost = cost_matrix({("delivery", "refund"): 2.0})
    assert cost("refund", "refund") == 0
    assert cost("delivery", "refund") == 2.0
    assert cost("other", "refund") == 1.0
    audit = DisagreementAudit(epsilon=0.1, cost=cost, bound=2.0)
    audit.observe("delivery", "refund", label="refund", source="correction")
    assert audit.labels == {"correction": 1}
    with pytest.raises(ValueError):
        DisagreementAudit(epsilon=0.1, cost=cost, bound=1.0).observe(
            "delivery", "refund", label="refund")


def _rec(**kw):
    base = dict(id="r", input="q", output="billing", policy_version="p",
                signals={}, signal_status="none", timestamp="2026-12-01T00:00:00")
    base.update(kw)
    return LogRecord(**base)


def test_label_from_signals():
    corrected = _rec(signals={"override": True, "corrected_output": "account"},
                     signal_status="final")
    accepted = _rec(signals={"accepted": True}, signal_status="final")
    assert label_from_signals(corrected) == ("account", "correction")
    assert label_from_signals(accepted) is None
    assert label_from_signals(accepted, use_accepted=True) == ("billing", "accepted")
    assert label_from_signals(_rec()) is None
