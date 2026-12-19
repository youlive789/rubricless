import pytest
from pydantic import ValidationError

from rubricless import json_schema


def test_valid_records(make_record):
    assert make_record(signals={"accepted": True}).signal_status == "final"
    assert make_record().signal_status == "none"
    assert make_record(status="pending").signal_status == "pending"


def test_none_status_rejects_signals(make_record):
    with pytest.raises(ValidationError):
        make_record(signals={"accepted": True}, status="none")


def test_final_status_requires_signals(make_record):
    with pytest.raises(ValidationError):
        make_record(status="final")


def test_override_requires_correction(make_record):
    with pytest.raises(ValidationError):
        make_record(signals={"override": True})


def test_gold_property(make_record):
    rec = make_record(signals={"override": True, "corrected_output": "account"})
    assert rec.gold == "account"
    assert make_record(signals={"accepted": True}).gold is None


def test_propensity_is_a_probability(make_record):
    assert make_record(propensity=0.2).propensity == 0.2
    for bad in (0, 1.5):
        with pytest.raises(ValidationError):
            make_record(propensity=bad)


def test_unknown_field_rejected(make_record):
    with pytest.raises(ValidationError):
        make_record(extra_field=1)


def test_json_schema_has_contract_fields():
    props = json_schema()["properties"]
    for name in ("id", "input", "output", "policy_version", "signals",
                 "signal_status", "timestamp", "selection_reason", "propensity"):
        assert name in props
