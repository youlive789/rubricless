import pytest

from rubricless import INVALID, Candidate, JudgmentRouter, RewardDef, parse_label

RD = RewardDef({"accepted": 1, "override": -1, "escalated": -2})


class StubEstimator:
    name = "stub"

    def __init__(self):
        self.calls = 0

    def predict(self, x, y, ctx, rewards):
        self.calls += 1
        return 0.123


@pytest.fixture
def router():
    return JudgmentRouter(RD, StubEstimator())


def test_constraint_first(router, make_record):
    j = router.judge(make_record(signals={"accepted": True}), INVALID, [], [])
    assert (j.kind, j.reward, j.violation) == ("constraint", RD.failure, "invalid_label")


def test_exact_uses_logged_reward(router, make_record):
    rec = make_record(output="billing", signals={"escalated": True})
    j = router.judge(rec, "billing", [], [])
    assert (j.kind, j.reward) == ("exact", -2)


def test_gold_uses_data_not_assumed_rewards(router, make_record):
    rec = make_record(output="billing", signals={"override": True, "corrected_output": "account"})
    # correct: what the gold output earns per the estimator, not a fixed maximum
    assert router.judge(rec, "account", [], []).reward == 0.123
    # wrong: what the wrong logged output actually earned on this record
    assert router.judge(rec, "other", [], []).reward == RD.score(rec.signals)
    assert router.judge(rec, "other", [], []).kind == "gold"


def test_estimated_only_on_disagreement_without_gold(make_record):
    est = StubEstimator()
    r = JudgmentRouter(RD, est)
    j = r.judge(make_record(output="billing"), "account", [], [])
    assert (j.kind, j.reward, est.calls) == ("estimated", 0.123, 1)


def test_custom_match_fn(make_record):
    r = JudgmentRouter(RD, StubEstimator(), constraints=[],
                       match_fn=lambda a, b: a.lower() == b.lower())
    rec = make_record(output="Billing", signals={"accepted": True})
    assert r.judge(rec, "billing", [], []).kind == "exact"


def test_parse_label():
    labels = ["billing", "account"]
    assert parse_label(" Billing\n", labels) == "billing"
    assert parse_label("I think: account.", labels) == "account"
    assert parse_label("unsure", labels) == INVALID
    assert parse_label("billing or account?", labels) == INVALID  # ambiguous, not a guess
    assert parse_label("<think>billing? no</think>account", labels) == "account"
    assert parse_label("<think>maybe billing", labels) == INVALID  # cut off while thinking
    nested = ["top up", "top up failed", "reverted?"]
    assert parse_label("Label: top up failed.", nested) == "top up failed"
    assert parse_label("Label: reverted?", nested) == "reverted?"


def test_candidate_needs_one_backend():
    with pytest.raises(ValueError):
        Candidate("x")
