import pytest

from rubricless import KNNEstimator, LLMInContextEstimator, LogRecord

CTX = [LogRecord(id=str(i), input=f"q{i}", output="a", policy_version="v", signals={"accepted": True}, signal_status="final",
                 timestamp="2026-01-01T00:00:00") for i in range(4)]
REWARDS = [1.0, -1.0, -2.0, 1.0]


@pytest.mark.parametrize("reply, value", [('{"reward": +1.00}', 1.0), ('```json\n{"reward": -1.5}\n```', -1.5), ('{"reward": 9}', 1.0),
                                          ("I would say good", None)])
def test_reads_the_number_or_says_it_fell_back(reply, value):
    class Client:
        name = "fake"

        def complete(self, system, user):
            assert "reward: +1.00" in user
            return reply

    e = LLMInContextEstimator(Client())
    if value is None:
        with pytest.warns(UserWarning, match="KNN used instead"):
            assert e.predict("q1", "a", CTX, REWARDS) == KNNEstimator().predict("q1", "a", CTX, REWARDS)
        assert e.fell_back == 1
    else:
        assert e.predict("q1", "a", CTX, REWARDS) == value and e.fell_back == 0
