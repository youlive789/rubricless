import json
import random
import warnings
from datetime import datetime, timedelta

import pytest

from rubricless.agent import AgentSpec
from rubricless.cli import main
from rubricless.drift import drift, format_result
from rubricless.schema import LogRecord

SPEC = AgentSpec(agent="router", description="d", output=["a", "b", "c"])
T0 = datetime(2026, 1, 1)


def logs(n=1500, good=0.8, shares=(6, 3, 1), pending=0.0, version="v1", start=0):
    rng = random.Random(f"{good}{shares}{start}")
    return [LogRecord(id=f"{start + i}", input="secret", output=rng.choices("abc", shares)[0], policy_version=version,
                      timestamp=T0 + timedelta(minutes=10 * (start + i)),
                      **({"signals": {}, "signal_status": "pending"} if rng.random() < pending else
                         {"signals": {"accepted": True} if rng.random() < good else {"escalated": True}, "signal_status": "final"}))
            for i in range(n)]


def test_says_what_moved_and_stays_quiet_otherwise():
    since = T0 + timedelta(minutes=15000)
    same = drift(SPEC, logs() + logs(700, start=1500), since)
    assert not any(r["changed"] for r in same["results"].values()) and "no change shown" in format_result(same)
    bad = drift(SPEC, logs() + logs(700, good=0.6, shares=(3, 3, 4), start=1500, version="v2", pending=0.3), since)
    assert {k: r["changed"] for k, r in bad["results"].items()} == {
        "feedback score": "down", "corrected or dropped": "up", "label a": "down", "label b": None, "label c": "up", "unreadable outputs": None}
    text = format_result(bad)
    assert "new policy_version in this time: v2" in text and "still pending" in text and "secret" not in json.dumps(bad)
    assert bad["run_id"] != same["run_id"]


def test_free_text_watches_feedback_only():
    m = drift(AgentSpec(agent="a", description="d", output="text"), logs())
    assert list(m["results"]) == ["feedback score", "corrected or dropped"] and m["n"]["after"] == 7 * 144 + 1  # the last seven days


def test_a_jump_of_corrections_shows_though_most_people_say_nothing():
    """96% -> 81% right, 45% of right answers accepted, 70% of wrong ones corrected: the score alone hardly moves."""
    def quiet(n, right, start):
        rng = random.Random(start)
        out = []
        for i in range(start, start + n):
            ok = rng.random() < right
            s = {"accepted": True} if ok and rng.random() < 0.45 else {"override": True, "corrected_output": "b"} if not ok and rng.random() < 0.7 else {}
            out.append(LogRecord(id=str(i), input="q", output="a", policy_version="v", signals=s, signal_status="final" if s else "none",
                                 timestamp=T0 + timedelta(minutes=24 * i)))
        return out

    m = drift(SPEC, quiet(1680, 0.96, 0) + quiet(240, 0.81, 1680), T0 + timedelta(minutes=24 * 1680))
    assert [k for k, r in m["results"].items() if r["changed"]] == ["corrected or dropped"]


def test_command(tmp_path, capsys):
    (tmp_path / "a.yaml").write_text("agent: r\ndescription: d\noutput: [a, b, c]\n", encoding="utf-8")
    (tmp_path / "logs.jsonl").write_text("\n".join(r.model_dump_json() for r in logs(pending=0.1) + logs(900, good=0.4, start=1500, version="v2") + logs(5, start=2400, version="v3")), encoding="utf-8")
    args = ["drift", str(tmp_path / "a.yaml"), str(tmp_path / "logs.jsonl"), "--runs-dir", str(tmp_path / "runs"), "--check"]
    assert main([*args, "--since", "2026-01-11"]) == 1 and "CHANGED: feedback score went down" in capsys.readouterr().out
    with warnings.catch_warnings():  # other commands on the same file read other parts of it; that is no change of the logs
        warnings.simplefilter("error")
        assert main(["ab", *args[1:-1], "v1", "v2"]) == 0
        assert main([*args, "--since", "2026-01-11"]) == 1
    with pytest.raises(SystemExit):
        main([*args, "--since", "2027-01-01"])
