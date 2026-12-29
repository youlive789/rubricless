import random
from datetime import datetime, timedelta

import pytest

from rubricless import LogRecord
from rubricless.ab import compare_served, format_result, outcome
from rubricless.agent import AgentSpec
from rubricless.cli import main

SPEC = AgentSpec(agent="replies", description="d", output="text", gate={"max_worse": 0.05})
T0 = datetime(2026, 1, 1)


def rec(i, version="old", signals=None, status=None, **kw):
    signals = signals or {}
    return LogRecord(id=str(i), input="secret", output="hello there", policy_version=version, signals=signals,
                     signal_status=status or ("final" if signals else "none"), timestamp=T0 + timedelta(minutes=i), **kw)


def served(n, keep_old, keep_new, seed=0, pick=None, **kw):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        new = pick(i, rng) if pick else rng.random() < 0.5
        out.append(rec(i, "new" if new else "old", {"accepted": True} if rng.random() < (keep_new if new else keep_old) else {"discarded": True}, **kw))
    return out


def decision(logs, **kw):
    return compare_served(SPEC, logs, "old", "new", **kw)["results"]["difference"]


def test_outcome_scores():
    assert outcome(rec(0, signals={"accepted": True})) == ("kept", 1.0)
    assert outcome(rec(0, signals={"accepted": True, "edit_distance": 0.25})) == ("edited", 0.75)
    assert outcome(rec(0, signals={"edit_distance": 0})) == ("kept", 1.0)
    what, score = outcome(rec(0, signals={"override": True, "corrected_output": "hello here"}))
    assert what == "edited" and 0.9 < score < 1
    assert outcome(rec(0, signals={"override": True, "corrected_output": "hello here"}), labels=True) == ("dropped", 0.0)
    assert outcome(rec(0, signals={"accepted": True, "discarded": True})) == ("dropped", 0.0)
    assert outcome(rec(0)) == ("no feedback", 0.0)  # silence is not success


def test_verdicts():
    assert decision(served(1500, 0.5, 0.7))["decision"] == "better"
    assert decision(served(1500, 0.7, 0.5))["decision"] == "worse"
    few = decision(served(200, 0.5, 0.55))
    assert few["decision"] == "undecided" and few["ci95"][0] < 0 < few["ci95"][1]


def test_equal_versions_are_rarely_told_apart():
    wrong = sum(decision(served(400, 0.6, 0.6, seed=s))["decision"] in ("better", "worse") for s in range(100))
    assert wrong <= 5


def test_no_verdict_without_random_assignment():
    one_after_the_other = served(1000, 0.4, 0.8, pick=lambda i, rng: i >= 500)
    d = decision(one_after_the_other)
    assert d["decision"] is None and not d["assignment_ok"]
    m = compare_served(SPEC, one_after_the_other, "old", "new")
    assert "NO VERDICT" in format_result(m)
    fifth = served(1500, 0.5, 0.8, pick=lambda i, rng: rng.random() < 0.2)
    assert decision(fifth)["decision"] is None                  # not half of the traffic, as assumed
    assert decision(fifth, share=0.2)["decision"] == "better"   # the real share was given
    logged = [r.model_copy(update={"propensity": 0.2 if r.policy_version == "new" else 0.8}) for r in fifth]
    assert decision(logged)["decision"] == "better"             # or it was logged


def test_people_assigned_to_one_version_count_once():
    logs = [r.model_copy(update={"actor_id": f"p{int(r.id) % 40}"}) for r in
            served(800, 0.5, 0.5, pick=lambda i, rng: i % 40 < 20)]
    m = compare_served(SPEC, logs, "old", "new")
    assert m["unit"] == "actor" and m["n_units"] == 40
    mixed = [r.model_copy(update={"actor_id": f"p{int(r.id) % 40}"}) for r in served(800, 0.5, 0.5)]
    assert compare_served(SPEC, mixed, "old", "new")["unit"] == "record"


def test_cli_and_warnings(tmp_path, capsys):
    logs = served(1500, 0.5, 0.8)
    logs += [rec(5000 + i, "new", status="pending") for i in range(300)]
    path = tmp_path / "logs.jsonl"
    path.write_text("\n".join(r.model_dump_json() for r in logs), encoding="utf-8")
    agent = tmp_path / "a.yaml"
    agent.write_text("agent: replies\ndescription: d\noutput: text\n", encoding="utf-8")
    args = ["ab", str(agent), str(path), "old", "new", "--runs-dir", str(tmp_path / "runs"), "--check"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "new is better" in out and "still pending" in out and "secret" not in out
    assert "secret" not in next((tmp_path / "runs").glob("run-*.json")).read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        main([*args[:4], "typo", *args[5:]])
    assert "policy_version 'typo'" in capsys.readouterr().err
