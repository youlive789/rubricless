import json
import random
import warnings
from datetime import datetime, timedelta

import pytest

from rubricless import Candidate, Evaluator, JSONLSource, KNNEstimator, LogRecord, LogSource, RewardDef, RunRegistry, open_source

RD = RewardDef({"accepted": 1, "override": -1})
CAND = [Candidate("c", predict_fn=lambda x: "a")]


def write(path, records):
    path.write_text("".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8")
    return JSONLSource(path)


def test_jsonl_source_adapts_reads_and_fetches(tmp_path):
    path = tmp_path / "raw.jsonl"
    path.write_text("\n".join(json.dumps({"no": i, "q": f"q{i}", "a": "x", "t": "2026-01-01T00:00:00"}) for i in range(3)), encoding="utf-8")

    def adapt(row):
        return {"id": str(row["no"]), "input": row["q"], "output": row["a"], "policy_version": "p",
                "signal_status": "none", "timestamp": row["t"]}

    source = JSONLSource(path, adapt)
    assert isinstance(source, LogSource)
    assert [r.input for r in source.read()] == ["q0", "q1", "q2"]
    assert [r.id for r in source.fetch(["2"])] == ["2"]
    assert source.describe()["adapt"].endswith("adapt")


def test_bad_lines_are_named_without_repeating_the_text(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "1", "input": "SECRET TEXT", "output": 5}', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1.*output") as e:
        list(JSONLSource(path).read())
    assert "SECRET" not in str(e.value)


def test_open_source_by_name(tmp_path, make_record, monkeypatch):
    write(tmp_path / "l.jsonl", [make_record(0)])
    (tmp_path / "my_logs.py").write_text(f"from rubricless import JSONLSource\ndef prod(): return JSONLSource({str(tmp_path / 'l.jsonl')!r})\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    assert len(list(open_source("my_logs:prod").read())) == 1
    assert open_source(tmp_path / "l.jsonl").path.name == "l.jsonl"
    assert open_source(r"C:\nowhere\l.jsonl").name == "jsonl-v1"  # a drive letter is not a module


def test_same_logs_are_the_same_run_and_changed_ones_are_reported(tmp_path, make_record):
    logs = [make_record(i, f"q{i}", "a") for i in range(4)]
    ev = Evaluator(["a", "b"], KNNEstimator(), registry=RunRegistry(tmp_path / "runs"))
    run = lambda x: ev.run(CAND, x, RD, n_sample=4)
    m = run(write(tmp_path / "one.jsonl", logs))
    assert m["log_window"]["source"]["name"] == "jsonl-v1"
    assert m["run_id"] == run(logs)["run_id"] == run(write(tmp_path / "two.jsonl", logs))["run_id"]

    class Query(JSONLSource):  # like a table: the description stays, the rows change
        def describe(self):
            return {"name": "query"}

    run(Query(tmp_path / "one.jsonl"))
    write(tmp_path / "one.jsonl", logs[:3])
    with pytest.warns(UserWarning, match="different logs from the same source"):
        run(Query(tmp_path / "one.jsonl"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(write(tmp_path / "three.jsonl", logs[:2]))


def test_split_hides_later_logs_from_the_estimator():
    """After a change in what is right, later logs give the answer away; the split must not."""
    rng, t0, logs = random.Random(0), datetime(2026, 1, 1), []
    for i in range(400):
        right = "a" if i < 200 else "b"  # the rule changes half-way
        out = rng.choice("ab")
        logs.append(LogRecord(id=str(i), input=f"parcel {i % 7}", output=out, policy_version="p", signal_status="final",
                              signals={"accepted": True} if out == right else {"override": True, "corrected_output": right},
                              timestamp=t0 + timedelta(hours=i)))
    seen = []

    class Spy(KNNEstimator):
        def predict(self, x, y, ctx, rewards):
            seen.append(max(r.timestamp for r in ctx))
            return super().predict(x, y, ctx, rewards)

    at = t0 + timedelta(hours=200)
    ev = Evaluator(["a", "b"], Spy())
    m = ev.run(CAND, logs, RD, n_sample=100, split_at=at, gold_labels={str(i): "a" if i < 200 else "b" for i in range(150, 300)})
    assert seen and max(seen) < at
    assert m["gold_labels"]["n"] == 100  # the labels from before the split are left out
    assert m["run_id"] != ev.run(CAND, logs, RD, n_sample=100)["run_id"]
    with pytest.raises(ValueError, match="both sides"):
        ev.run(CAND, logs, RD, split_at=t0)
