import json
import random
import threading
import urllib.request

import pytest

from rubricless import Candidate, RunRegistry
from rubricless.agent import AgentSpec, load_agent
from rubricless.audit import UNSURE
from rubricless.cli import main
from rubricless.gate import Audit, format_result, make_server, save

LABELS = ["refund", "shipping", "other"]
SPEC = AgentSpec(agent="router", description="d", output=LABELS, gate={"max_worse": 0.05})


def right(text):
    return LABELS[int(text.split()[1]) % 3]


def wrong_in(share, seed):
    """A model that is wrong in `share` of the messages, always the same ones."""
    def f(text):
        rng = random.Random(f"{seed}{text}")
        return rng.choice([x for x in LABELS if x != right(text)]) if rng.random() < share else right(text)
    return f


class Client:
    def __init__(self, f):
        self.f, self.name, self.asked = f, "fake", 0

    def complete(self, system, user):
        self.asked += 1
        return self.f(user)


def cand(name, f):
    return Candidate(name, system_prompt="p", client=Client(f))


@pytest.fixture
def logs(tmp_path):
    prod, rng, path = wrong_in(0.2, "prod"), random.Random(0), tmp_path / "logs.jsonl"
    rows = []
    for i in range(900):
        x = f"secret {i}"
        fixed = prod(x) != right(x) and rng.random() < 0.3
        rows.append({"id": str(i), "input": x, "output": prod(x).title(), "policy_version": "v1", "timestamp": "2026-01-01T00:00:00",
                     "signals": {"override": True, "corrected_output": right(x)} if fixed else {}, "signal_status": "final" if fixed else "none"})
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return path


def label_all(audit, answer=right):
    asked = 0
    while (n := audit.next()) is not None:
        audit.save(n, answer(audit.logs[audit.asks[n]].input))
        asked += 1
    return asked


def test_verdicts_stop_early_resume_and_keep_no_texts(logs, tmp_path, monkeypatch):
    monkeypatch.setattr("rubricless.gate.BATCH", 20)
    better, worse = cand("better", wrong_in(0.05, "b")), cand("worse", wrong_in(0.6, "w"))
    x = Audit(SPEC, logs, [better, worse], 600, runs_dir=tmp_path)
    assert x.manifest()["results"]["better"]["decision"] == "undecided"
    asked = label_all(x)
    m = save(x)
    assert (m["results"]["better"]["decision"], m["results"]["worse"]["decision"]) == ("pass", "fail")
    assert asked == len(x.asks)
    for c in (better, worse):  # no calls after a verdict
        assert m["results"][c.name]["n"] <= c.client.asked < m["results"][c.name]["n"] + 20 < 600
    assert m["results"]["better"]["labels"]["correction"] > 0  # corrections in the logs come first
    assert "PASS" in format_result(m) and "FAIL" in format_result(m)
    assert RunRegistry(tmp_path).load(m["run_id"])["results"] == m["results"]
    assert "secret" not in "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file() and p != logs)
    calls = better.client.asked
    again = Audit(SPEC, logs, [better, worse], 600, runs_dir=tmp_path)
    assert again.next() is None and better.client.asked == calls and again.manifest()["run_id"] == m["run_id"]


def test_a_model_that_stops_answering_midway_loses_nothing(logs, tmp_path, monkeypatch):
    monkeypatch.setattr("rubricless.gate.BATCH", 20)
    f = wrong_in(0.05, "b")
    c = cand("c", f)
    x = Audit(SPEC, logs, [c], 600, runs_dir=tmp_path)
    x.save(x.next(), right(x.logs[x.asks[0]].input))

    def down(text):
        raise OSError("down")
    c.client.f = down
    with pytest.raises(RuntimeError, match="continue"):
        label_all(x)
    asked, c.client.f = len(x.answers), f
    assert asked > 1
    again = Audit(SPEC, logs, [c], 600, runs_dir=tmp_path)
    label_all(again)
    assert again.manifest()["results"]["c"]["decision"] == "pass" and set(x.answers) <= set(again.answers)


def test_equal_candidates_do_not_pass_or_fail_by_trying_many(logs, tmp_path):
    x = Audit(SPEC, logs, [cand(f"c{i}", wrong_in(0.2, f"c{i}")) for i in range(8)], 900, runs_dir=tmp_path)
    label_all(x)
    results = x.manifest()["results"].values()
    assert not [r for r in results if r["decision"] == "fail"]
    assert {r["config"]["delta"] for r in results} == {0.05 / 8}


def test_costs_change_the_verdict(logs, tmp_path):
    """Fewer mistakes, but the ones left are the expensive ones."""
    risky = lambda t: "other" if right(t) == "refund" and int(t.split()[1]) % 2 else right(t)
    plain = Audit(SPEC, logs, [cand("risky", risky)], 900, runs_dir=tmp_path)
    label_all(plain)
    costly = Audit(SPEC.model_copy(update={"gate": SPEC.gate.model_copy(update={"costs": {"refund": {"other": 5.0}}})}),
                   logs, [cand("risky", risky)], 900, runs_dir=tmp_path)
    label_all(costly)
    assert plain.manifest()["results"]["risky"]["decision"] != "fail"
    assert costly.manifest()["results"]["risky"]["decision"] == "fail"


def test_a_label_that_got_worse_is_named_under_a_pass(logs, tmp_path):
    lost = lambda t: int(t.split()[1]) % 9 == 0  # a third of the refunds, 11% of all; everything else is right
    x = Audit(SPEC, logs, [cand("c", lambda t: "other" if lost(t) else right(t))], 900, runs_dir=tmp_path)
    label_all(x)
    text = format_result(x.manifest())
    assert "PASS" in text and "more often wrong than production on: refund (" in text and "gate.costs" in text


def test_unsure_counts_as_no_difference_and_is_reported(logs, tmp_path):
    x = Audit(SPEC, logs, [cand("worse", wrong_in(0.6, "w"))], 300, runs_dir=tmp_path)
    label_all(x, lambda t: UNSURE)
    m = x.manifest()
    assert m["results"]["worse"]["labels"][UNSURE] > 50 and "can hide" in format_result(m)


def test_page_hides_both_answers(logs, tmp_path):
    x = Audit(SPEC, logs, [cand("c", wrong_in(0.6, "w"))], 100, runs_dir=tmp_path)
    server = make_server(x)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/pair") as r:
            item = json.loads(r.read())
        assert set(item) == {"n", "total", "agent", "input", "labels", "multiple", "saved"}
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/result") as r:
            assert json.loads(r.read())["decisions"] == {"c": "undecided"}
    finally:
        server.shutdown()
        server.server_close()


def test_cli_check_gate_file_and_log_source(logs, tmp_path, monkeypatch, capsys):
    agent = tmp_path / "a.yaml"
    agent.write_text("agent: router\ndescription: d\noutput: [refund, shipping, other]\ngate:\n  max_worse: 0.05\n", encoding="utf-8")
    monkeypatch.setattr("rubricless.score.make_client", lambda *a, **k: Client(wrong_in(0.2, "prod")))
    args = ["audit", str(agent), str(logs), "ollama:same", "--runs-dir", str(tmp_path / "r")]
    assert main([*args, "--check"]) == 0  # the same answers as production need no label
    assert "PASS" in capsys.readouterr().out
    (tmp_path / "their_logs.py").write_text(f"from rubricless import JSONLSource\nprod = JSONLSource({str(logs)!r})\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr("rubricless.score.make_client", lambda *a, **k: Client(wrong_in(0.6, "w")))
    assert main(["audit", str(agent), "their_logs:prod", "ollama:new", "--runs-dir", str(tmp_path / "r"), "--check"]) == 1
    assert "label more" in capsys.readouterr().out
    agent.write_text("agent: a\ndescription: d\noutput: [x, y]\ngate:\n  costs: {x: {z: 2}}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="gate.costs"):
        load_agent(agent)
