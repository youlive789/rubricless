"""Agents that may give several labels to one input."""
import json

import pytest

from rubricless import INVALID, Candidate
from rubricless.agent import AgentSpec
from rubricless.candidate import parse_labels
from rubricless.gate import Audit
from rubricless.generate import generate
from rubricless.label import Labeling
from rubricless.score import score

SPEC = AgentSpec(agent="router", description="d", output=["refund", "shipping", "other"], multiple=True, gate={"max_worse": 0.2})


@pytest.mark.parametrize("raw, answer", [
    ("Shipping, refund", "refund, shipping"), ('["refund", "shipping"]', "refund, shipping"), ("- refund\n- shipping\n", "refund, shipping"),
    ("refund, refund", "refund"), ("<think>other</think>refund", "refund"),
    ("not refund, only shipping", INVALID), ("refund and more", INVALID), ("", INVALID), ("refund, billing", INVALID)])
def test_reads_a_set_or_nothing(raw, answer):
    assert parse_labels(raw, list(SPEC.labels)) == answer


@pytest.mark.parametrize("extra", [{"output": "text"}, {"output": ["a, b", "c"]}, {"gate": {"costs": {"refund": {"other": 2}}}}])
def test_bad_files(extra):
    with pytest.raises(ValueError, match="multiple"):
        AgentSpec(**{"agent": "a", "description": "d", "output": ["refund", "other"], "multiple": True, **extra})


class Client:
    name = "fake"

    def __init__(self, f):
        self.f, self.systems = f, []

    def complete(self, system, user):
        self.systems.append(system)
        return self.f(user)


def truth(t):
    return ["refund", "shipping", "refund, shipping", "other"][int(t.split()[1]) % 4]


def test_score_label_and_audit_compare_whole_sets(tmp_path):
    rows = [{"id": str(i), "input": f"q {i}", "output": ", ".join(reversed(truth(f"q {i}").split(", "))), "policy_version": "v",
             "timestamp": "2026-01-01T00:00:00", "signal_status": "none"} for i in range(200)]
    logs, gold = tmp_path / "logs.jsonl", tmp_path / "gold.json"
    logs.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    x = Labeling(SPEC, logs, 40, tmp_path)
    for n, i in enumerate(x.draw):
        x.save(n, truth(f"q {i}"))
    assert x.result()["logged_wrong"] == 0  # the order of labels in the logs does not matter
    with pytest.raises(ValueError):
        x.save(0, "shipping, refund")
    assert Labeling(SPEC.model_copy(update={"multiple": False}), logs, 40, tmp_path).id != x.id
    gold.write_text(json.dumps(x.gold_labels()), encoding="utf-8")

    first_only = Client(lambda t: truth(t).split(", ")[0])
    r = score(SPEC, logs, [Candidate("all", "p", Client(truth)), Candidate("first", "p", first_only)], gold, tmp_path)
    halves = sum(truth(f"q {i}") == "refund, shipping" for i in x.draw)
    assert r["scores"]["all"]["right"] == 40 and r["scores"]["first"]["right"] == 40 - halves
    assert "every label that applies" in first_only.systems[0]

    audit = Audit(SPEC, logs, [Candidate("first", "p", first_only)], 200, runs_dir=tmp_path)
    while (n := audit.next()) is not None:
        audit.save(n, truth(audit.logs[audit.asks[n]].input))
    assert set(audit.answers.values()) == {"refund, shipping"}  # asked only where the sets differ


def test_answers_are_not_reused_after_the_labels_change(tmp_path):
    rows = [{"id": str(i), "input": f"q {i}", "expected": "other", "source": "generated"} for i in range(4)]
    (tmp_path / "s.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    client = Client(lambda t: "other")
    for labels in (["refund", "other"], ["refund", "other", "new"], ["refund", "other"]):
        score(AgentSpec(agent="a", description="d", output=labels), tmp_path / "s.jsonl", [Candidate("c", "p", client)], runs_dir=tmp_path)
    assert len(client.systems) == 8


def test_command_says_which_pairs_are_missing(tmp_path, monkeypatch, capsys):
    from rubricless.cli import main

    def reply(prompt):
        wanted = [x[2:].rsplit(": ", 1) for x in prompt.split("Write:\n")[1].split("\n") if x.startswith("- ")]
        return json.dumps({x: [f"{x} {len(client.systems)} {i}" for i in range(int(k))] for x, k in wanted if x != "refund, other"})

    client = Client(reply)
    monkeypatch.setattr("rubricless.clients.make_client", lambda *a, **k: client)
    (tmp_path / "a.json").write_text(SPEC.model_dump_json(), encoding="utf-8")
    assert main(["generate", str(tmp_path / "a.json"), "--client", "x", "--n", "12"]) == 0
    assert "wrote nothing for: refund, other." in capsys.readouterr().out


def test_generate_writes_single_labels_and_pairs():
    def reply(prompt):
        wanted = [x[2:].rsplit(": ", 1) for x in prompt.split("Write:\n")[1].split("\n") if x.startswith("- ")]
        return json.dumps({x: [f"{x} {len(client.systems)} {i}" for i in range(int(k))] for x, k in wanted})

    client = Client(reply)
    rows = generate(SPEC, client, 12)
    assert {(r["kind"], len(SPEC.split(r["expected"]))) for r in rows} == {("ordinary", 1), ("hard", 2)}
    assert all(SPEC.is_answer(r["expected"]) for r in rows)
    assert {x for r in rows if r["kind"] == "hard" for x in SPEC.split(r["expected"])} == set(SPEC.labels)
