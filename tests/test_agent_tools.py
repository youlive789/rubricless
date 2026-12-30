import json
import re
import threading
import urllib.request

import pytest

from rubricless.agent import AgentSpec, load_agent
from rubricless.cli import main
from rubricless.clients import OllamaClient, make_client
from rubricless.generate import generate
from rubricless.label import UNSURE, Labeling, format_result, make_server

SPEC = AgentSpec(agent="router", description="Routes shop questions", output={"shipping": "where is it", "refund": "", "other": ""})


class Fake:
    name = "fake:writer"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.reply(user, len(self.prompts))


def wanted(prompt):
    return {x: int(k) for x, k in re.findall(r"^- (\w+): (\d+)$", prompt.split("Write:\n")[1], re.M)}


@pytest.mark.parametrize("text, message", [
    ("agent: a\ndescription: d\noutput: [yes, no]", "quotes"), ("agent: a\ndescription: d\noutput: [x]", "two different"),
    ("agent: a\ndescription: d\noutput: [x, X]", "two different"), ("agent: a\noutput: text", "description"),
    ("agent: a\ndescription: d\noutput: text\nprinciple: [x]", "principle"), ("agent: [", "a.yaml"), ("", "a.yaml")])
def test_bad_agent_files_say_what_is_wrong(tmp_path, text, message):
    (tmp_path / "a.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_agent(tmp_path / "a.yaml")


def test_agent_file_yaml_and_json(tmp_path):
    (tmp_path / "a.yaml").write_text("agent: 분류\ndescription: 문의\noutput: [배송, 환불]\n", encoding="utf-8")
    (tmp_path / "a.json").write_text('{"agent": "분류", "description": "문의", "output": ["배송", "환불"]}', encoding="utf-8")
    assert load_agent(tmp_path / "a.yaml") == load_agent(tmp_path / "a.json")
    assert load_agent(tmp_path / "a.yaml").labels == {"배송": "", "환불": ""}


def test_generate_fills_every_label_despite_bad_and_short_replies():
    def reply(prompt, call):
        if call == 1:
            return "Sorry, here is"
        body = {x: [f"{x} {call} {i}" for i in range(k - (call == 2))] + ["the same text"] for x, k in wanted(prompt).items()}
        return "```json\n" + json.dumps(body) + "\n```"

    rows = generate(SPEC, Fake(reply), n=30)
    assert sorted(r["expected"] for r in rows) == ["other"] * 10 + ["refund"] * 10 + ["shipping"] * 10
    assert len({r["id"] for r in rows}) == len({r["input"] for r in rows}) == 30  # no text under two labels
    assert sorted({(r["expected"], r["kind"]) for r in rows}) == [(x, k) for x in ("other", "refund", "shipping") for k in ("hard", "ordinary")]
    assert all(r["source"] == "generated" and r["writer"] == "fake:writer" for r in rows)


def test_generate_many_labels_and_many_per_label_use_several_calls():
    reply = lambda p, c: json.dumps({x: [f"{x}/{c}/{i}" for i in range(k)] for x, k in wanted(p).items()})
    many = Fake(reply)
    assert len(generate(AgentSpec(agent="a", description="d", output=[f"l{i}" for i in range(77)]), many)) == 308
    assert all(sum(wanted(p).values()) <= 44 for p in many.prompts)
    two = Fake(reply)
    assert len(generate(AgentSpec(agent="a", description="d", output=["x", "y"]), two, n=100)) == 100
    assert any("Already written" in p for p in two.prompts)
    assert all(sum(wanted(p).values()) <= 12 for p in two.prompts if "hard to label" in p)  # long replies get cut off


def test_generate_free_text_asks_for_hard_situations():
    fake = Fake(lambda p, c: json.dumps([f"m{c}-{i}" for i in range(25)]))
    rows = generate(AgentSpec(agent="a", description="d", output="text", principles=["never promise a refund"]), fake, n=11)
    assert sorted(r["kind"] for r in rows) == ["ordinary"] * 5 + ["testing"] * 6 and "expected" not in rows[0]
    assert [("never promise" in p) for p in fake.prompts] == [False, True]
    with pytest.raises(ValueError, match="no usable reply"):
        generate(SPEC, Fake(lambda p, c: "no"))


@pytest.fixture
def logs(tmp_path):
    rows = [{"id": i, "input": f"q{i}", "output": "refund" if i % 2 else "other", "signal_status": "pending" if i >= 50 else "final"}
            for i in range(60)]
    path = tmp_path / "logs.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return path


def test_label_draw_resumes_grows_and_keeps_no_texts(logs, tmp_path):
    x = Labeling(SPEC, logs, 20, tmp_path)
    assert len(x.draw) == 20 and all(int(i) < 50 for i in x.draw)  # pending records are not settled
    for n in range(20):
        x.save(n, "refund")
    x.save(0, UNSURE)
    more = Labeling(SPEC, logs, 40, tmp_path)
    assert more.draw[:20] == x.draw and more.result()["labeled"] == 19 and more.result()["unsure"] == 1
    assert more.result()["logged_right"] == sum(int(i) % 2 for i in x.draw[1:])
    more.write_gold()
    gold = json.loads(more.gold_file.read_text(encoding="utf-8"))
    assert gold == {i: "refund" for i in x.draw[1:]}
    assert '"q' not in x.file.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        x.save(0, "billing")
    with pytest.raises(ValueError, match="compare"):
        Labeling(AgentSpec(agent="a", description="d", output="text"), logs, 5, tmp_path)


def test_second_labeler_gets_the_same_draw_and_agreement_is_reported(logs, tmp_path):
    first, second = Labeling(SPEC, logs, 20, tmp_path), Labeling(SPEC, logs, 20, tmp_path, by="kim")
    assert first.draw == second.draw
    for n in range(20):
        first.save(n, "refund")
        if n < 10:
            second.save(n, "refund" if n else "other")
    same, both, differ = second.result()["agreement"]["first labeler"]
    assert (same, both, differ) == (9, 10, [first.draw[0]])
    assert first.result()["agreement"]["kim"][:2] == [9, 10]
    assert "9 of 10 = 90%" in format_result(second.result())
    assert first.gold_file != second.gold_file
    with pytest.raises(ValueError, match="name of a labeler"):
        Labeling(SPEC, logs, 5, tmp_path, by="../x")


def test_gold_labels_feed_the_evaluator(tmp_path):
    from rubricless import Candidate, Evaluator, KNNEstimator, LogRecord, RewardDef
    logs = [LogRecord(id=f"r{i}", input=f"q{i} w{i % 7}", output="refund" if i % 3 else "other", policy_version="v",
                      signals={"accepted": True} if i % 3 else {"escalated": True}, signal_status="final",
                      timestamp="2026-01-01T00:00:00") for i in range(120)]
    path = tmp_path / "logs.jsonl"
    path.write_text("\n".join(r.model_dump_json() for r in logs), encoding="utf-8")
    x = Labeling(SPEC, path, 60, tmp_path)
    for n in range(60):
        x.save(n, "refund")
    m = Evaluator(list(SPEC.labels), KNNEstimator()).run([Candidate("new", predict_fn=lambda t: "refund")], logs,
                                                         RewardDef({"accepted": 1, "escalated": -1}), n_sample=80, gold_labels=x.gold_labels())
    assert m["results"]["new"]["ppi"]["ci95"][0] > 0


def test_label_page_does_not_send_the_logged_output(logs, tmp_path):
    x = Labeling(SPEC, logs, 5, tmp_path)
    server = make_server(x)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/pair") as r:
            item = json.loads(r.read())
        assert item["labels"] == SPEC.labels and "output" not in item
    finally:
        server.shutdown()
        server.server_close()


def test_cli(logs, tmp_path, monkeypatch, capsys):
    agent = tmp_path / "a.yaml"
    agent.write_text("agent: a\ndescription: d\noutput: [x, y]\n", encoding="utf-8")
    fake = Fake(lambda p, c: json.dumps({k: [f"{k}{c}{i}" for i in range(v)] for k, v in wanted(p).items()}))
    monkeypatch.setattr("rubricless.clients.make_client", lambda *a, **k: fake)
    assert main(["generate", str(agent), "--client", "ollama:x", "--n", "6"]) == 0
    assert len((tmp_path / "a.eval.jsonl").read_text(encoding="utf-8").splitlines()) == 6
    with pytest.raises(SystemExit):  # never overwrites
        main(["generate", str(agent), "--client", "ollama:x"])
    assert main(["label", str(agent), str(logs), "--runs-dir", str(tmp_path), "--report"]) == 0
    assert "0 labeled, 0 unsure, 50 left" in capsys.readouterr().out
    assert make_client("ollama:qwen3:8b").model == "qwen3:8b"
    with pytest.raises(ValueError, match="use one of"):
        make_client("gpt")


def test_generate_reads_a_bare_list_when_asked_for_one_label():
    """Half of Haiku's replies for a single label were a list, and the label was left without any hard messages."""
    def reply(prompt, call):
        body = {x: [f"{x} {call} {i}" for i in range(k)] for x, k in wanted(prompt).items()}
        return json.dumps(body if len(body) > 1 else next(iter(body.values())))

    rows = generate(SPEC, Fake(reply), n=48)
    assert [sum(r["expected"] == x and r["kind"] == "hard" for r in rows) for x in SPEC.labels] == [8, 8, 8]


@pytest.mark.parametrize("env, host", [(None, "http://127.0.0.1:11434"), ("0.0.0.0", "http://127.0.0.1:11434"),
                                       ("gpu:9000", "http://gpu:9000"), ("https://llm.example/", "https://llm.example")])
def test_ollama_host_is_used(monkeypatch, env, host):
    monkeypatch.setenv("OLLAMA_HOST", env) if env else monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert OllamaClient("m").host == host
