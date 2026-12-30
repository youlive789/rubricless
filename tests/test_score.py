import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rubricless import Candidate
from rubricless.agent import AgentSpec
from rubricless.cli import main
from rubricless.compare import Comparison
from rubricless.score import LOGGED, format_misses, format_result, make_candidate, paired_p, score

SRC = Path(__file__).parents[1] / "src"
SPEC = AgentSpec(agent="router", description="d", output=["x", "y"])
TEXT = AgentSpec(agent="writer", description="d", output="text", principles=["be brief"])


class Client:
    def __init__(self, f, model="m"):
        self.f, self.model, self.name, self.asked = f, model, f"fake:{model}", []

    def complete(self, system, user):
        self.asked.append(user)
        return self.f(user)


def cand(name, f, model="m"):
    return Candidate(name, system_prompt="p", client=Client(f, model))


def write(path, rows):
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return path


@pytest.fixture
def made(tmp_path):
    return write(tmp_path / "a.eval.jsonl", [{"id": f"g{i}", "input": f"secret {i}", "expected": "xy"[i % 2], "source": "generated",
                                              "writer": "fake:w:max8000"} for i in range(60)])


truth = lambda t: "xy"[int(t.split()[1]) % 2]


def test_marks_only_clearly_worse_and_reruns_ask_nothing(made, tmp_path):
    good, near, bad = (cand("good", truth), cand("near", lambda t: "x" if t == "secret 1" else truth(t)),
                       cand("bad", lambda t: "x", "w"))
    r = score(SPEC, made, [good, near, bad], runs_dir=tmp_path)
    assert {n: (s["right"], s["worse_than_best"]) for n, s in r["scores"].items()} == {
        "good": (60, False), "near": (59, False), "bad": (30, True)}
    assert r["generated"] and r["wrote_the_set"] == ["bad"]
    text = format_result(r)
    assert "59 right, 1 answers unlike the best" in text
    assert "%" not in text and "not told apart: good, near" in text  # no accuracy from generated inputs
    assert score(SPEC, made, [good, near, bad], runs_dir=tmp_path) == r and len(good.client.asked) == 60
    assert all("secret" not in f.read_text(encoding="utf-8") for f in tmp_path.glob("score-*/*"))


def test_misses_show_where_the_remaining_candidates_fail(made, tmp_path):
    rows = [json.loads(x) for x in made.read_text(encoding="utf-8").split("\n")]
    write(made, [{**r, "kind": "hard" if i < 30 else "ordinary"} for i, r in enumerate(rows)])
    slip = lambda *bad: lambda t: "x" if t in bad else truth(t)
    r = score(SPEC, made, [cand("a", slip("secret 1", "secret 3")), cand("b", slip("secret 1")), cand("bad", lambda t: "x")], runs_dir=tmp_path)
    text = format_result(r)
    assert "58 right, ordinary 30/30, hard 28/30" in text and "most often wrong: y -> x 2" in text
    shown = format_misses(r, made)
    assert shown.index("secret 1 ") < shown.index("secret 3 ") and shown.count("everyone missed it") == 1
    assert "secret 5" not in shown and "bad:" not in shown  # a dropped candidate's errors are noise
    assert all("secret" not in f.read_text(encoding="utf-8") for f in tmp_path.glob("score-*/*"))


def test_equal_candidates_are_rarely_called_worse():
    rng, false = random.Random(0), 0
    for _ in range(200):
        hits = [[rng.random() < 0.7 for _ in range(100)] for _ in range(5)]
        best = max(hits, key=sum)
        false += any(paired_p(h, best) * 10 < 0.05 for h in hits if h is not best)
    assert false <= 0.05 * 200


def test_changed_inputs_are_asked_again(made, tmp_path):
    c = cand("c", truth)
    score(SPEC, made, [c], runs_dir=tmp_path)
    rows = [json.loads(x) for x in made.read_text(encoding="utf-8").split("\n")]
    write(made, [{**rows[0], "input": "secret 100"}, *rows[1:]])
    score(SPEC, made, [c], runs_dir=tmp_path)
    assert c.client.asked[60:] == ["secret 100"]


def test_failures_leave_the_record_out_for_everyone_or_stop(made, tmp_path):
    def refuses(t):
        if t == "secret 3":
            raise OSError("refused")
        return truth(t)

    r = score(SPEC, made, [cand("a", refuses), cand("b", truth)], runs_dir=tmp_path)
    assert r["n"] == 59 and r["no_reply"] == {"a": 1} and r["scores"]["b"]["right"] == 59

    assert score(SPEC, made, [cand("a", refuses), cand("b", truth)], runs_dir=tmp_path) == r  # refused again, still a result

    def limit(t):
        time.sleep(0.005)
        if len(c.client.asked) > 20:
            raise OSError("limit reached")
        return truth(t)

    c = cand("c", limit)
    with pytest.raises(RuntimeError, match="limit reached"):
        score(SPEC, made, [c], runs_dir=tmp_path)
    assert len(c.client.asked) < 40  # the rest was not sent
    before = len(c.client.asked)
    c.client.f = truth
    assert score(SPEC, made, [c], runs_dir=tmp_path)["n"] == 60
    assert len(c.client.asked) - before <= 45  # finished answers were kept


def test_gold_from_label_scores_real_inputs_next_to_the_logged_output(tmp_path):
    logs = write(tmp_path / "logs.jsonl", [{"id": i, "input": f"q {i}", "output": "x"} for i in range(80)])
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps({str(i): "xy"[i % 2] for i in range(40)}), encoding="utf-8")
    c = cand("new", truth)
    r = score(SPEC, logs, [c], gold, tmp_path)
    assert len(c.client.asked) == 40 and r["scores"][LOGGED] == {"right": 20, "unreadable": 0, "unlike_best": 20, "worse_than_best": True}
    assert "40 right = 100% [91%, 100%]" in format_result(r)
    with pytest.raises(ValueError, match="rubricless label"):
        score(SPEC, logs, [c], runs_dir=tmp_path)
    gold.write_text('{"nope": "x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not in"):
        score(SPEC, logs, [c], gold, tmp_path)


def test_mixed_sources_and_unknown_labels_are_refused(tmp_path):
    rows = [{"id": 1, "input": "a", "expected": "x", "source": "generated"}, {"id": 2, "input": "b", "expected": "x"}]
    with pytest.raises(ValueError, match="mixes"):
        score(SPEC, write(tmp_path / "m.jsonl", rows), [cand("c", truth)], runs_dir=tmp_path)
    with pytest.raises(ValueError, match="does not have: z"):
        score(SPEC, write(tmp_path / "z.jsonl", [{"id": 1, "input": "a", "expected": "z"}]), [cand("c", truth)], runs_dir=tmp_path)


def test_free_text_answers_go_straight_into_compare(tmp_path, monkeypatch, capsys):
    (tmp_path / "w.json").write_text(json.dumps({"agent": "w", "description": "d", "output": "text"}), encoding="utf-8")
    (tmp_path / "v2.txt").write_text("my prompt", encoding="utf-8")
    inputs = write(tmp_path / "w.eval.jsonl", [{"id": i, "input": f"q {i}", "kind": "ordinary"} for i in range(6)])
    seen = set()

    def make(spec, max_tokens):
        client = Client(lambda t: f"{spec} {t}", spec)
        client.complete = lambda system, user: seen.add(system) or f"{len(system)} {user}"
        return client

    monkeypatch.setattr("rubricless.score.make_client", make)
    assert main(["score", str(tmp_path / "w.json"), str(inputs), "ollama:a:1", f"ollama:a:1@{tmp_path / 'v2.txt'}", "--runs-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "my prompt" in seen and len(seen) == 2 and "rubricless compare" in out
    a, b = sorted(tmp_path.glob("score-*/ollama*.jsonl"))
    assert len(Comparison(a, b, tmp_path).pairs) == 6


def test_your_own_agent_is_run_as_it_is(tmp_path):
    (tmp_path / "bot.py").write_text("import sys\nt = sys.stdin.read()\nif '오류' in t: sys.exit('no')\n"
                                     "print('환불' if '돈' in t else '모름')\n", encoding="utf-8")
    spec = AgentSpec(agent="분류", description="d", output=["환불", "배송"])
    rows = write(tmp_path / "in.jsonl", [{"id": str(i), "input": t, "expected": "환불", "source": "generated"}
                                         for i, t in enumerate(["돈 주세요", "언제 와요", "오류"])])
    bot = make_candidate(f'run:"{sys.executable}" "{tmp_path / "bot.py"}"@v1', spec)
    r = score(spec, rows, [bot], runs_dir=tmp_path)
    assert (r["scores"]["v1"]["right"], r["scores"]["v1"]["unreadable"], r["no_reply"]) == (1, 1, {"v1": 1})
    text = format_result(r)
    assert "'모름'" in text and "Allowed labels" not in text  # nothing is added to your own agent
    assert "모름" not in "".join(f.read_text(encoding="utf-8") for f in tmp_path.glob("score-*/result-*"))
    for bad in ("run:python bot.py", "run:@v1", "run:python bot.py@a b"):
        with pytest.raises(ValueError, match="VERSION"):
            make_candidate(bad, spec)


def test_what_score_adds_to_a_prompt_is_shown(made, tmp_path):
    slip = cand("slip", lambda t: "y" if t == "secret 2" else truth(t))
    r = score(SPEC, made, [slip], runs_dir=tmp_path)
    assert "Allowed labels: x, y Reply with exactly one label." in format_result(r)
    assert "  x: slip 1" in format_misses(r, made)


@pytest.mark.parametrize("env, shown", [({"PYTHONIOENCODING": "cp949"}, "[x] ?"), ({"MSYSTEM": "MINGW64"}, "[x] \U0001f60a")])
def test_piped_output_is_readable_and_never_stops(tmp_path, env, shown):
    """On Korean Windows a pipe is cp949; one emoji in a message used to end `score` without a result."""
    write(tmp_path / "in.jsonl", [{"id": "1", "input": "\U0001f60a", "expected": "x", "source": "generated"}])
    (tmp_path / "a.json").write_text('{"agent": "a", "description": "d", "output": ["x", "y"]}', encoding="utf-8")
    base = {k: v for k, v in os.environ.items() if k not in ("MSYSTEM", "PYTHONUTF8", "PYTHONIOENCODING")}
    r = subprocess.run([sys.executable, "-m", "rubricless.cli", "score", "a.json", "in.jsonl", "run:echo y@v1", "--misses"], cwd=tmp_path,
                       capture_output=True, env={**base, **env, "PYTHONPATH": str(SRC)})
    assert r.returncode == 0 and shown.encode() in r.stdout, r.stderr
