import json
import random
import threading
import urllib.error
import urllib.request

import pytest

from rubricless.cli import main
from rubricless.compare import Comparison, interval, make_server, settled


def write(path, outputs, inputs=None):
    path.write_text("\n".join(json.dumps({"id": i, "input": (inputs or {}).get(i, f"q{i}"), "output": o})
                              for i, o in outputs.items()), encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path):
    return (write(tmp_path / "old.jsonl", {i: f"old {i}" for i in range(40)}),
            write(tmp_path / "new.jsonl", {i: f"new {i}" for i in range(40)}), tmp_path / "runs")


def pick(c, n, name):
    """The on-screen choice that prefers `name`."""
    return "left" if c.names[c.pairs[n]["left"]] == name else "right"


def test_picks_count_for_the_candidate_not_the_side(files):
    c = Comparison(*files)
    assert {p["left"] for p in c.pairs} == {0, 1}  # both sides are used
    for n in range(20):
        c.save(n, pick(c, n, "new"))
    r = c.result()
    assert r["wins"] == [0, 20] and r["winner"] == "new" and r["left"] == 20


def test_broken_answer_loses_and_is_counted(files):
    c = Comparison(*files)
    c.save(0, pick(c, 0, "old") + "_broken")
    c.save(1, "both_broken")
    r = c.result()
    assert r["wins"] == [0, 1] and r["broken"] == [2, 1] and r["same"] == 1


def test_resumes_keeps_last_choice_and_stores_no_texts(files):
    c = Comparison(*files)
    c.save(0, pick(c, 0, "old"))
    c.save(0, pick(c, 0, "new"))
    again = Comparison(*files)
    assert again.result()["wins"] == [0, 1] and again.pairs == c.pairs
    saved = c.file.read_text(encoding="utf-8")
    assert "q0" not in saved and "old 0" not in saved
    write(files[1], {i: f"newer {i}" for i in range(40)})
    assert Comparison(*files).result()["done"] == 0  # other outputs, other comparison


def test_identical_outputs_are_not_shown(tmp_path):
    c = Comparison(write(tmp_path / "a.jsonl", {1: "x", 2: "y", 3: "z"}), write(tmp_path / "b.jsonl", {1: "x", 2: "w"}), tmp_path)
    assert len(c.pairs) == 1 and c.identical == 1 and c.unmatched == 1


@pytest.mark.parametrize("text, message", [
    ('{"id": 1, "input": "q"}', "line 1"), ('{"id": 1, "input": "q", "output": null}', "strings"),
    ('{"id": 1, "input": "q", "output": "a"}\n{"id": 1, "input": "q", "output": "b"}', "twice"),
    ('{"id": 1, "input": "other", "output": "a"}', "different inputs"), ('{"id": 9, "input": "q", "output": "a"}', "no id in common")])
def test_bad_files_are_refused(tmp_path, text, message):
    bad, good = tmp_path / "bad.jsonl", write(tmp_path / "good.jsonl", {1: "x"}, {1: "q"})
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        Comparison(bad, good, tmp_path)


def test_interval_holds_when_looking_after_every_pick():
    """Equal candidates, stopping at the first apparent winner: at most 5% false winners."""
    rng, stops = random.Random(0), {(k, n) for n in range(1, 201) for k in range(n + 1) if settled(k, n)}
    false = 0
    for _ in range(2000):
        k = 0
        for n in range(1, 201):
            k += rng.random() < 0.5
            if (k, n) in stops:
                false += 1
                break
    assert false / 2000 <= 0.05
    assert interval(0, 0) == (0.0, 1.0) and interval(0, 5)[0] == 0.0 and interval(5, 5)[1] == 1.0
    lo, hi = interval(70, 100)
    assert 0.5 < lo < 0.7 < hi < 0.85


def test_more_pairs_is_consistent_with_the_stopping_rule(files):
    more = Comparison._more([14, 6], 20)
    assert more and settled(round((20 + more) * 0.7), 20 + more)
    assert Comparison._more([3, 1], 4) is None and Comparison._more([50, 50], 100) is None


def test_server_hides_the_candidates_and_refuses_other_sites(files):
    c = Comparison(*files)
    server = make_server(c)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def call(path, body=None, **headers):
        data = json.dumps(body).encode() if body is not None else None
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, data, headers)) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, ""

    try:
        js = {"Content-Type": "application/json"}
        first = json.loads(call("/pair")[1])
        assert not {"names", "wins", "a", "b"} & first.keys() and first["n"] == 0
        assert call("/save", {"n": 0, "choice": "left"}, **js)[0] == 200
        assert json.loads(call("/pair")[1])["n"] == 1 and json.loads(call("/pair?n=0")[1])["saved"] == "left"
        assert call("/save", {"n": 0, "choice": "best"}, **js)[0] == 400
        assert call("/save", {"n": 99, "choice": "left"}, **js)[0] == 400
        assert call("/save", {"n": 1, "choice": "left"}, **{"Content-Type": "text/plain"})[0] == 403
        assert call("/pair", Host="evil.example")[0] == 403
        assert len(c.choices) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_cli_report(files, capsys):
    a, b, runs = map(str, files)
    assert main(["compare", a, b, "--runs-dir", runs, "--report"]) == 0
    assert "0 pairs judged, 40 left" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["compare", a, "missing.jsonl"])
