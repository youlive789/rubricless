import random

import pytest

from rubricless import Candidate, Evaluator, KNNEstimator, LogRecord, RewardDef, RunRegistry
from rubricless.demo import LABELS as DEMO_LABELS, REWARD_V1, REWARD_V2, Scenario, run_demo

LABELS = ["billing", "account"]
RD = RewardDef({"accepted": 1, "override": -1})


def _logs(make_record):
    return [
        make_record(0, "결제 환불", "billing", {"accepted": True}),
        make_record(1, "로그인 잠금", "billing", {"override": True, "corrected_output": "account"}),
        make_record(2, "카드 요금", "billing"),
        make_record(3, "비밀번호 인증", "account", {"accepted": True}),
        make_record(4, "계정 탈퇴", "account", status="pending"),
    ]


def test_pending_records_are_excluded(make_record):
    ev = Evaluator(LABELS, KNNEstimator())
    m = ev.run([Candidate("c", predict_fn=lambda x: "billing")], _logs(make_record), RD, n_sample=10)
    assert m["log_window"] == {**m["log_window"], "n_total": 5, "n_eligible": 4}
    assert m["n_sample"] == 4


def test_run_id_is_deterministic(make_record):
    logs = _logs(make_record)
    cands = [Candidate("c", predict_fn=lambda x: "billing")]
    a = Evaluator(LABELS, KNNEstimator()).run(cands, logs, RD, n_sample=4)
    b = Evaluator(LABELS, KNNEstimator()).run(cands, logs, RD, n_sample=4)
    assert a["run_id"] == b["run_id"]
    c = Evaluator(LABELS, KNNEstimator()).run(cands, logs, RewardDef({"accepted": 2}), n_sample=4)
    assert c["run_id"] != a["run_id"]


def test_prediction_cache_avoids_repeat_calls(make_record):
    calls = []

    def fn(x):
        calls.append(x)
        return "billing"

    ev = Evaluator(LABELS, KNNEstimator())
    cand = Candidate("c", predict_fn=fn)
    ev.run([cand], _logs(make_record), RD, n_sample=4)
    n = len(calls)
    ev.run([cand], _logs(make_record), RD, n_sample=4)
    assert len(calls) == n


def test_run_id_ignores_results_and_registry_refuses_drift(tmp_path, make_record):
    reg = RunRegistry(tmp_path)
    m = Evaluator(LABELS, KNNEstimator()).run(
        [Candidate("c", predict_fn=lambda x: "account")], _logs(make_record), RD, n_sample=4)
    reg.save(m)
    reg.save(m)  # same inputs, same results: fine
    drifted = {**m, "results": {"c": {**m["results"]["c"], "value": 9.0}}}
    assert drifted["run_id"] == m["run_id"]
    with pytest.raises(ValueError, match="different results"):
        reg.save(drifted)


def test_registry_roundtrip(tmp_path, make_record):
    reg = RunRegistry(tmp_path)
    m = Evaluator(LABELS, KNNEstimator(), registry=reg).run(
        [Candidate("c", predict_fn=lambda x: "account")], _logs(make_record), RD, n_sample=4)
    assert reg.list() == [m["run_id"]]
    assert reg.load(m["run_id"])["results"] == m["results"]
    assert (tmp_path / f"{m['run_id']}.to_label.jsonl").exists()


def test_demo_regression_gate():
    """Roadmap gate 0 -> 1: the demo must keep ranking candidates like gold accuracy,
    under both reward definitions, without refitting."""
    m1, m2 = run_demo(print_fn=None)
    for m in (m1, m2):
        order = sorted(m["results"], key=lambda n: -m["results"][n]["value"])
        assert order == ["v2-fewshot", "v1-baseline", "v3-cheap"]
        assert m["calibration"]["trusted"]
        assert m["calibration"]["rank_agreement_kendall_tau"] == 1.0
    assert m1["reward_def"]["version"] == REWARD_V1.version
    assert m2["reward_def"]["version"] == REWARD_V2.version
    assert m1["estimator"] == m2["estimator"]


def test_aa_same_quality_candidate_is_not_better_than_logged_policy():
    """A/A guard: a candidate exactly as accurate as production must not look better.

    Checked on the PPI delta, which is what the gate uses. The raw delta is biased by
    the estimator (about +0.09 here) and must never decide a release on its own."""
    sc = Scenario()
    aa = [Candidate(f"aa{i}", predict_fn=sc.model(f"aa{i}", 0.75)) for i in range(8)]
    gold = {r.id: sc.truth[r.input] for r in random.Random(5).sample(sc.logs, 150)}
    for rw in (REWARD_V1, REWARD_V2):
        r = Evaluator(DEMO_LABELS, KNNEstimator(k=15)).run(
            aa, sc.logs, rw, n_sample=400, gold_labels=gold)["results"]
        assert not [n for n, v in r.items() if v["ppi"]["ci95"][0] > 0]  # gate would pass none
        assert abs(sum(v["ppi"]["delta"] for v in r.values()) / len(r)) < 0.05


def test_gold_labels_are_inputs_and_must_be_settled_logs(make_record):
    run = lambda **kw: Evaluator(LABELS, KNNEstimator()).run(
        [Candidate("c", predict_fn=lambda x: "billing")], _logs(make_record), RD, n_sample=2, **kw)
    with pytest.raises(ValueError, match="not settled logs"):
        run(gold_labels={"r4": "account"})  # r4 is pending
    with pytest.raises(ValueError, match="at least 10 labeled"):
        run(gold_labels={"r0": "billing"})


def test_trusted_looks_at_the_size_of_delta_too():
    """The right order is not enough: an estimator that is off by a lot must not be called trusted."""
    sc = Scenario()

    class Rosy(KNNEstimator):
        def predict(self, x, y, ctx, rewards):
            return super().predict(x, y, ctx, rewards) + 0.8

    cands = [Candidate("good", predict_fn=sc.model("good", 0.9)), Candidate("bad", predict_fn=sc.model("bad", 0.4))]
    logs = sc.logs[:600]
    gold = {r.id: sc.truth[r.input] for r in random.Random(1).sample(logs, 150)}
    gold_set = [(r.input, sc.truth[r.input]) for r in logs[:100]]
    m = Evaluator(DEMO_LABELS, Rosy()).run(cands, logs, REWARD_V1, n_sample=200, gold_labels=gold, gold_set=gold_set)
    assert m["calibration"]["rank_agreement_kendall_tau"] == 1.0
    assert m["calibration"]["delta_off"] and not m["calibration"]["trusted"]
    assert {n: r["decision"] for n, r in m["results"].items()} == {"good": "pass", "bad": "fail"}


def test_diff_shows_inputs_and_results(tmp_path, make_record, capsys):
    from rubricless.cli import main
    ev = Evaluator(LABELS, KNNEstimator(), registry=RunRegistry(tmp_path))
    keep, change = Candidate("keep", predict_fn=lambda x: "billing"), Candidate("change", predict_fn=lambda x: "billing")
    a = ev.run([keep, change], _logs(make_record), RD, n_sample=4)
    change = Candidate("change", system_prompt="new", predict_fn=lambda x: "account")
    b = ev.run([keep, change, Candidate("extra", predict_fn=lambda x: "account")], _logs(make_record), RD, n_sample=4)
    assert main(["diff", a["run_id"], b["run_id"], "--runs-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "keep: the same" in out and "change (its prompt or model changed)" in out and "kinds.exact" in out
    assert f"extra: only in {b['run_id']}" in out and "candidates.change:" in out
    assert main(["diff", a["run_id"], a["run_id"], "--runs-dir", str(tmp_path)]) == 0
    assert "inputs: the same" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["diff", a["run_id"], "run-none", "--runs-dir", str(tmp_path)])


def test_mixed_policies_with_propensity_need_no_gold_labels():
    """Two policies served at random: the estimator's bias cancels for them, and an output that was never served shows as low overlap."""
    sc = Scenario()
    weak, strong, other = sc.model("weak", 0.5), sc.model("strong", 0.9), lambda x: "never"
    rng, logs = random.Random(3), []
    for r in sc.logs[:900]:
        a, b, pick = weak(r.input), strong(r.input), rng.random() < 0.6
        out = a if pick else b
        sig = {"accepted": True} if out == sc.truth[r.input] else {"override": True, "corrected_output": sc.truth[r.input]}
        logs.append(r.model_copy(update={"output": out, "signals": sig, "signal_status": "final",
                                         "propensity": 1.0 if a == b else 0.6 if pick else 0.4}))

    class Rosy(KNNEstimator):  # off by a lot, and it must not matter
        def predict(self, x, y, ctx, rewards):
            return 1.0

    cands = [Candidate("weak", predict_fn=weak), Candidate("strong", predict_fn=strong), Candidate("other", predict_fn=other)]
    run = lambda ls: Evaluator(DEMO_LABELS, Rosy()).run(cands, ls, RD, n_sample=900)["results"]
    r = run(logs)
    right = lambda f: 2 * sum(f(x.input) == sc.truth[x.input] for x in logs) / len(logs) - 1
    mix = 0.6 * right(weak) + 0.4 * right(strong)
    for name, f in (("weak", weak), ("strong", strong)):
        assert r[name]["dr"]["ci95"][0] <= right(f) - mix <= r[name]["dr"]["ci95"][1]
        assert 0.9 < r[name]["dr"]["overlap"] < 1.1
    assert (r["weak"]["decision"], r["strong"]["decision"]) == ("fail", "pass")
    assert r["other"]["dr"]["overlap"] == 0 and r["other"]["decision"] is None
    one_policy = run([x.model_copy(update={"propensity": 1.0}) for x in logs])
    assert one_policy["strong"]["dr"] is None and one_policy["strong"]["decision"] is None


def test_paid_predictions_survive_an_error(tmp_path):
    import json
    import threading

    class Client:
        name = "fake"

        def __init__(self):
            self.asked, self.lock, self.down = 0, threading.Lock(), True

        def complete(self, system, user):
            with self.lock:
                self.asked += 1
                if self.down and self.asked > 20:
                    raise OSError("down")
            return "a"

    logs = [LogRecord(id=str(i), input=f"q{i}", output="a", policy_version="v", signals={"accepted": True}, signal_status="final",
                      timestamp="2026-01-01T00:00:00") for i in range(60)]
    client, path = Client(), tmp_path / "cache.json"
    run = lambda: Evaluator(["a", "b"], KNNEstimator(), cache_path=str(path)).run([Candidate("c", client=client)], logs, RewardDef({"accepted": 1}), n_sample=50)
    with pytest.raises(OSError):
        run()
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 20
    client.down, client.asked = False, 0
    run()
    assert client.asked == 30
