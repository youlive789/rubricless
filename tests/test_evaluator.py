from rubricless import Candidate, Evaluator, KNNEstimator, RewardDef, RunRegistry
from rubricless.demo import REWARD_V1, REWARD_V2, run_demo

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
