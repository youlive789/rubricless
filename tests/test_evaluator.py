import pytest

from rubricless import Candidate, Evaluator, KNNEstimator, RewardDef, RunRegistry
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
    """A/A guard: a candidate exactly as accurate as production must not look
    better. Before the gold/KNN fixes it scored about +0.17 over production."""
    sc = Scenario()
    aa = [Candidate(f"aa{i}", predict_fn=sc.model(f"aa{i}", 0.75)) for i in range(8)]
    for rw in (REWARD_V1, REWARD_V2):
        r = Evaluator(DEMO_LABELS, KNNEstimator(k=15)).run(aa, sc.logs, rw, n_sample=400)["results"]
        assert not [n for n, v in r.items() if v["delta_ci95"][0] > 0]  # gate would pass none
        # ponytail: residual estimator bias +0.02~0.04 remains; PPI (phase 1) must bring it to ~0
        assert sum(v["delta"] for v in r.values()) / len(r) < 0.07
