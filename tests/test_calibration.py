import random
from statistics import fmean

from rubricless import LabeledDelta, ppi_delta
from rubricless.calibration import decide


def _draw(rng, n, estimator_bias):
    """Logged output right 50%, candidate right 70%; right earns 0.7 on average, wrong -1."""
    out = []
    for _ in range(n):
        logged_ok, cand_ok = rng.random() < 0.5, rng.random() < 0.7
        logged = float(rng.random() < 0.7) if logged_ok else -1 + rng.gauss(0, 0.5)
        guess = (0.7 if cand_ok else -1.0) * 0.5 + estimator_bias + rng.gauss(0, 0.3)
        out.append(LabeledDelta(guess - logged, logged, logged_ok, cand_ok))
    return out


def test_ppi_corrects_a_biased_estimator_and_covers_the_truth():
    true_delta = (0.7 - 0.5) * 1.7
    rng = random.Random(0)
    raw, ppi, covered = [], [], 0
    for _ in range(100):
        data = _draw(rng, 300, estimator_bias=-0.4)
        raw.append(fmean(r.estimated for r in data))
        r = ppi_delta([d.estimated for d in data[100:]], data[:100], 200, rng)
        ppi.append(r["delta"])
        covered += r["ci95"][0] <= true_delta <= r["ci95"][1]
    assert abs(fmean(raw) - true_delta) > 0.3   # the problem
    assert abs(fmean(ppi) - true_delta) < 0.04  # the fix
    assert covered >= 88


def test_ppi_ignores_a_useless_estimator():
    rng = random.Random(0)
    data = [r._replace(estimated=rng.gauss(0, 1)) for r in _draw(rng, 300, 0)]
    assert ppi_delta([r.estimated for r in data[100:]], data[:100], 50, rng)["lambda"] < 0.2


def test_costs_stop_ppi_from_favouring_a_candidate_with_worse_mistakes():
    """Production's mistakes cost 1 or 3 equally often; the candidate errs less often, but always at cost 3."""
    rng, plain, costed, covered = random.Random(1), [], [], 0
    p_logged, p_cand, gap = 0.7, 0.75, 1.0
    true_delta = -gap * 3 * (1 - p_cand) + gap * 2 * (1 - p_logged)
    assert true_delta < 0
    for _ in range(100):
        data = []
        for _ in range(300):
            ok, cand_ok, cost = rng.random() < p_logged, rng.random() < p_cand, rng.choice([1.0, 3.0])
            logged = (1.0 if ok else 1.0 - gap * cost) + rng.gauss(0, 0.3)
            data.append(LabeledDelta(rng.gauss(0, 0.5), logged, ok, cand_ok, None, cost, 3.0))
        plain.append(ppi_delta([], [d._replace(logged_cost=1.0, candidate_cost=1.0) for d in data], 20, rng)["delta"])
        r = ppi_delta([], data, 200, rng)
        costed.append(r["delta"])
        covered += r["ci95"][0] <= true_delta <= r["ci95"][1]
    assert fmean(plain) > 0                          # looks better than production
    assert abs(fmean(costed) - true_delta) < 0.03    # it is worse
    assert covered >= 88


def test_decision_needs_the_corrected_interval():
    assert decide(None) is None
    assert [decide({"ci95": ci}) for ci in ([0.1, 0.2], [-0.1, 0.2], [-0.2, -0.1])] == ["pass", "undecided", "fail"]
