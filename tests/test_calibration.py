import random
from statistics import fmean

from rubricless import LabeledDelta, ppi_delta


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
