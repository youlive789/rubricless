from rubricless import RewardDef


def test_score_bool_and_numeric():
    rd = RewardDef({"accepted": 1, "override": -1, "edit_distance": -2})
    assert rd.score({"accepted": True}) == 1
    assert rd.score({"accepted": False}) == 0
    assert rd.score({"override": True, "corrected_output": "x"}) == -1
    assert rd.score({"edit_distance": 0.25}) == -0.5
    assert rd.score({}) == 0


def test_failure_and_explicit_none_weight():
    rd = RewardDef({"accepted": 1, "override": -1, "none": -0.5})
    assert rd.failure == -1
    assert rd.score({}) == -0.5


def test_version_tracks_weights_not_note():
    a = RewardDef({"accepted": 1}, note="a")
    b = RewardDef({"accepted": 1}, note="b")
    c = RewardDef({"accepted": 2})
    assert a.version == b.version
    assert a.version != c.version
