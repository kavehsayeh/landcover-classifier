import json

import numpy as np
import pytest

from landcover.classes import CLASSES, IGNORE_INDEX
from landcover.labeling.page import build_page
from landcover.labeling.points import MARGIN_PX, disagreement_rate, select_points, tally_chip
from landcover.labeling.scoring import score, sign_test, wilson


def _chip(rng, share, size=64):
    label = np.zeros((size, size), np.uint8)
    pred = np.where(rng.random((size, size)) < share, 1, 0)
    return label, pred


def test_tally_ignores_masked_and_border_pixels():
    label = np.zeros((64, 64), np.uint8)
    pred = np.zeros((64, 64), np.int64)
    pred[:MARGIN_PX] = 5            # differs, but too close to the border
    pred[30, 30:33] = 5             # three real disagreements
    label[30, 32] = IGNORE_INDEX    # one of them is masked
    t = tally_chip(7, label, pred, np.random.default_rng(0))
    assert (t.n_disagree, t.n_agree) == (2, 32 * 32 - 3)
    assert t.disagree.row == 30 and t.disagree.col in (30, 31)
    assert (t.disagree.map_class, t.disagree.model_class) == (0, 5)
    assert t.agree.map_class == t.agree.model_class == 0
    assert disagreement_rate([t]) == pytest.approx(2 / 1023)


def test_near_edge_flag():
    label = np.zeros((64, 64), np.uint8)
    label[:, 32:] = 1
    pred = np.full((64, 64), 9)
    rng = np.random.default_rng(0)
    for _ in range(50):
        c = tally_chip(0, label, pred, rng).disagree
        assert c.near_edge == (32 - 6 <= c.col < 32 + 6)


def test_points_favour_chips_with_more_disagreement_and_never_share_a_chip():
    rng = np.random.default_rng(0)
    tallies = [tally_chip(i, *_chip(rng, 0.5 if i < 100 else 0.05), rng) for i in range(200)]
    points = select_points(tallies, 40, 40, rng)
    differ = [p for p in points if p.map_class != p.model_class]
    assert len(points) == 80 and len(differ) == 40
    assert len({p.chip for p in points}) == 80
    assert sum(p.chip < 100 for p in differ) > 30
    kinds = [p.map_class != p.model_class for p in points]
    assert kinds != sorted(kinds, reverse=True)  # shuffled


def test_page_has_the_points_but_no_answers():
    pts = [{"id": "0001", "row": 3, "col": 4, "elevation_m": 1, "slope_deg": 2, "latlon": None}]
    html = build_page("demo</script>", pts)
    assert "/*DATA*/null" not in html and '"id": "0001"' in html
    assert "demo</script>" not in html
    assert "map_class" not in html and "model_class" not in html


def test_score():
    a, b, c = CLASSES[0], CLASSES[3], CLASSES[5]
    key, labels = [], {}

    def add(n, map_class, model_class, truth, edge=False):
        for _ in range(n):
            pid = str(len(key))
            key.append({"id": pid, "map_class": map_class, "model_class": model_class,
                        "near_edge": edge})
            if truth:
                labels[pid] = truth

    add(30, a, b, b, edge=True)  # model right
    add(10, a, b, a)             # map right
    add(10, a, b, c)             # neither
    add(5, a, b, "unsure")
    add(5, a, b, None)           # not labelled
    add(9, a, a, a)
    add(1, a, a, b)
    r = score(key, labels, disagreement_rate=0.2)
    assert r["disagreements"] == {"points": 50, "model_right": 30, "map_right": 10, "neither": 10}
    assert r["disagreements_near_edge"]["points"] == 30
    assert r["skipped"]["unsure"] == 5 and r["points_labelled"] == 65
    # 80% of the park agrees at 90% right; on the other 20% the model gets 60% and the map 20%.
    assert r["estimated_accuracy"]["model"] == pytest.approx(0.8 * 0.9 + 0.2 * 0.6)
    assert r["estimated_accuracy"]["map"] == pytest.approx(0.8 * 0.9 + 0.2 * 0.2)
    g = r["accuracy_gap"]
    assert g["model_minus_map"] == pytest.approx(0.08) and g["low"] > 0
    assert r["sign_test_p"] < 0.01
    assert r["by_pair"][0]["map_said"] == a and r["by_pair"][0]["points"] == 50
    json.dumps(r)


def test_score_with_nothing_labelled():
    r = score([{"id": "1", "map_class": "Water", "model_class": "Conifer", "near_edge": False}],
              {}, 0.1)
    assert r["disagreements"]["points"] == 0 and "accuracy_gap" not in r


def test_statistics():
    assert sign_test(5, 5) == 1.0
    assert sign_test(10, 0) == pytest.approx(2 / 1024)
    low, high = wilson(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3) and high == pytest.approx(0.5962, abs=1e-3)
