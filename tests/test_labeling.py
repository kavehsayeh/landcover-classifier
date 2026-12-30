import json

import numpy as np
import pytest

from landcover.classes import CLASSES, IGNORE_INDEX
from landcover.labeling.page import build_page
from landcover.labeling.points import (
    MARGIN_PX,
    MIN_PER_PATTERN,
    agreement_pattern,
    allocate,
    pattern_shares,
    select_points,
    tally_chip,
)
from landcover.labeling.scoring import describe, score

SAME, MAP_ALONE, FIRST_ALONE, SECOND_ALONE, ALL_DIFFER = (
    (0, 0, 0), (0, 1, 1), (0, 1, 0), (0, 0, 2), (0, 1, 2))
RATERS = ["map", "unet", "clay"]


def _chip(rng, share, size=64):
    label = np.zeros((size, size), np.uint8)
    pred = np.where(rng.random((size, size)) < share, 1, 0)
    return label, [pred]


def test_agreement_patterns():
    assert agreement_pattern("aaa") == SAME and agreement_pattern("abb") == MAP_ALONE
    assert agreement_pattern("aba") == FIRST_ALONE and agreement_pattern("aab") == SECOND_ALONE
    assert agreement_pattern("abc") == ALL_DIFFER
    assert [describe(p, RATERS) for p in (SAME, MAP_ALONE, FIRST_ALONE, SECOND_ALONE, ALL_DIFFER)] \
        == ["all agree", "map alone", "unet alone", "clay alone", "all differ"]


def test_tally_ignores_masked_and_border_pixels():
    label = np.zeros((64, 64), np.uint8)
    unet, clay = np.zeros((2, 64, 64), np.uint8)
    unet[:MARGIN_PX] = 5            # differs, but too close to the border
    unet[30, 30:35] = 5
    clay[30, 31:33] = 5
    clay[30, 33] = 6
    clay[40, 40] = 7
    label[30, 34] = IGNORE_INDEX    # masked
    t = tally_chip(7, label, [unet, clay], np.random.default_rng(0))
    assert t.counts == {SAME: 32 * 32 - 6, FIRST_ALONE: 1, MAP_ALONE: 2, ALL_DIFFER: 1,
                        SECOND_ALONE: 1}
    assert t.picks[FIRST_ALONE].answers == (0, 5, 0) and t.picks[FIRST_ALONE].col == 30
    assert t.picks[ALL_DIFFER].answers == (0, 5, 6) and t.picks[MAP_ALONE].answers == (0, 5, 5)
    assert (t.picks[SECOND_ALONE].row, t.picks[SECOND_ALONE].col) == (40, 40)
    assert pattern_shares([t])[MAP_ALONE] == pytest.approx(2 / 1023)


def test_near_edge_flag():
    label = np.zeros((64, 64), np.uint8)
    label[:, 32:] = 1
    pred = np.full((64, 64), 7)
    rng = np.random.default_rng(0)
    for _ in range(50):
        c = tally_chip(0, label, [pred], rng).picks[0, 1]
        assert c.near_edge == (32 - 6 <= c.col < 32 + 6)


def test_allocation_is_proportional_with_a_floor():
    shares = {SAME: 0.85, MAP_ALONE: 0.08, FIRST_ALONE: 0.04, SECOND_ALONE: 0.029, ALL_DIFFER: 0.001}
    got = allocate(shares, 300, 100)
    assert got[SAME] == 100 and got[ALL_DIFFER] == MIN_PER_PATTERN
    assert sum(got.values()) == 400
    assert got[MAP_ALONE] == pytest.approx(280 * 0.08 / 0.149, abs=1)
    assert got[FIRST_ALONE] == pytest.approx(280 * 0.04 / 0.149, abs=1)
    assert allocate({SAME: 1.0}, 300, 100) == {SAME: 100}
    assert sum(allocate(shares, 10, 5).values()) == 15


def test_points_favour_chips_with_more_disagreement_and_never_share_a_chip():
    rng = np.random.default_rng(0)
    tallies = [tally_chip(i, *_chip(rng, 0.5 if i < 100 else 0.05), rng) for i in range(200)]
    points = select_points(tallies, {(0, 0): 40, (0, 1): 40}, rng)
    differ = [p for p in points if p.answers[0] != p.answers[1]]
    assert len(points) == 80 and len(differ) == 40
    assert len({p.chip for p in points}) == 80
    assert sum(p.chip < 100 for p in differ) > 30
    kinds = [p.answers[0] != p.answers[1] for p in points]
    assert kinds != sorted(kinds, reverse=True)  # shuffled


def test_page_has_the_points_but_no_answers():
    pts = [{"id": "0001", "row": 3, "col": 4, "elevation_m": 1, "slope_deg": 2, "latlon": None}]
    html = build_page("demo</script>", pts)
    assert "/*DATA*/null" not in html and '"id": "0001"' in html
    assert "demo</script>" not in html


A, B, C = CLASSES[0], CLASSES[3], CLASSES[5]


def _key(groups):
    """groups: (how many, map, unet, clay, truth or None, near edge)"""
    key, labels = [], {}
    for n, m, u, c, truth, edge in groups:
        for _ in range(n):
            pid = str(len(key))
            key.append({"id": pid, "map": m, "unet": u, "clay": c, "near_edge": edge})
            if truth:
                labels[pid] = truth
    return key, labels


def test_score_weights_each_pattern_by_its_share():
    key, labels = _key([
        (90, A, A, A, A, False), (10, A, A, A, B, False),   # all agree: 90% right
        (30, A, B, B, B, True), (20, A, B, B, A, False),    # map alone: models 60%, map 40%
        (30, A, B, A, B, False), (10, A, B, A, A, False),   # unet alone: unet 75%, others 25%
        (5, A, A, B, B, False), (15, A, A, B, A, False),    # clay alone: clay 25%, others 75%
        (10, A, B, A, None, False),                         # not labelled yet
    ])
    shares = {SAME: 0.8, MAP_ALONE: 0.1, FIRST_ALONE: 0.06, SECOND_ALONE: 0.04}
    r = score(key, labels, RATERS, shares)
    both = 0.8 * 0.9
    acc = {k: v["estimate"] for k, v in r["accuracy"].items()}
    assert acc["map"] == pytest.approx(both + 0.1 * 0.4 + 0.06 * 0.25 + 0.04 * 0.75)
    assert acc["unet"] == pytest.approx(both + 0.1 * 0.6 + 0.06 * 0.75 + 0.04 * 0.75)
    assert acc["clay"] == pytest.approx(both + 0.1 * 0.6 + 0.06 * 0.25 + 0.04 * 0.25)
    gaps = {(g["first"], g["second"]): g for g in r["gaps"]}
    assert list(gaps) == [("unet", "clay"), ("unet", "map"), ("clay", "map")]
    for (a, b), g in gaps.items():
        assert g["gap"]["estimate"] == pytest.approx(acc[a] - acc[b])
        assert g["gap"]["low"] < g["gap"]["estimate"] < g["gap"]["high"]
    assert gaps["unet", "clay"]["differ_share"] == pytest.approx(0.1)
    assert gaps["unet", "clay"]["gap"]["low"] > 0 and gaps["unet", "clay"]["gap"]["p"] < 0.01
    assert r["disputed_near_edge"]["points"] == 30
    assert r["disputed_near_edge"]["right"] == pytest.approx({"map": 0, "unet": 1, "clay": 1})
    assert r["by_answers"][0]["said"] == {"map": A, "unet": B, "clay": B}
    assert r["points_labelled"] == 210 and r["points_picked"] == 220
    json.dumps(r)


def test_unsure_points_shrink_their_pattern():
    # Half of the disputed ground can't be judged, so it is 1 part in 9 of what can be.
    key, labels = _key([(80, A, A, A, A, False), (10, A, B, B, B, False),
                        (10, A, B, B, "unsure", False)])
    r = score(key, labels, RATERS, {SAME: 0.8, MAP_ALONE: 0.2})
    assert r["accuracy"]["map"]["estimate"] == pytest.approx(8 / 9)
    assert r["skipped"] == {"unsure": 10, "bad_image": 0}
    # Ten out of ten is still not certainty.
    assert r["gaps"][1]["gap"]["high"] > r["gaps"][1]["gap"]["estimate"]


def test_score_with_labels_missing():
    key, labels = _key([(5, A, A, A, A, False), (5, A, B, B, None, False)])
    r = score(key, labels, RATERS, {SAME: 0.9, MAP_ALONE: 0.1})
    gaps = {(g["first"], g["second"]): g["gap"] for g in r["gaps"]}
    assert gaps["unet", "map"] is None and r["accuracy"]["map"] is None
    assert gaps["unet", "clay"]["estimate"] == 0  # they never differ
    assert score(key, {}, RATERS, {SAME: 0.9, MAP_ALONE: 0.1})["points_labelled"] == 0


def test_one_model_against_the_map():
    key = [{"id": str(i), "map": A, "unet": B if i < 40 else A, "near_edge": False}
           for i in range(60)]
    labels = {str(i): B if i < 30 else A for i in range(60)}
    r = score(key, labels, ["map", "unet"], {(0, 0): 0.8, (0, 1): 0.2})
    [g] = r["gaps"]
    assert (g["first"], g["second"]) == ("unet", "map")
    assert g["gap"]["estimate"] == pytest.approx(0.2 * (30 - 10) / 40)
