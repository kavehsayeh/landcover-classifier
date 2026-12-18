from landcover.classes import CLASSES, IGNORE_INDEX, load_crosswalk


def test_crosswalk_covers_all_units():
    units = load_crosswalk()
    assert len(units) == 67


def test_every_class_is_used():
    used = {u.class_id for u in load_crosswalk().values()}
    assert set(range(len(CLASSES))) <= used


def test_masked_groups_are_ignored():
    for u in load_crosswalk().values():
        if "(mask)" in u.lifeform_group:
            assert u.class_id == IGNORE_INDEX


def test_wetland_flag_kept():
    units = load_crosswalk()
    assert units["B31"].is_wetland
    assert not units["B32"].is_wetland
