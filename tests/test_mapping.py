import numpy as np
import pytest

from landcover.classes import IGNORE_INDEX
from landcover.mapping import assemble, majority


def test_majority_votes_ties_and_masked():
    x = np.zeros((8, 8), np.uint8)
    x[:4, :4] = 5
    x[0, 0] = 2                    # outvoted
    x[:4, 4:] = IGNORE_INDEX
    x[0, 4:] = 3                   # 4 of 16 labelled: too few
    x[4:, :4] = 7
    x[4:6, :4] = 1                 # 8 against 8: the lower id
    x[4:6, 4:] = IGNORE_INDEX      # exactly half labelled is enough
    assert majority(x, 4).tolist() == [[5, IGNORE_INDEX], [1, 0]]


def test_assemble_places_chips_and_counts_pixels():
    rows = [{"row": "16", "col": "24", "v": 1}, {"row": "24", "col": "8", "v": 6}]

    def read(row):
        return [np.full((8, 8), row["v"], np.uint8), np.full((8, 8), IGNORE_INDEX, np.uint8)]

    maps, counts, origin = assemble(rows, read, 2, chip_px=8, cell=4)
    assert origin == (16, 8) and maps.shape == (2, 4, 6)
    assert (maps[0, :2, 4:] == 1).all() and (maps[0, 2:, :2] == 6).all()
    assert (maps[0] != IGNORE_INDEX).sum() == 8 and (maps[1] == IGNORE_INDEX).all()
    assert counts[0, 1] == counts[0, 6] == 64 and counts[1].sum() == 0


def test_assemble_rejects_bad_grids():
    with pytest.raises(ValueError):
        assemble([{"row": 3, "col": 0}], lambda r: [], 1, chip_px=8, cell=4)
    with pytest.raises(ValueError):
        assemble([{"row": 0, "col": 0}], lambda r: [], 1, chip_px=8, cell=3)
