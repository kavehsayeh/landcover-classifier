import numpy as np
import pytest

from landcover.classes import IGNORE_INDEX
from landcover.training import leakage

SIZE = 256


def _grid(n, block_chips=10):
    """n x n chips of 256 m; every other block of block_chips x block_chips is validation."""
    val, train = [], []
    for i in range(n):
        for j in range(n):
            row = {"park": "NOCA", "row": i * SIZE, "col": j * SIZE,
                   "x": j * SIZE + SIZE / 2, "y": i * SIZE + SIZE / 2}
            is_val = (i // block_chips) % 2 and (j // block_chips) % 2
            (val if is_val else train).append(row)
    return val, train


def test_distances_match_brute_force():
    rng = np.random.default_rng(0)
    cells = rng.permutation(400)
    corners = np.stack([cells // 20, cells % 20], 1) * SIZE
    val, train = corners[:30], corners[30:42]
    got = leakage.cell_distances(val, train, SIZE)
    y, x = np.mgrid[4:SIZE:8, 4:SIZE:8].astype(float)
    for chip, d in zip(val, got):
        r, c = y + chip[0], x + chip[1]
        every = [np.hypot(np.maximum(np.maximum(t[0] - r, r - t[0] - SIZE), 0),
                          np.maximum(np.maximum(t[1] - c, c - t[1] - SIZE), 0)) for t in train]
        assert np.allclose(d, np.min(every, axis=0))


def test_edge_rings():
    ring = leakage.edge_rings(SIZE)
    assert ring[0, 30] == ring[30, 255] == ring[7, 7] == 0 and ring[8, 8] == 1 and ring.max() == 15


def test_tally_counts_labelled_pixels_and_errors():
    val, train = _grid(4, block_chips=1)
    tally = leakage.LeakageTally(val, train, SIZE, 1.0, block_m=256)
    label = np.zeros((SIZE, SIZE), np.int64)
    label[:, :16] = IGNORE_INDEX
    pred = label.copy()
    pred[0, 20:25] = 3
    tally.add(0, label, pred)
    assert tally.pixels.sum() == SIZE * 240 and tally.errors.sum() == 5
    assert tally.pixels[1:].sum() == 0  # only the first chip's block
    assert tally.errors[0, 0, 0, 0] == 5  # nearest bin, class 0, outermost ring


def test_park_without_training_chips_is_rejected():
    val, train = _grid(4, block_chips=1)
    with pytest.raises(ValueError, match="no training chips"):
        leakage.LeakageTally([{**val[0], "park": "MORA"}], train, SIZE, 1.0, 256)


@pytest.mark.parametrize("leak", [0.0, 0.10])
def test_fit_recovers_leakage_and_ignores_chip_edges(leak):
    val, train = _grid(40)
    tally = leakage.LeakageTally(val, train, SIZE, 1.0, block_m=2560)
    rng = np.random.default_rng(1)
    pixels = np.zeros_like(tally.pixels)
    errors = np.zeros_like(pixels)
    ring = leakage.edge_rings(SIZE)[::8, ::8]
    near = np.isin(tally.bins, (0, 1, 2))  # within 128 m of training data
    cls = rng.integers(0, 2, tally.bins.shape)
    block = np.array(tally.block)[:, None, None]
    # Error depends on class, chip edge and block, and drops by `leak` near training chips
    rate = 0.3 + 0.2 * cls + 0.2 * (ring == 0) + 0.02 * block - leak * near
    where = (np.broadcast_to(block, cls.shape), tally.bins, cls, np.broadcast_to(ring, cls.shape))
    np.add.at(pixels, where, 64)
    np.add.at(errors, where, rng.binomial(64, rate))
    result = leakage.fit(pixels, errors, n_boot=100)
    assert np.allclose(result.difference[:3], -leak, atol=0.01)
    assert np.allclose(result.difference[3:7], 0, atol=0.01)
    share = result.pixels[:3].sum() / result.pixels.sum()
    assert result.inflation == pytest.approx(leak * share, abs=0.005)
    if not leak:  # the raw rates suggest a distance effect that is only the chip edges
        assert result.raw_error[0] - result.raw_error[6] > 0.02
