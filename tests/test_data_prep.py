import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform

from landcover.classes import IGNORE_INDEX, load_crosswalk
from landcover.data import chips as chipping
from landcover.data.dem import build_dem, snap_bounds, tiles_for_bounds
from landcover.data.labels import build_luts, remap_raster

CRS = "EPSG:26910"


def _write(path, data, transform, nodata=None):
    data = data if data.ndim == 3 else data[None]
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[1], width=data.shape[2],
                       count=data.shape[0], dtype=data.dtype, crs=CRS, transform=transform,
                       nodata=nodata) as dst:
        dst.write(data)
    return path


def test_tiles_for_bounds():
    assert tiles_for_bounds(-121.9, 46.7, -121.5, 47.0) == ["n47w122"]
    assert sorted(tiles_for_bounds(-122.2, 46.5, -121.5, 47.2)) == [
        "n47w122", "n47w123", "n48w122", "n48w123"]


def test_snap_bounds_grows_to_cell_edges():
    grid = from_origin(-122.0, 47.0, 0.25, 0.25)
    assert snap_bounds((-121.9, 46.1, -121.3, 46.6), grid) == (-122.0, 46.0, -121.25, 46.75)
    aligned = (-121.75, 46.25, -121.5, 46.5)
    assert snap_bounds(aligned, grid) == aligned


def test_dem_is_not_shifted(tmp_path, monkeypatch):
    # Two overlapping tiles on one lattice, holding a plane that counts cells from (-121, 47).
    # Bilinear resampling is exact on a plane, so any error is a shift, in units of a DEM cell.
    res, n, overlap = 1 / 1200, 1200, 6
    for name, west in (("n47w122", -122.0), ("n47w121", -121.0)):
        x0 = west - overlap * res
        col, row = np.meshgrid(np.arange(n + 2 * overlap) + 0.5, np.arange(n + 2 * overlap) + 0.5)
        plane = (x0 + 121.0) / res + col + 10 * (row - overlap)
        with rasterio.open(tmp_path / f"{name}.tif", "w", driver="GTiff", height=plane.shape[0],
                           width=plane.shape[1], count=1, dtype="float32", crs="EPSG:4269",
                           transform=from_origin(x0, 47.0 + overlap * res, res, res),
                           nodata=-999999.0) as dst:
            dst.write(plane.astype(np.float32), 1)
    real_open = rasterio.open
    monkeypatch.setattr(rasterio, "open", lambda path, *args, **kwargs: real_open(
        str(path).removeprefix("/vsicurl/"), *args, **kwargs))

    for shift in (0, 31, 62):  # different positions of the reference relative to the DEM cells
        grid = from_origin(649000 + shift, 5170000 + shift, 30, 30)
        ref = _write(tmp_path / "ref.tif", np.zeros((200, 200), np.uint8), grid)
        out = build_dem(ref, tmp_path / "dem.tif", str(tmp_path / "{tile}.tif"))
        with rasterio.open(out) as ds:
            got = ds.read(1)
        cols, rows = np.meshgrid(np.arange(200), np.arange(200))
        xs, ys = rasterio.transform.xy(grid, rows.ravel(), cols.ravel())
        lon, lat = map(np.array, transform(CRS, "EPSG:4269", xs, ys))
        assert lon.min() < -121 < lon.max()  # the reference spans both tiles
        want = (lon + 121.0) / res + 10 * (47.0 - lat) / res
        # GDAL's approximate transform leaves up to 0.08 here; unsnapped bounds give errors above 1
        assert np.abs(got.ravel() - want).max() < 0.2


def test_luts_and_remap(tmp_path):
    units = load_crosswalk()
    vat = {1: "B31", 2: "C20", 3: "M90"}
    class_lut, wet_lut = build_luts(vat, units)
    assert class_lut[1] == 1 and wet_lut[1] == 1  # broadleaf riparian, wetland
    assert class_lut[2] == 0 and wet_lut[2] == 0  # conifer
    assert class_lut[3] == IGNORE_INDEX           # masked
    assert class_lut[0] == IGNORE_INDEX           # nodata
    src = _write(tmp_path / "veg.tif", np.array([[0, 1], [2, 3]], np.uint8),
                 from_origin(500000, 5200000, 3, 3), nodata=0)
    out = remap_raster(src, class_lut, wet_lut, tmp_path / "labels.tif")
    with rasterio.open(out) as ds:
        assert ds.read(1).tolist() == [[255, 1], [0, 255]]
        assert ds.read(2).tolist() == [[255, 1], [0, 0]]  # masked units keep their flag


def test_unknown_code_rejected():
    with pytest.raises(KeyError):
        build_luts({1: "ZZZ"}, load_crosswalk())


def test_split_is_deterministic_and_blocky():
    cfg = chipping.ChipConfig()
    a = chipping.assign_split("MORA", 1000.0, 1000.0, cfg)
    assert a == chipping.assign_split("MORA", 1000.0, 1000.0, cfg)
    assert a == chipping.assign_split("MORA", 2000.0, 2500.0, cfg)  # same 2560 m block
    splits = [chipping.assign_split("MORA", x * 2560.0, 0.0, cfg) for x in range(2000)]
    assert 0.8 < splits.count("train") / len(splits) < 0.9  # 15% val, no test by default
    assert "test" not in splits


def test_held_out_park_is_all_test():
    cfg = chipping.ChipConfig(test_parks=("MORA",))
    points = [(x * 2560.0, y * 2560.0) for x in range(30) for y in range(30)]
    assert {chipping.assign_split("MORA", x, y, cfg) for x, y in points} == {"test"}
    other = {chipping.assign_split("OLYM", x, y, cfg) for x, y in points}
    assert other == {"train", "val"}


def test_end_to_end_chips(tmp_path):
    # 1 m imagery, 3 m labels, 3 m DEM over the same 768 m x 768 m square
    size = 768
    rng = np.random.default_rng(0)
    image = rng.integers(1, 255, (4, size, size), dtype=np.uint8)
    image[:, :256, :256] = 0  # one empty chip
    image[:, 256:266, 256:512] = 0  # a strip of missing imagery, small enough to keep its chip
    img = _write(tmp_path / "img.tif", image, from_origin(500000, 5200000, 1, 1))
    labels = np.zeros((2, size // 3, size // 3), np.uint8)
    labels[0] = 0  # conifer
    labels[0, :, 170:] = 7  # water on the right
    labels[0, 170:, :85] = IGNORE_INDEX  # bottom-left chip unlabelled
    lab = _write(tmp_path / "labels.tif", labels, from_origin(500000, 5200000, 3, 3), IGNORE_INDEX)
    dem = _write(tmp_path / "dem.tif", np.full((size // 3, size // 3), 1200.0, np.float32),
                 from_origin(500000, 5200000, 3, 3))

    cfg = chipping.ChipConfig(val_fraction=0, test_fraction=0)
    planned = chipping.plan_chips("TEST", img, lab, cfg)
    assert len(planned) == 8  # 9 chips minus the unlabelled one
    rows = chipping.write_chips(planned, img, lab, dem, tmp_path / "chips", cfg)
    assert len(rows) == 7  # minus the empty-imagery one
    chipping.write_index(rows, tmp_path / "chips" / "index.csv")

    npz = np.load(tmp_path / "chips" / rows[0]["path"])
    assert npz["image"].shape == (4, 256, 256) and npz["image"].dtype == np.uint8
    assert npz["label"].shape == (256, 256)
    assert np.allclose(npz["dem"], 1200.0)
    right = np.load(tmp_path / "chips" / "train" / "TEST_000000_000512.npz")
    assert (right["label"] == 7).all()
    gap = np.load(tmp_path / "chips" / "train" / "TEST_000256_000256.npz")
    for name in ("label", "wetland"):  # both are unknown where there is no imagery
        assert (gap[name][:10] == IGNORE_INDEX).all() and (gap[name][10:] != IGNORE_INDEX).all()


def test_select_chips_balances_train():
    cfg = chipping.ChipConfig(keep_fraction=0.1, seed=1)
    common = [chipping.Chip("P", i, 0, 0, 0, "train", 1.0, np.array([100, 0, 0, 0, 0, 0, 0, 0]))
              for i in range(900)]
    rare = [chipping.Chip("P", i, 1, 0, 0, "train", 1.0, np.array([0, 0, 0, 0, 0, 0, 100, 0]))
            for i in range(100)]
    kept = chipping.select_chips(common + rare, cfg)
    assert len(kept) == 100
    share_rare = sum(c.col == 1 for c in kept) / len(kept)
    assert share_rare > 0.2  # rare class is 10% of chips but oversampled


def test_test_split_kept_in_full():
    cfg = chipping.ChipConfig(keep_fraction=0.33, test_keep_fraction=1.0)
    counts = np.array([100, 0, 0, 0, 0, 0, 0, 0])
    chips = [chipping.Chip("P", i, 0, 0, 0, s, 1.0, counts)
             for s in ("train", "val", "test") for i in range(300)]
    kept = chipping.select_chips(chips, cfg)
    by_split = {s: sum(c.split == s for c in kept) for s in ("train", "val", "test")}
    assert by_split == {"train": 99, "val": 99, "test": 300}
