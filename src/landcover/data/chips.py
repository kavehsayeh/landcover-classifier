"""Cut aligned image / elevation / label chips on the imagery grid.

Pass 1 reads only the labels (decimated) to find usable chips and their class mix, assigns each
chip to a split (held-out parks are all test; other parks go to train/val by spatial block), and picks a class-balanced subset. Pass 2 reads the
imagery, labels and DEM for the chosen chips and writes one compressed .npz per chip.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from landcover.classes import CLASSES, IGNORE_INDEX

N_CLASSES = len(CLASSES)


@dataclass
class ChipConfig:
    size_px: int = 256
    min_valid_fraction: float = 0.5  # share of labelled (non-255) pixels a chip needs
    max_nodata_fraction: float = 0.1  # share of all-zero imagery pixels a chip may have
    test_parks: tuple[str, ...] = ()  # parks held out entirely as the test set
    block_m: float = 2560.0  # side of the spatial blocks that are kept in one split
    val_fraction: float = 0.15
    test_fraction: float = 0.0  # share of blocks in the other parks also sent to test
    keep_fraction: float = 1.0  # share of usable train and val chips to write
    test_keep_fraction: float = 1.0  # share of usable test chips to write
    balance_power: float = 0.5  # 0 = uniform sampling, 1 = weight by inverse class frequency
    seed: int = 0


@dataclass
class Chip:
    park: str
    row: int
    col: int
    x: float
    y: float
    split: str
    valid_fraction: float
    counts: np.ndarray = field(repr=False)

    @property
    def chip_id(self) -> str:
        return f"{self.park}_{self.row:06d}_{self.col:06d}"


def assign_split(park: str, x: float, y: float, cfg: ChipConfig) -> str:
    """Pick a chip's split.

    Every chip in a held-out park is test. Elsewhere the split is chosen per spatial block, by a
    deterministic hash, so all chips in a block share a split.
    """
    if park in cfg.test_parks:
        return "test"
    bx, by = int(x // cfg.block_m), int(y // cfg.block_m)
    digest = hashlib.sha1(f"{park}:{bx}:{by}:{cfg.seed}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    if u < cfg.test_fraction:
        return "test"
    if u < cfg.test_fraction + cfg.val_fraction:
        return "val"
    return "train"


def _aligned(src: rasterio.DatasetReader, like: rasterio.DatasetReader, resampling: Resampling,
             nodata: float) -> WarpedVRT:
    return WarpedVRT(src, crs=like.crs, transform=like.transform, width=like.width,
                     height=like.height, resampling=resampling, nodata=nodata)


def plan_chips(park: str, imagery_path: Path, labels_path: Path, cfg: ChipConfig) -> list[Chip]:
    """Pass 1: list chips with enough labelled pixels, with class counts and split."""
    step = max(1, cfg.size_px // 64)
    small = cfg.size_px // step
    chips: list[Chip] = []
    with rasterio.open(imagery_path) as img, rasterio.open(labels_path) as lab, \
            _aligned(lab, img, Resampling.nearest, IGNORE_INDEX) as vrt:
        for row in range(0, img.height - cfg.size_px + 1, cfg.size_px):
            for col in range(0, img.width - cfg.size_px + 1, cfg.size_px):
                # Select subblock of raster
                window = Window(col, row, cfg.size_px, cfg.size_px)
                # Look at present class labels (downsampled)
                labels = vrt.read(1, window=window, out_shape=(small, small),
                                  resampling=Resampling.nearest)
                # Drop block with too many missing/ignored labels
                valid = labels != IGNORE_INDEX
                frac = float(valid.mean())
                if frac < cfg.min_valid_fraction:
                    continue
                # Count number of labels present, store subblock in a chip, and assign to test split
                counts = np.bincount(labels[valid], minlength=N_CLASSES)[:N_CLASSES]
                x, y = img.xy(row + cfg.size_px / 2, col + cfg.size_px / 2)
                chips.append(Chip(park, row, col, x, y, assign_split(park, x, y, cfg), frac, counts))
    return chips


def select_chips(chips: list[Chip], cfg: ChipConfig) -> list[Chip]:
    """Keep cfg.keep_fraction of train and val, and cfg.test_keep_fraction of test.

    Train chips are sampled with weights that favour rare classes; val and test are sampled
    uniformly so their class mix stays representative.
    """
    rng = np.random.default_rng(cfg.seed)
    kept: list[Chip] = []
    for split in ("train", "val", "test"):
        group = [c for c in chips if c.split == split]
        fraction = cfg.test_keep_fraction if split == "test" else cfg.keep_fraction
        if fraction >= 1.0:
            kept.extend(group)
            continue
        n = round(fraction * len(group))
        if n == 0:
            continue
        if split == "train":
            counts = np.stack([c.counts for c in group]).astype(np.float64)
            fractions = counts / counts.sum(axis=1, keepdims=True)
            class_freq = counts.sum(axis=0) / counts.sum()
            rarity = np.where(class_freq > 0, class_freq, 1.0) ** -cfg.balance_power
            weights = fractions @ rarity
            p = weights / weights.sum()
        else:
            p = None
        idx = rng.choice(len(group), size=n, replace=False, p=p)
        kept.extend(group[i] for i in sorted(idx))
    return kept


def write_chips(chips: list[Chip], imagery_path: Path, labels_path: Path, dem_path: Path,
                out_dir: Path, cfg: ChipConfig) -> list[dict]:
    """Pass 2: write chips as .npz with image (C,H,W uint8), dem (H,W float32 m),
    label (H,W uint8) and wetland (H,W uint8, 0/1 or 255 = unknown). Returns index rows for the
    written chips."""
    rows = []
    with rasterio.open(imagery_path) as img, rasterio.open(labels_path) as lab, \
            rasterio.open(dem_path) as dem, \
            _aligned(lab, img, Resampling.nearest, IGNORE_INDEX) as lab_vrt, \
            _aligned(dem, img, Resampling.bilinear, np.nan) as dem_vrt:
        for chip in chips:
            window = Window(chip.col, chip.row, cfg.size_px, cfg.size_px)
            image = img.read(window=window)
            # Toss chips that have too much missing data (near edges of mosaic)
            nodata = float((image == 0).all(axis=0).mean())
            if nodata > cfg.max_nodata_fraction:
                continue
            label, wetland = lab_vrt.read((1, 2), window=window)
            elevation = dem_vrt.read(1, window=window).astype(np.float32)
            # Toss chips with missing elevation data. Label points with missing imagery with the ignore index.
            if np.isnan(elevation).any():
                continue
            empty = (image == 0).all(axis=0)
            label[empty] = IGNORE_INDEX
            wetland[empty] = IGNORE_INDEX
            # Save the resulting chip, wth metadata in rows.
            path = out_dir / chip.split / f"{chip.chip_id}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, image=image, dem=elevation, label=label, wetland=wetland)
            counts = np.bincount(label[label != IGNORE_INDEX], minlength=N_CLASSES)[:N_CLASSES]
            rows.append({
                "chip_id": chip.chip_id, "park": chip.park, "split": chip.split,
                "path": str(path.relative_to(out_dir)), "row": chip.row, "col": chip.col,
                "x": round(chip.x, 1), "y": round(chip.y, 1),
                "valid_fraction": round(float((label != IGNORE_INDEX).mean()), 4),
                **{f"n_{i}": int(n) for i, n in enumerate(counts)},
            })
    return rows


def write_index(rows: list[dict], path: Path) -> None:
    """Write (or replace) the chip index CSV, keeping rows from other parks."""
    parks = {r["park"] for r in rows}
    existing = []
    if path.exists():
        with open(path, newline="") as f:
            existing = [r for r in csv.DictReader(f) if r["park"] not in parks]
    all_rows = existing + rows
    if not all_rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
