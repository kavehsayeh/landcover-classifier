"""PyTorch dataset over the chips written by scripts/prepare_data.py.

Each item is a dict of tensors:
  image   (C, H, W) float32, NAIP bands standardised with the Clay NAIP statistics
  terrain (T, H, W) float32, elevation and/or slope features, scaled to roughly unit range
  label   (H, W) int64, class ids 0-7 and IGNORE_INDEX (255)
  wetland (H, W) uint8 flag (0/1, 255 = unknown), kept for later analysis
  latlon  (4,) float32, sin/cos of the park's latitude and longitude (Clay metadata input)
  time    (4,) float32, sin/cos of acquisition week and hour (Clay metadata input)
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from landcover.classes import CLASSES

N_CLASSES = len(CLASSES)

# NAIP band statistics and centre wavelengths (micrometres) from Clay's configs/metadata.yaml.
# Using Clay's own statistics keeps the inputs in the distribution the encoder was pretrained on.
NAIP_STATS = {
    "red": (110.16, 47.23, 0.65),
    "green": (115.41, 39.82, 0.56),
    "blue": (98.15, 35.43, 0.48),
    "nir": (139.04, 49.86, 0.842),
}

# Approximate park centres (lat, lon). Clay's location encoding is coarse, so one point per park
# is enough; the chips do not store their coordinates in lat/lon.
PARK_LATLON = {
    "MORA": (46.86, -121.73),
    "NOCA": (48.70, -121.20),
    "OLYM": (47.80, -123.60),
}

TERRAIN_FEATURES = ("elevation", "slope")


@dataclass
class ChipDatasetConfig:
    bands: tuple[str, ...] = ("red", "green", "blue", "nir")
    terrain: tuple[str, ...] = ("elevation", "slope")
    pixel_size_m: float = 1.0  # imagery resolution, used for the slope calculation
    elevation_mean_m: float = 1200.0  # rough centre of the three parks' elevation range
    elevation_scale_m: float = 800.0
    # Elevations above this are fed to the model as this value (None = no cap). Mount Rainier (test)
    # reaches 4,390 m but training chips stop near 2,800 m, so higher inputs would be extrapolation.
    elevation_max_m: float | None = None
    slope_scale_deg: float = 45.0
    # NAIP flights are mid-summer; the mosaics mix years and do not record the hour, so a fixed
    # mid-July, late-morning stamp is used for every chip.
    acquisition_week: int = 28
    acquisition_hour: int = 11
    park_latlon: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(PARK_LATLON))


def read_index(index_path: str | Path, split: str | None = None,
               parks: list[str] | None = None) -> list[dict]:
    """Rows of data/chips/index.csv, optionally filtered by split and park."""
    with open(index_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    if parks:
        rows = [r for r in rows if r["park"] in parks]
    return rows


def class_pixel_counts(rows: list[dict]) -> np.ndarray:
    """Total labelled pixels per class, from the index's n_<class> columns."""
    return np.array([sum(int(r[f"n_{i}"]) for r in rows) for i in range(N_CLASSES)], np.float64)


def class_weights(counts: np.ndarray, power: float, max_weight: float = 10.0) -> np.ndarray:
    """Loss weights proportional to frequency**-power, scaled so the pixel-weighted mean is 1.

    power=0 gives equal weights. Classes with no pixels get weight 0 (they never appear anyway).
    """
    freq = counts / counts.sum()
    w = np.where(freq > 0, np.maximum(freq, 1e-12) ** -power, 0.0)
    w = w / (w * freq).sum()
    return np.minimum(w, max_weight).astype(np.float32)


def slope_degrees(dem: np.ndarray, pixel_size_m: float) -> np.ndarray:
    gy, gx = np.gradient(dem.astype(np.float32), pixel_size_m)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def terrain_features(dem: np.ndarray, cfg: ChipDatasetConfig) -> np.ndarray:
    """Stack the configured terrain features as (T, H, W) float32."""
    feats = []
    for name in cfg.terrain:
        if name == "elevation":
            z = dem if cfg.elevation_max_m is None else np.minimum(dem, cfg.elevation_max_m)
            feats.append((z - cfg.elevation_mean_m) / cfg.elevation_scale_m)
        elif name == "slope":
            feats.append(slope_degrees(dem, cfg.pixel_size_m) / cfg.slope_scale_deg)
        else:
            raise ValueError(f"Unknown terrain feature {name!r}; choose from {TERRAIN_FEATURES}")
    if not feats:
        return np.zeros((0, *dem.shape), np.float32)
    return np.stack(feats).astype(np.float32)


def _sincos(angle: float) -> tuple[float, float]:
    return math.sin(angle), math.cos(angle)


def metadata_vectors(park: str, cfg: ChipDatasetConfig) -> tuple[np.ndarray, np.ndarray]:
    """Clay's time and latlon inputs: (sin, cos) of week and hour, and of latitude and longitude."""
    week = cfg.acquisition_week * 2 * math.pi / 52
    hour = cfg.acquisition_hour * 2 * math.pi / 24
    time = np.array([*_sincos(week), *_sincos(hour)], np.float32)
    lat, lon = cfg.park_latlon.get(park, (0.0, 0.0))
    latlon = np.array([*_sincos(math.radians(lat)), *_sincos(math.radians(lon))], np.float32)
    return time, latlon


def random_dihedral(rng: np.random.Generator, *arrays: np.ndarray) -> list[np.ndarray]:
    """Apply the same random flip / 90 degree rotation to every array (last two axes)."""
    k = int(rng.integers(4))
    flip = bool(rng.integers(2))
    out = []
    for a in arrays:
        a = np.rot90(a, k, axes=(-2, -1))
        if flip:
            a = a[..., ::-1]
        out.append(np.ascontiguousarray(a))
    return out


class ChipDataset(Dataset):
    """Chips listed in index.csv for one split.

    Slope is computed before augmentation; it does not depend on orientation, so rotating it with
    the image is correct. Aspect is deliberately left out because it would not rotate correctly.
    """

    def __init__(self, chip_dir: str | Path, split: str, cfg: ChipDatasetConfig | None = None,
                 parks: list[str] | None = None, augment: bool = False, limit: int | None = None,
                 seed: int = 0):
        self.chip_dir = Path(chip_dir)
        self.split = split
        self.cfg = cfg or ChipDatasetConfig()
        self.augment = augment
        self.seed = seed
        rows = read_index(self.chip_dir / "index.csv", split=split, parks=parks)
        if limit is not None and limit < len(rows):
            pick = np.random.default_rng(seed).choice(len(rows), size=limit, replace=False)
            rows = [rows[i] for i in sorted(pick)]
        self.rows = rows
        unknown = [b for b in self.cfg.bands if b not in NAIP_STATS]
        if unknown:
            raise ValueError(f"Unknown bands {unknown}; expected some of {list(NAIP_STATS)}")
        self.mean = np.array([NAIP_STATS[b][0] for b in self.cfg.bands], np.float32)[:, None, None]
        self.std = np.array([NAIP_STATS[b][1] for b in self.cfg.bands], np.float32)[:, None, None]
        self._rng: np.random.Generator | None = None

    @property
    def wavelengths(self) -> list[float]:
        return [NAIP_STATS[b][2] for b in self.cfg.bands]

    def __len__(self) -> int:
        return len(self.rows)

    def _generator(self) -> np.random.Generator:
        # One generator per worker process, seeded from torch so each worker and epoch differs.
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2**32)
        return self._rng

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        with np.load(self.chip_dir / row["path"]) as z:
            image, dem, label, wetland = z["image"], z["dem"], z["label"], z["wetland"]
        if image.shape[0] != len(self.cfg.bands):
            raise ValueError(f"{row['path']} has {image.shape[0]} bands, config lists "
                             f"{len(self.cfg.bands)} ({', '.join(self.cfg.bands)})")
        image = (image.astype(np.float32) - self.mean) / self.std
        terrain = terrain_features(dem, self.cfg)
        if self.augment:
            image, terrain, label, wetland = random_dihedral(
                self._generator(), image, terrain, label, wetland)
        time, latlon = metadata_vectors(row["park"], self.cfg)
        return {
            "image": torch.from_numpy(image),
            "terrain": torch.from_numpy(terrain),
            "label": torch.from_numpy(label.astype(np.int64)),
            "wetland": torch.from_numpy(wetland.astype(np.uint8)),
            "time": torch.from_numpy(time),
            "latlon": torch.from_numpy(latlon),
        }

