"""Does the validation error depend on how far a pixel is from the nearest training chip?

If training data leaks into the validation score through spatial correlation, pixels close to a
training chip are easier than comparable pixels further away. The raw error rate per distance
cannot show this on its own, because distance is tied to two other things that change the error:

  position in the chip   a pixel right next to a training chip is always at its own chip's edge,
                         where the model sees context on one side only
  class and place        the mix of classes, and how hard a block is, differ between distances

So the error rate of a group of pixels is modelled as

  error(block, distance bin d, class c, edge ring q) = block + beta_d + alpha_(c,q)

and fitted by least squares weighted by pixel count. beta_d - beta_ref compares distances within
the same block, for the same class and position. The confidence intervals resample whole blocks,
since pixels in one block are not independent of each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from landcover.classes import CLASSES, IGNORE_INDEX

CELL_PX = 8  # distances are computed at the centres of cells this wide
EDGES_M = (0, 32, 64, 128, 256, 512, 768, 1280, np.inf)  # distance bins [EDGES_M[i], EDGES_M[i+1])
REF_BIN = 6  # 768-1280 m, the core of a 2,560 m block
N_BINS, N_CLASSES = len(EDGES_M) - 1, len(CLASSES)


def cell_distances(chips: np.ndarray, train: np.ndarray, size_px: int) -> np.ndarray:
    """Distance in pixels from every cell centre to the nearest training chip.

    chips (N, 2) and train (M, 2) hold the top-left (row, col) of each chip. Returns (N, n, n) with
    n = size_px // CELL_PX. The distance is to the chip's square, so it is 0 at a shared edge.
    """
    centres = np.arange(size_px // CELL_PX) * CELL_PX + CELL_PX / 2
    out = np.empty((len(chips), len(centres), len(centres)), np.float32)
    for i, chip in enumerate(chips):
        offset = train - chip
        # A chip can only be nearest if its closest approach beats another's furthest point.
        rows, cols = np.abs(offset).T
        furthest = ((rows + size_px) ** 2 + (cols + size_px) ** 2).min()
        nearest = np.maximum(rows - size_px, 0) ** 2 + np.maximum(cols - size_px, 0) ** 2
        offset = offset[nearest <= furthest]
        gap = np.maximum(np.maximum(offset[..., None] - centres,
                                    centres - offset[..., None] - size_px), 0)  # (K, 2, n)
        out[i] = np.sqrt((gap[:, 0, :, None] ** 2 + gap[:, 1, None, :] ** 2).min(axis=0))
    return out


def edge_rings(size_px: int) -> np.ndarray:
    """(size, size) map of each pixel's distance to its own chip's edge, in cells."""
    d = np.arange(size_px) // CELL_PX
    d = np.minimum(d, d[::-1])
    return np.minimum(d[:, None], d[None, :])


class LeakageTally:
    """Pixel and error counts per validation block, distance bin, class and edge ring."""

    def __init__(self, rows: list[dict], train_rows: list[dict], size_px: int, pixel_size_m: float,
                 block_m: float):
        if size_px % (2 * CELL_PX):
            raise ValueError(f"Chip size {size_px} is not a multiple of {2 * CELL_PX}")
        self.rings = edge_rings(size_px)
        self.shape = (N_BINS, N_CLASSES, size_px // CELL_PX // 2)
        self.bins = np.empty((len(rows), size_px // CELL_PX, size_px // CELL_PX), np.int64)
        for park in {r["park"] for r in rows}:
            here = [i for i, r in enumerate(rows) if r["park"] == park]
            train = _corners([r for r in train_rows if r["park"] == park])
            if not len(train):
                raise ValueError(f"{park} has no training chips, so there is no distance to measure")
            d = cell_distances(_corners([rows[i] for i in here]), train, size_px) * pixel_size_m
            self.bins[here] = np.digitize(d, EDGES_M) - 1
        blocks = [(r["park"], int(float(r["x"]) // block_m), int(float(r["y"]) // block_m))
                  for r in rows]
        names = {b: k for k, b in enumerate(sorted(set(blocks)))}
        self.block = [names[b] for b in blocks]
        self.pixels = np.zeros((len(names), *self.shape), np.int64)
        self.errors = np.zeros_like(self.pixels)

    def add(self, i: int, label: np.ndarray, pred: np.ndarray) -> None:
        """Count chip i (its position in `rows`)."""
        bins = self.bins[i].repeat(CELL_PX, 0).repeat(CELL_PX, 1)
        keep = label != IGNORE_INDEX
        code = np.ravel_multi_index((bins[keep], label[keep], self.rings[keep]), self.shape)
        size = int(np.prod(self.shape))
        wrong = label[keep] != pred[keep]
        self.pixels[self.block[i]] += np.bincount(code, minlength=size).reshape(self.shape)
        self.errors[self.block[i]] += np.bincount(code[wrong], minlength=size).reshape(self.shape)


def _corners(rows: list[dict]) -> np.ndarray:
    return np.array([(int(r["row"]), int(r["col"])) for r in rows], np.int64).reshape(-1, 2)


@dataclass
class LeakageResult:
    """Per distance bin, plus the overall effect. Differences are in error rate, against REF_BIN."""

    pixels: np.ndarray
    blocks: np.ndarray  # validation blocks with pixels in the bin
    raw_error: np.ndarray
    difference: np.ndarray  # adjusted error rate minus the reference bin's; below 0 = easier
    low: np.ndarray
    high: np.ndarray
    accuracy: float
    # Accuracy minus its estimate if every pixel were as far from training data as the reference bin
    inflation: float
    inflation_low: float
    inflation_high: float


def fit(pixels: np.ndarray, errors: np.ndarray, n_boot: int = 1000, seed: int = 0) -> LeakageResult:
    """Estimate the distance effect from LeakageTally counts, with 95% block-bootstrap intervals."""
    n_bins, *strata = pixels.shape[1:]
    used = pixels.sum(axis=(1, 2, 3)) > 0
    n = pixels[used].reshape(used.sum(), -1).astype(np.float64)
    e = errors[used].reshape(used.sum(), -1).astype(np.float64)
    if len(n) < 2:
        raise ValueError("Need at least two validation blocks")
    n_strata = int(np.prod(strata))
    bin_of, stratum_of = np.divmod(np.arange(n.shape[1]), n_strata)
    x = np.hstack([np.eye(n_bins)[bin_of], np.eye(n_strata)[stratum_of]])

    # Weighted normal equations per block, centred within the block, which removes the block term.
    a, g = [], []
    for nb, eb in zip(n, e):
        mean = nb @ x / nb.sum()
        a.append((x.T * nb) @ x - nb.sum() * np.outer(mean, mean))
        g.append(eb @ x - eb.sum() * mean)
    a, g = np.array(a), np.array(g)
    per_bin = n.reshape(len(n), n_bins, n_strata).sum(2)

    contrasts = np.zeros((n_bins, x.shape[1]))
    contrasts[:, :n_bins] = np.eye(n_bins)
    contrasts[:, REF_BIN] -= 1

    def solve(weight: np.ndarray) -> tuple[np.ndarray, float]:
        lhs = np.tensordot(weight, a, 1)
        inverse = np.linalg.pinv(lhs, rcond=1e-10, hermitian=True)
        diff = contrasts @ inverse @ (weight @ g)
        # A contrast the data cannot identify (an empty bin, say) is not in the row space of lhs.
        diff[np.abs(contrasts @ inverse @ lhs - contrasts).max(axis=1) > 1e-6] = np.nan
        share = weight @ per_bin
        known = ~np.isnan(diff)
        return diff, float(-(share[known] @ diff[known]) / share[known].sum())

    diff, inflation = solve(np.ones(len(n)))
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=n_boot).astype(np.float64)
    boot = [solve(w) for w in draws]
    boot_diff = np.array([b[0] for b in boot])
    low, high = np.full(n_bins, np.nan), np.full(n_bins, np.nan)
    for k in range(n_bins):
        ok = boot_diff[~np.isnan(boot_diff[:, k]), k]
        if not np.isnan(diff[k]) and len(ok) > 0.9 * n_boot:
            low[k], high[k] = np.quantile(ok, [0.025, 0.975])
    inflation_low, inflation_high = np.quantile([b[1] for b in boot], [0.025, 0.975])
    total = per_bin.sum(0)
    raw = np.divide(e.reshape(len(n), n_bins, n_strata).sum((0, 2)), total,
                    out=np.full(n_bins, np.nan), where=total > 0)
    return LeakageResult(total.astype(np.int64), (per_bin > 0).sum(0), raw, diff, low, high,
                         float(1 - e.sum() / n.sum()), inflation, float(inflation_low),
                         float(inflation_high))


def bin_names() -> list[str]:
    return [f"{lo:.0f}-{hi:.0f}" if np.isfinite(hi) else f"over {lo:.0f}"
            for lo, hi in zip(EDGES_M, EDGES_M[1:])]
