"""Join per-chip class maps into one park-wide raster."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from landcover.classes import CLASSES, IGNORE_INDEX

N_CLASSES = len(CLASSES)


def majority(classes: np.ndarray, cell: int) -> np.ndarray:
    """Shrink a square class map: each cell x cell block takes its most common class.

    IGNORE_INDEX pixels don't vote. A block with fewer than half of its pixels labelled becomes
    IGNORE_INDEX, and a tie goes to the lower class id.
    """
    n = classes.shape[0] // cell
    blocks = classes.reshape(n, cell, n, cell)
    votes = np.stack([(blocks == c).sum(axis=(1, 3)) for c in range(N_CLASSES)])
    out = votes.argmax(axis=0).astype(np.uint8)
    out[2 * votes.sum(axis=0) < cell * cell] = IGNORE_INDEX
    return out


def assemble(rows: list[dict], read: Callable[[dict], Iterable[np.ndarray]], n_maps: int,
             chip_px: int, cell: int) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Place every chip on one grid.

    `read(row)` gives a chip's n_maps class maps. Chips sit on a regular grid (row and col are
    multiples of chip_px), so they join without overlap or resampling. Returns the maps
    (n_maps, H, W), the full-resolution pixel count per class (n_maps, N_CLASSES), and the
    imagery (row, col) of the top left corner.
    """
    if chip_px % cell:
        raise ValueError(f"The cell size must divide the chip size of {chip_px} px")
    at = np.array([(int(r["row"]), int(r["col"])) for r in rows])
    if (at % chip_px).any():
        raise ValueError("Chips are not on a regular grid")
    top, left = at.min(axis=0)
    n = chip_px // cell
    height, width = (at.max(axis=0) - (top, left)) // cell + n
    maps = np.full((n_maps, height, width), IGNORE_INDEX, np.uint8)
    counts = np.zeros((n_maps, N_CLASSES), np.int64)

    def work(row: dict) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(majority(m, cell), np.bincount(m[m != IGNORE_INDEX], minlength=N_CLASSES))
                for m in read(row)]

    with ThreadPoolExecutor() as pool:
        for (r, c), chip in zip((at - (top, left)) // cell, pool.map(work, rows)):
            for i, (small, count) in enumerate(chip):
                maps[i, r:r + n, c:c + n] = small
                counts[i] += count
    return maps, counts, (int(top), int(left))


# Every way the first model, the second model and the NPS map can agree at a pixel.
ALL_AGREE, FIRST_MATCHES, SECOND_MATCHES, MAP_DIFFERS, ALL_DIFFER = range(5)


def agreement(first: np.ndarray, second: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per pixel: which of two models and the reference map agree (the constants above).

    FIRST_MATCHES means the first model has the reference's class and the second does not.
    MAP_DIFFERS means the models agree with each other but not with the reference. Pixels where the
    reference is IGNORE_INDEX stay IGNORE_INDEX.
    """
    out = np.full(reference.shape, ALL_DIFFER, np.uint8)
    out[first == second] = MAP_DIFFERS
    out[second == reference] = SECOND_MATCHES
    out[first == reference] = FIRST_MATCHES
    out[(first == reference) & (second == reference)] = ALL_AGREE
    out[reference == IGNORE_INDEX] = IGNORE_INDEX
    return out
