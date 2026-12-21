"""Pick random pixels where the model and the NPS map disagree (plus some where they agree).

Sampling happens in one pass over the chips. For each chip we count the pixels that disagree and
agree, and keep one random pixel of each kind. Chips are then drawn with probability proportional
to those counts, at most one point per chip. That is close to drawing pixels uniformly at random
from the whole park, while keeping the points far enough apart to count as separate evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from landcover.classes import IGNORE_INDEX

MARGIN_PX = 16  # keep points off the chip border, where there is no context on one side
EDGE_PX = 6  # a point is "near an edge" if another map class lies within this many pixels


@dataclass
class Candidate:
    """One random pixel of a chip, with both answers."""
    chip: int  # row number in the dataset
    row: int
    col: int
    map_class: int
    model_class: int
    near_edge: bool


@dataclass
class ChipTally:
    chip: int
    n_disagree: int
    n_agree: int
    disagree: Candidate | None
    agree: Candidate | None


def _candidate(chip: int, mask: np.ndarray, label: np.ndarray, pred: np.ndarray,
               rng: np.random.Generator) -> Candidate | None:
    where = np.flatnonzero(mask)
    if not len(where):
        return None
    r, c = np.unravel_index(int(rng.choice(where)), mask.shape)
    r, c = int(r), int(c)
    window = label[max(0, r - EDGE_PX):r + EDGE_PX + 1, max(0, c - EDGE_PX):c + EDGE_PX + 1]
    return Candidate(chip, r, c, int(label[r, c]), int(pred[r, c]),
                     near_edge=bool((window != label[r, c]).any()))


def tally_chip(chip: int, label: np.ndarray, pred: np.ndarray,
               rng: np.random.Generator) -> ChipTally:
    """Count agreeing and disagreeing pixels away from the chip border, and draw one of each."""
    usable = label != IGNORE_INDEX
    inner = np.zeros_like(usable)
    inner[MARGIN_PX:-MARGIN_PX, MARGIN_PX:-MARGIN_PX] = True
    usable &= inner
    differs = usable & (label != pred)
    same = usable & (label == pred)
    return ChipTally(chip, int(differs.sum()), int(same.sum()),
                     _candidate(chip, differs, label, pred, rng),
                     _candidate(chip, same, label, pred, rng))


def _draw(tallies: list[ChipTally], kind: str, n: int, used: set[int],
          rng: np.random.Generator) -> list[Candidate]:
    pool = [t for t in tallies if getattr(t, kind) is not None and t.chip not in used]
    if not pool or n <= 0:
        return []
    weights = np.array([getattr(t, f"n_{kind}") for t in pool], np.float64)
    picks = rng.choice(len(pool), size=min(n, len(pool)), replace=False, p=weights / weights.sum())
    return [getattr(pool[i], kind) for i in picks]


def select_points(tallies: list[ChipTally], n_disagree: int, n_agree: int,
                  rng: np.random.Generator) -> list[Candidate]:
    """Draw the points and shuffle them, so their order says nothing about which kind they are."""
    points = _draw(tallies, "disagree", n_disagree, set(), rng)
    points += _draw(tallies, "agree", n_agree, {p.chip for p in points}, rng)
    return [points[i] for i in rng.permutation(len(points))]


def disagreement_rate(tallies: list[ChipTally]) -> float:
    differs = sum(t.n_disagree for t in tallies)
    total = differs + sum(t.n_agree for t in tallies)
    return differs / total if total else 0.0
