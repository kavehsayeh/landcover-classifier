"""Pick random pixels for hand labelling, grouped by who agrees with whom.

The answers at a pixel are the NPS map's and one or two models'. Their agreement pattern says which
of them gave the same answer. With two models there are five patterns: all the same, the map alone,
the first model alone, the second alone, or all different. Any accuracy difference between two of
them comes only from the pixels where those two differ, so points are drawn from every pattern and
scoring weights each pattern by its share of the park. One set of labels then compares every pair.

Sampling happens in one pass over the chips. For each chip we count the pixels of each pattern and
keep one random pixel of each. Chips are then drawn with probability proportional to those counts,
at most one point per chip. That is close to drawing pixels uniformly at random from the whole
park, while keeping the points far enough apart to count as separate evidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from landcover.classes import IGNORE_INDEX

MARGIN_PX = 16  # keep points off the chip border, where there is no context on one side
EDGE_PX = 6  # a point is "near an edge" if another map class lies within this many pixels
MIN_PER_PATTERN = 20  # points drawn even from a rare pattern, so that its accuracy can be estimated

# For each answer, the position of the first answer equal to it. With (map, model 1, model 2),
# (0, 1, 1) means that the models agree with each other but not with the map.
Pattern = tuple[int, ...]


def agreement_pattern(answers: Sequence) -> Pattern:
    answers = list(answers)
    return tuple(answers.index(a) for a in answers)


@dataclass
class Candidate:
    """One random pixel of a chip, with every answer (the map's first)."""
    chip: int  # position in the list of chips
    row: int
    col: int
    answers: tuple[int, ...]
    near_edge: bool


@dataclass
class ChipTally:
    chip: int
    counts: dict[Pattern, int]
    picks: dict[Pattern, Candidate]


def tally_chip(chip: int, label: np.ndarray, preds: list[np.ndarray],
               rng: np.random.Generator) -> ChipTally:
    """Count the pixels of each pattern away from the chip border, and draw one of each."""
    inner = (slice(MARGIN_PX, -MARGIN_PX),) * 2
    stack = np.stack([a[inner] for a in (label, *preds)]).astype(np.int64)
    usable = np.flatnonzero(stack[0] != IGNORE_INDEX)
    flat = stack.reshape(len(stack), -1)[:, usable]
    codes = np.stack([(flat == a).argmax(0) for a in flat])  # each column is a pattern
    ids = np.ravel_multi_index(tuple(codes), (len(stack),) * len(stack))
    counts, picks = {}, {}
    for i in np.unique(ids):
        where = np.flatnonzero(ids == i)
        k = int(rng.choice(where))
        pattern = tuple(int(c) for c in codes[:, k])
        r, c = np.unravel_index(int(usable[k]), stack.shape[1:])
        r, c = int(r) + MARGIN_PX, int(c) + MARGIN_PX
        window = label[max(0, r - EDGE_PX):r + EDGE_PX + 1, max(0, c - EDGE_PX):c + EDGE_PX + 1]
        counts[pattern] = len(where)
        picks[pattern] = Candidate(chip, r, c, tuple(int(a) for a in flat[:, k]),
                                   near_edge=bool((window != label[r, c]).any()))
    return ChipTally(chip, counts, picks)


def pattern_shares(tallies: list[ChipTally]) -> dict[Pattern, float]:
    """Share of all usable pixels with each pattern, largest first."""
    totals: dict[Pattern, int] = {}
    for t in tallies:
        for pattern, n in t.counts.items():
            totals[pattern] = totals.get(pattern, 0) + n
    everything = sum(totals.values())
    return {p: n / everything for p, n in sorted(totals.items(), key=lambda kv: -kv[1])}


def allocate(shares: dict[Pattern, float], n_differ: int, n_agree: int,
             minimum: int = MIN_PER_PATTERN) -> dict[Pattern, int]:
    """Points per pattern: `n_agree` where all agree, and `n_differ` split over the others.

    The split is proportional to each pattern's share, which keeps the comparisons about as precise
    as that number of labels allows, but no pattern gets fewer than `minimum`.
    """
    differ = {p: s for p, s in shares.items() if any(p)}
    minimum = min(minimum, n_differ // max(1, len(differ)))
    out = {p: n_agree for p in shares if not any(p)}
    left, open_ = n_differ, dict(differ)
    while open_:
        total = sum(open_.values())
        small = [p for p, s in open_.items() if left * s / total < minimum]
        if not small:
            break
        for p in small:
            out[p] = minimum
            left -= minimum
            del open_[p]
    exact = {p: left * s / sum(open_.values()) for p, s in open_.items()}
    out.update({p: int(x) for p, x in exact.items()})
    spare = left - sum(int(x) for x in exact.values())
    for p in sorted(exact, key=lambda p: int(exact[p]) - exact[p])[:spare]:
        out[p] += 1
    return out


def select_points(tallies: list[ChipTally], wanted: dict[Pattern, int],
                  rng: np.random.Generator) -> list[Candidate]:
    """Draw the points and shuffle them, so their order says nothing about their pattern."""
    points: list[Candidate] = []
    used: set[int] = set()
    # Patterns found in the fewest chips go first, so that the others don't use those chips up.
    spread = {p: sum(p in t.counts for t in tallies) for p in wanted}
    for pattern in sorted(wanted, key=spread.get):
        pool = [t for t in tallies if pattern in t.counts and t.chip not in used]
        if not pool or wanted[pattern] <= 0:
            continue
        weights = np.array([t.counts[pattern] for t in pool], np.float64)
        drawn = rng.choice(len(pool), size=min(wanted[pattern], len(pool)), replace=False,
                           p=weights / weights.sum())
        points += [pool[i].picks[pattern] for i in drawn]
        used |= {pool[i].chip for i in drawn}
    return [points[i] for i in rng.permutation(len(points))]
