"""Compare hand labels with the map's and the models' answers.

Points are drawn separately from each agreement pattern (see points.py), so every estimate weights
a pattern by its share of the park. Points that can't be judged from the photos are left out, and
the results describe the ground that can be.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import combinations

from landcover.labeling.points import Pattern, agreement_pattern

SKIP = ("unsure", "bad_image")
Z95 = 1.959964


def describe(pattern: Pattern, raters: list[str]) -> str:
    """A pattern in words, for example "map alone" when both models agree with each other."""
    groups = [[r for r, g in zip(raters, pattern) if g == i] for i in sorted(set(pattern))]
    alone = [g[0] for g in groups if len(g) == 1]
    if len(groups) == 1:
        return "all agree"
    if len(alone) == len(raters):
        return "all differ"
    return f"{alone[0]} alone"


def weighted_mean(points: list[dict], weights: dict[Pattern, float],
                  value: Callable[[dict], int], extremes: tuple[int, int]) -> dict | None:
    """Mean of value(point) over the park, with a 95% interval and a p-value against zero.

    None if a pattern that matters has no labelled point. Each pattern's variance includes half an
    observation at both `extremes`, because a handful of points that all came out the same would
    otherwise claim to be certain.
    """
    mean = var = 0.0
    for pattern, weight in weights.items():
        if not weight:
            continue
        v = [value(p) for p in points if p["pattern"] == pattern]
        if not v:
            return None
        mean += weight * sum(v) / len(v)
        total, square = sum(v) + sum(extremes) / 2, sum(x * x for x in v)
        square += sum(x * x for x in extremes) / 2
        n = len(v) + 1
        var += weight**2 * (square / n - (total / n) ** 2) / len(v)
    se = math.sqrt(var)
    return {"estimate": mean, "low": mean - Z95 * se, "high": mean + Z95 * se,
            "p": math.erfc(abs(mean) / se / math.sqrt(2)) if se else 1.0}


def score(key: list[dict], labels: dict[str, str], raters: list[str],
          shares: dict[Pattern, float]) -> dict:
    """Score the labelled points.

    key: rows with id, near_edge, and one class name per rater.
    labels: point id -> class name, "unsure" or "bad_image".
    raters: "map" and the models' names, in the order the patterns use.
    shares: each pattern's share of the park's pixels.
    """
    answered = [{**k, "truth": labels[k["id"]], "pattern": agreement_pattern([k[r] for r in raters])}
                for k in key if labels.get(k["id"])]
    used = [p for p in answered if p["truth"] not in SKIP]

    def count(points: list[dict], pattern: Pattern) -> int:
        return sum(p["pattern"] == pattern for p in points)

    # A pattern's share of the ground that can be judged. One with no answers yet keeps its share.
    weights = {s: share * (count(used, s) / count(answered, s) if count(answered, s) else 1.0)
               for s, share in shares.items()}
    total = sum(weights.values())
    weights = {s: w / total if total else 0.0 for s, w in weights.items()}

    def right(points: list[dict]) -> dict:
        out = {r: sum(p["truth"] == p[r] for p in points) for r in raters}
        return {"points": len(points), "right": out,
                "none_right": sum(all(p["truth"] != p[r] for r in raters) for p in points)}

    def gap(a: str, b: str) -> dict:
        i, j = raters.index(a), raters.index(b)
        # Where the two gave the same answer they are right or wrong together: no gap there.
        differ = {s: w for s, w in weights.items() if s[i] != s[j]}
        found = weighted_mean(used, differ, lambda p: (p["truth"] == p[a]) - (p["truth"] == p[b]),
                              (-1, 1))
        return {"first": a, "second": b, "differ_share": sum(shares[s] for s in differ),
                "gap": found}

    def on_disputed(near_edge: bool) -> dict:
        """How often each rater is right where they don't all agree, near or away from map edges."""
        points = [p for p in used if any(p["pattern"]) and p["near_edge"] == near_edge]
        each = [weights[p["pattern"]] / count(used, p["pattern"]) for p in points]
        return {"points": len(points),
                "right": {r: sum(w for w, p in zip(each, points) if p["truth"] == p[r]) / sum(each)
                          for r in raters} if points and sum(each) else None}

    models = raters[1:]
    pairs = [*combinations(models, 2), *((m, "map") for m in models)]
    combos: dict[tuple[str, ...], list[dict]] = {}
    for p in used:
        if any(p["pattern"]):
            combos.setdefault(tuple(p[r] for r in raters), []).append(p)
    return {
        "raters": raters, "points_picked": len(key), "points_labelled": len(answered),
        "skipped": {s: sum(p["truth"] == s for p in answered) for s in SKIP},
        "accuracy": {r: weighted_mean(used, weights, lambda p, r=r: int(p["truth"] == p[r]), (0, 1))
                     for r in raters},
        "gaps": [gap(a, b) for a, b in pairs],
        "patterns": [{"pattern": describe(s, raters), "share": share,
                      **right([p for p in used if p["pattern"] == s])}
                     for s, share in shares.items()],
        "disputed_near_edge": on_disputed(True), "disputed_interior": on_disputed(False),
        "by_answers": [{"said": dict(zip(raters, said)), **right(ps)}
                       for said, ps in sorted(combos.items(), key=lambda kv: -len(kv[1]))],
    }
