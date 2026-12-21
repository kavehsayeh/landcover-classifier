"""Compare hand labels with the model's and the map's answers."""

from __future__ import annotations

import math

SKIP = ("unsure", "bad_image")
Z95 = 1.959964


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% confidence interval for a proportion k/n."""
    if n == 0:
        return 0.0, 1.0
    p, z2 = k / n, Z95**2
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def sign_test(a: int, b: int) -> float:
    """Two-sided exact p-value for a wins against b wins, if each were equally likely."""
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def tally(points: list[dict]) -> dict:
    """Who was right on points where the model and map gave different answers."""
    model = sum(p["truth"] == p["model_class"] for p in points)
    map_ = sum(p["truth"] == p["map_class"] for p in points)
    return {"points": len(points), "model_right": model, "map_right": map_,
            "neither": len(points) - model - map_}


def score(key: list[dict], labels: dict[str, str], disagreement_rate: float) -> dict:
    """Score the labelled points.

    key: rows with id, map_class, model_class (class names) and near_edge.
    labels: point id -> class name, "unsure" or "bad_image".
    disagreement_rate: share of all map pixels where the model and map differ.
    """
    answered = [{**k, "truth": labels[k["id"]]} for k in key if labels.get(k["id"])]
    used = [p for p in answered if p["truth"] not in SKIP]
    differ = [p for p in used if p["map_class"] != p["model_class"]]
    same = [p for p in used if p["map_class"] == p["model_class"]]
    skipped = {s: sum(p["truth"] == s for p in answered) for s in SKIP}

    out = {"points_picked": len(key), "points_labelled": len(answered), "skipped": skipped,
           "disagreement_rate": disagreement_rate, "disagreements": tally(differ),
           "disagreements_near_edge": tally([p for p in differ if p["near_edge"]]),
           "disagreements_interior": tally([p for p in differ if not p["near_edge"]])}
    d = out["disagreements"]
    out["sign_test_p"] = sign_test(d["model_right"], d["map_right"])

    n = len(differ)
    if n:
        # Where the two agree they are right or wrong together, so any accuracy gap between them
        # comes only from the pixels where they differ.
        pm, pp = d["model_right"] / n, d["map_right"] / n
        gap = pm - pp
        half = Z95 * math.sqrt(max(pm + pp - gap**2, 0.0) / n)
        out["accuracy_gap"] = {"model_minus_map": disagreement_rate * gap,
                               "low": disagreement_rate * (gap - half),
                               "high": disagreement_rate * (gap + half)}
        if same:
            right = sum(p["truth"] == p["map_class"] for p in same)
            both = (1 - disagreement_rate) * right / len(same)
            out["agreements"] = {"points": len(same), "both_right": right,
                                 "interval": wilson(right, len(same))}
            out["estimated_accuracy"] = {"model": both + disagreement_rate * pm,
                                         "map": both + disagreement_rate * pp}

    pairs: dict[tuple[str, str], list[dict]] = {}
    for p in differ:
        pairs.setdefault((p["map_class"], p["model_class"]), []).append(p)
    out["by_pair"] = [{"map_said": a, "model_said": b, **tally(ps)}
                      for (a, b), ps in sorted(pairs.items(), key=lambda kv: -len(kv[1]))]
    return out
