"""Score hand labels from the labelling page against the models and the NPS map.

  python scripts/score_points.py labeling/unet_baseline_vs_clay_full labels.csv

Estimates the accuracy of the map and of each model over the whole park, and the gap between every
two of them. Saves result.json in the labelling folder.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from landcover.classes import CLASSES
from landcover.labeling.scoring import SKIP, score


def print_result(result: dict) -> None:
    raters, skipped = result["raters"], result["skipped"]
    wide = max(16, *(len(r) + 2 for r in raters))
    names = "".join(f"{r:>{wide}}" for r in raters)
    print(f"Labelled {result['points_labelled']} of {result['points_picked']} points "
          f"({skipped['unsure']} unsure, {skipped['bad_image']} bad image; both left out)\n")

    print("Estimated accuracy over the park (95% interval)")
    for r, a in result["accuracy"].items():
        print(f"  {r:<{wide}}" + (f"{a['estimate']:.1%} ({max(0, a['low']):.1%} to "
                                  f"{min(1, a['high']):.1%})" if a else "not enough labels yet"))
    print("\nGaps, in percentage points (95% interval)")
    for g in result["gaps"]:
        line, gap = f"  {g['first']} minus {g['second']}: ", g["gap"]
        if gap is None:
            print(line + "not enough labels yet")
            continue
        print(line + f"{100 * gap['estimate']:+.1f} ({100 * gap['low']:+.1f} to "
              f"{100 * gap['high']:+.1f}), they differ on {g['differ_share']:.1%} of the park")
        if gap["low"] <= 0 <= gap["high"]:
            print("    Too close to call: this gap could be chance.")
        else:
            better = g["first"] if gap["estimate"] > 0 else g["second"]
            print(f"    {better} is more accurate (p = {gap['p']:.2g}).")

    print(f"\n{'Who was right':<{wide + 8}}{'share':>8}{'points':>8}{names}{'none':>7}")
    for p in result["patterns"]:
        print(f"{p['pattern']:<{wide + 8}}{p['share']:>8.1%}{p['points']:>8}"
              + "".join(f"{p['right'][r]:>{wide}}" for r in raters) + f"{p['none_right']:>7}")
    for title, k in (("Not all agree, near a map edge", "disputed_near_edge"),
                     ("Not all agree, away from edges", "disputed_interior")):
        d = result[k]
        if d["right"]:
            print(f"{title} ({d['points']} points): "
                  + ", ".join(f"{r} right {d['right'][r]:.0%}" for r in raters))

    if result["by_answers"]:
        print("\nMost common disagreements, and how often each answer was right")
        for p in result["by_answers"][:8]:
            said = ", ".join(f"{r} {p['said'][r]} ({p['right'][r]})" for r in raters)
            print(f"  {p['points']:>3} points: {said}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="The labeling/<name> folder")
    parser.add_argument("labels", type=Path, help="The CSV saved from the page")
    args = parser.parse_args()

    picker = json.loads((args.folder / "picker.json").read_text())
    with open(args.folder / "answers_do_not_open.csv", newline="") as f:
        key = [{**r, "near_edge": r["near_edge"] == "1"} for r in csv.DictReader(f)]
    with open(args.labels, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    set_id = f"{args.folder.resolve().name}-{picker['made']}"
    wrong_set = {r["set"] for r in rows} - {set_id}
    if wrong_set:
        raise SystemExit(f"These labels are for {sorted(wrong_set)}, but the folder holds {set_id}")
    unknown = {r["label"] for r in rows} - set(CLASSES) - set(SKIP)
    if unknown:
        raise SystemExit(f"Unknown labels in {args.labels}: {sorted(unknown)}")
    shares = {tuple(p["pattern"]): p["share"] for p in picker["patterns"]}
    result = score(key, {r["id"]: r["label"] for r in rows}, picker["raters"], shares)
    (args.folder / "result.json").write_text(json.dumps(result, indent=2))
    print_result(result)
    print(f"\nSaved {args.folder / 'result.json'}")


if __name__ == "__main__":
    main()
