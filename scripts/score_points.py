"""Score hand labels from the labelling page against the model and the NPS map.

  python scripts/score_points.py labeling/clay_full labels.csv

Reports who was right where the two differ, and what that means for accuracy over the whole park.
Saves result.json in the labelling folder.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from landcover.classes import CLASSES
from landcover.labeling.scoring import SKIP, score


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
    result = score(key, {r["id"]: r["label"] for r in rows}, picker["disagreement_rate"])
    (args.folder / "result.json").write_text(json.dumps(result, indent=2))

    skipped = result["skipped"]
    print(f"Labelled {result['points_labelled']} of {result['points_picked']} points "
          f"({skipped['unsure']} unsure, {skipped['bad_image']} bad image; both left out)\n")
    print(f"{'Where the two differ':<24}{'points':>8}{'model right':>13}{'map right':>11}{'neither':>9}")
    for name, k in (("All", "disagreements"), ("Near a map edge", "disagreements_near_edge"),
                    ("Away from edges", "disagreements_interior")):
        t = result[k]
        print(f"{name:<24}{t['points']:>8}{t['model_right']:>13}{t['map_right']:>11}{t['neither']:>9}")
    if "accuracy_gap" in result:
        g = result["accuracy_gap"]
        print(f"\nThe two differ on {result['disagreement_rate']:.1%} of the park.")
        if "estimated_accuracy" in result:
            e = result["estimated_accuracy"]
            print(f"Estimated accuracy: model {e['model']:.1%}, map {e['map']:.1%}")
        print(f"Model minus map: {100 * g['model_minus_map']:+.1f} points "
              f"(95% interval {100 * g['low']:+.1f} to {100 * g['high']:+.1f})")
        if result["sign_test_p"] >= 0.05:
            print("Too close to call: this gap could be chance.")
        else:
            print(f"The {'model' if g['model_minus_map'] > 0 else 'map'} is more accurate on these "
                  f"points (sign test p = {result['sign_test_p']:.3g}).")
        print("\nMost common disagreements:")
        print(f"  {'map said':<16}{'model said':<16}{'points':>7}{'model right':>13}{'map right':>11}")
        for p in result["by_pair"][:8]:
            print(f"  {p['map_said']:<16}{p['model_said']:<16}{p['points']:>7}"
                  f"{p['model_right']:>13}{p['map_right']:>11}")
    print(f"\nSaved {args.folder / 'result.json'}")


if __name__ == "__main__":
    main()
