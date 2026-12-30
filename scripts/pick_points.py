"""Pick points at the held-out park and build a page for labelling them by eye.

  python scripts/pick_points.py runs/unet_baseline/predictions_test_beta0.7 \\
      runs/clay_full/predictions_test_beta0.6

Takes the folders written by scripts/predict.py, for one model or two. Random points are drawn from
every pattern of agreement between the NPS map and the models: most where they don't all agree,
some where they do. Writes labeling/<name>/:
  label.html               open this in a browser and label the points
  images/                  the pictures the page shows
  answers_do_not_open.csv  what the models and the map said (look only after labelling)
  picker.json              how the points were drawn

The page never contains any of the answers. When you are done, save the labels from the page and
run scripts/score_points.py.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import yaml
from PIL import Image
from rasterio.warp import transform as warp_points

from landcover.classes import CLASSES
from landcover.data.dataset import slope_degrees
from landcover.data.download import find_one
from landcover.labeling.page import build_page
from landcover.labeling.points import (
    agreement_pattern,
    allocate,
    pattern_shares,
    select_points,
    tally_chip,
)
from landcover.labeling.scoring import describe
from landcover.training.runner import make_dataset

ROOT = Path(__file__).resolve().parents[1]


def model_names(folders: list[Path]) -> list[str]:
    """The runs' names, with the beta added if one run is compared with itself."""
    names = [f.parent.name for f in folders]
    if len(set(names)) < len(names):
        names = [f"{f.parent.name}_{f.name.split('_')[-1]}" for f in folders]
    if len({"map", *names}) < len(names) + 1:
        raise SystemExit("Give each model's predictions once")
    return names


def tally_split(rows: list[dict], chip_dir: Path, folders: list[Path], seed: int) -> list:
    """Count the agreement patterns in every chip."""
    rng = np.random.default_rng(seed)
    tallies = []
    for i, row in enumerate(rows):
        with np.load(chip_dir / row["path"]) as z:
            label = z["label"]
        preds = []
        for folder in folders:
            with Image.open(folder / f"{row['chip_id']}.png") as im:
                preds.append(np.array(im))
        tallies.append(tally_chip(i, label, preds, rng))
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1:,} of {len(rows):,} chips", flush=True)
    return tallies


def coordinates(rows: list[dict], points: list, raw_dir: Path) -> list[tuple[float, float] | None]:
    """Latitude and longitude of each point, or None where the park's mosaic is not on disk."""
    out: list[tuple[float, float] | None] = [None] * len(points)
    for park in {rows[p.chip]["park"] for p in points}:
        idx = [i for i, p in enumerate(points) if rows[p.chip]["park"] == park]
        try:
            mosaic = find_one(raw_dir / park / "imagery", "*.tif")
        except FileNotFoundError:
            print(f"  no {park} mosaic in {raw_dir}, so its points get no map link")
            continue
        with rasterio.open(mosaic) as src:
            xs, ys = src.xy([int(rows[points[i].chip]["row"]) + points[i].row for i in idx],
                            [int(rows[points[i].chip]["col"]) + points[i].col for i in idx])
            lon, lat = warp_points(src.crs, "EPSG:4326", list(xs), list(ys))
        for i, la, lo in zip(idx, lat, lon):
            out[i] = (round(la, 6), round(lo, 6))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path, nargs="+", help="One or two folders")
    parser.add_argument("--name", help="Output folder name (default: the runs' names)")
    parser.add_argument("--disagree", type=int, default=300, help="Points where they don't all agree")
    parser.add_argument("--agree", type=int, default=100, help="Points where they all agree")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    folders = [f.resolve() for f in args.predictions]
    if len(folders) > 2:
        raise SystemExit("Give at most two models")
    raters = ["map", *model_names(folders)]
    made_from = [json.loads((f / "predictions.json").read_text()) for f in folders]
    split = made_from[0]["split"]
    if any(m["split"] != split for m in made_from):
        raise SystemExit("These predictions are for different splits")
    out = ROOT / "labeling" / (args.name or "_vs_".join(raters[1:]))
    if out.exists():
        raise SystemExit(f"{out} already exists. Pick another --name, or delete it if you no "
                         "longer need its points.")

    cfg = yaml.safe_load((folders[0].parent / "run.yaml").read_text())["config"]
    ds = make_dataset(cfg, ROOT, split)
    n_all = len(ds.rows)
    # A part-finished folder holds a random sample of chips (see predict.py), so use what is there.
    done = [{p.stem for p in f.glob("*.png")} for f in folders]
    rows = [r for r in ds.rows if all(r["chip_id"] in d for d in done)]
    print(f"Comparing {', '.join(raters)} on {len(rows):,} of {n_all:,} {split} chips")
    tallies = tally_split(rows, ds.chip_dir, folders, args.seed)
    if not any(t.counts for t in tallies):
        raise SystemExit("No usable points in these chips")
    shares = pattern_shares(tallies)
    points = select_points(tallies, allocate(shares, args.disagree, args.agree),
                           np.random.default_rng(args.seed))
    latlon = coordinates(rows, points, ROOT / cfg["paths"]["raw"])

    # Created only now, so a failure above does not leave a half-made folder behind.
    (out / "images").mkdir(parents=True)
    bands = {b: i for i, b in enumerate(ds.cfg.bands)}
    key, shown = [], []
    for i, (p, ll) in enumerate(zip(points, latlon), start=1):
        pid, row = f"{i:04d}", rows[p.chip]
        with np.load(ds.chip_dir / row["path"]) as z:
            image, dem = z["image"], z["dem"]
        for view, names in (("rgb", ("red", "green", "blue")), ("nir", ("nir", "red", "green"))):
            Image.fromarray(np.stack([image[bands[b]] for b in names], -1)).save(
                out / "images" / f"{pid}_{view}.jpg", quality=95, subsampling=0)
        shown.append({"id": pid, "row": p.row, "col": p.col,
                      "elevation_m": round(float(dem[p.row, p.col])),
                      "slope_deg": round(float(slope_degrees(dem, ds.cfg.pixel_size_m)[p.row, p.col])),
                      "latlon": ll})
        key.append({"id": pid, **{r: CLASSES[a] for r, a in zip(raters, p.answers)},
                    "near_edge": int(p.near_edge), "chip_id": row["chip_id"], "row": p.row,
                    "col": p.col})
    with open(out / "answers_do_not_open.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)
    made = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    (out / "picker.json").write_text(json.dumps({
        "raters": raters, "predictions": [str(f) for f in args.predictions], "made_from": made_from,
        "split": split, "chips": len(rows), "chips_in_split": n_all,
        "patterns": [{"pattern": p, "share": s} for p, s in shares.items()],
        "seed": args.seed, "made": made}, indent=2))
    (out / "label.html").write_text(
        build_page(f"{out.name}-{made}", shown, ds.cfg.pixel_size_m), encoding="utf-8")

    drawn = Counter(agreement_pattern(p.answers) for p in points)
    print(f"\n{'Who agrees':<28}{'share of park':>14}{'points':>8}")
    for p, share in shares.items():
        print(f"{describe(p, raters):<28}{share:>14.1%}{drawn[p]:>8}")
    print(f"\nOpen {out / 'label.html'} in a browser to start labelling.")


if __name__ == "__main__":
    main()
