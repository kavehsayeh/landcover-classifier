"""Pick points at the held-out park and build a page for labelling them by eye.

  python scripts/pick_points.py runs/clay_full/checkpoints/best.ckpt

The model predicts every test chip, then random points are drawn: most where the model and the
NPS map disagree, some where they agree. Writes labeling/<name>/:
  label.html               open this in a browser and label the points
  images/                  the pictures the page shows
  answers_do_not_open.csv  what the model and the map said (look only after labelling)
  picker.json              how the points were drawn

The page never contains either answer. When you are done, save the labels from the page and run
scripts/score_points.py. Quick trial on a CPU:
  python scripts/pick_points.py runs/smoke_unet/checkpoints/best.ckpt --name trial --limit 200 \
      --disagree 15 --agree 5 --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import torch
import yaml
from PIL import Image
from rasterio.warp import transform as warp_points

from landcover.classes import CLASSES
from landcover.data.dataset import slope_degrees
from landcover.data.download import find_one
from landcover.labeling.page import build_page
from landcover.labeling.points import disagreement_rate, select_points, tally_chip
from landcover.training.runner import load_task, make_dataset, make_loader

ROOT = Path(__file__).resolve().parents[1]


def tally_split(task, loader, seed: int) -> list:
    """Predict every chip and count where the model and the map differ."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = task.to(device).eval()
    rng = np.random.default_rng(seed)
    tallies, chip, next_report = [], 0, 1000
    with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            preds = task(batch).argmax(1).cpu().numpy()
            for label, pred in zip(batch["label"].cpu().numpy(), preds):
                tallies.append(tally_chip(chip, label, pred, rng))
                chip += 1
            if chip >= next_report:
                print(f"  {chip} of {len(loader.dataset)} chips", flush=True)
                next_report += 1000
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
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--name", help="Output folder name (default: the run's name)")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--disagree", type=int, default=300, help="Points where the two differ")
    parser.add_argument("--agree", type=int, default=100, help="Points where the two agree")
    parser.add_argument("--limit", type=int, help="Use only this many random chips")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = args.checkpoint.resolve().parent.parent
    cfg = yaml.safe_load((run_dir / "run.yaml").read_text())["config"]
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.workers is not None:
        cfg["train"]["num_workers"] = args.workers
    out = ROOT / "labeling" / (args.name or run_dir.name)
    if out.exists():
        raise SystemExit(f"{out} already exists. Pick another --name, or delete it if you no "
                         "longer need its points.")

    ds = make_dataset(cfg, ROOT, args.split, limit=args.limit)
    print(f"Predicting {len(ds)} {args.split} chips with {args.checkpoint}")
    tallies = tally_split(load_task(args.checkpoint), make_loader(ds, cfg, shuffle=False),
                          args.seed)
    points = select_points(tallies, args.disagree, args.agree, np.random.default_rng(args.seed))
    if not points:
        raise SystemExit("No usable points in these chips")
    rate = disagreement_rate(tallies)
    latlon = coordinates(ds.rows, points, ROOT / cfg["paths"]["raw"])

    # Created only now, so a failed prediction does not leave a half-made folder behind.
    (out / "images").mkdir(parents=True)
    bands = {b: i for i, b in enumerate(ds.cfg.bands)}
    key, shown = [], []
    for i, (p, ll) in enumerate(zip(points, latlon), start=1):
        pid, row = f"{i:04d}", ds.rows[p.chip]
        with np.load(ds.chip_dir / row["path"]) as z:
            image, dem = z["image"], z["dem"]
        for view, names in (("rgb", ("red", "green", "blue")), ("nir", ("nir", "red", "green"))):
            Image.fromarray(np.stack([image[bands[b]] for b in names], -1)).save(
                out / "images" / f"{pid}_{view}.jpg", quality=95, subsampling=0)
        shown.append({"id": pid, "row": p.row, "col": p.col,
                      "elevation_m": round(float(dem[p.row, p.col])),
                      "slope_deg": round(float(slope_degrees(dem, ds.cfg.pixel_size_m)[p.row, p.col])),
                      "latlon": ll})
        key.append({"id": pid, "map_class": CLASSES[p.map_class],
                    "model_class": CLASSES[p.model_class], "near_edge": int(p.near_edge),
                    "chip_id": row["chip_id"], "row": p.row, "col": p.col})
    with open(out / "answers_do_not_open.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)
    made = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    (out / "picker.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "split": args.split, "chips": len(ds),
        "disagreement_rate": rate, "seed": args.seed, "made": made}, indent=2))
    (out / "label.html").write_text(
        build_page(f"{out.name}-{made}", shown, ds.cfg.pixel_size_m), encoding="utf-8")

    n_differ = sum(k["map_class"] != k["model_class"] for k in key)
    print(f"The model and the map differ on {rate:.1%} of pixels.\n"
          f"Picked {n_differ} points where they differ and {len(key) - n_differ} where they agree.\n"
          f"Open {out / 'label.html'} in a browser to start labelling.")


if __name__ == "__main__":
    main()
