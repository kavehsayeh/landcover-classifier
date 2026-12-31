"""Draw park-wide maps from the predictions saved by scripts/predict.py.

  python scripts/make_maps.py runs/unet_baseline/predictions_test_beta0.7 \\
      runs/clay_full/predictions_test_beta0.6

Writes to maps/<park>/:
  <run>.png         one map per model
  comparison.png    the models next to the NPS map
  agreement.png     with two models: where they and the NPS map agree or differ
  *.tif             the same maps as GeoTIFFs, for GIS software
  class_shares.csv  share of the scored area in each class, counted at full resolution
  agreement_shares.csv  the same for the agreement map
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import yaml
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Rectangle
from PIL import Image
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from landcover.classes import CLASSES, IGNORE_INDEX
from landcover.data.dataset import read_index
from landcover.data.download import find_one
from landcover.mapping import agreement, assemble

ROOT = Path(__file__).resolve().parents[1]
# In class id order. Checked for separation under colour blindness (all pairs).
COLORS = ("#14532d", "#8ed04b", "#8e3b8f", "#e07b1f", "#f6e79a", "#8a7f78", "#a9def5", "#1f5fd0")
# In the order of the constants in landcover.mapping, checked the same way.
AGREEMENT_COLORS = ("#8fc7a0", "#e8730c", "#1f4fc4", "#b5178a", "#111111")
MASKED = "#e2e2e2"  # inside the NPS map but not scored
INK = "#222222"
PARK_NAMES = {"MORA": "Mount Rainier", "NOCA": "North Cascades", "OLYM": "Olympic"}


def colorize(classes: np.ndarray, mapped: np.ndarray, colors: tuple[str, ...]) -> np.ndarray:
    """RGB image: the given colours, grey where the NPS map has data but there is no class, else white."""
    lut = np.ones((256, 3), np.float32)
    lut[:len(colors)] = [to_rgb(c) for c in colors]
    rgb = lut[classes]
    rgb[(classes == IGNORE_INDEX) & mapped] = to_rgb(MASKED)
    return rgb


def draw(ax, rgb: np.ndarray, cell_m: float, title: str, scale_bar: bool) -> None:
    h, w = rgb.shape[:2]
    ax.imshow(rgb, extent=(0, w * cell_m, 0, h * cell_m), interpolation="antialiased")
    ax.set_title(title, loc="left", color=INK, fontsize=13)
    ax.set_axis_off()
    if not scale_bar:
        return
    # Below the map, so it never covers data. The grid is UTM, so up is grid north.
    y = -0.035 * h * cell_m
    ax.add_patch(Rectangle((0, y), 10_000, 0.006 * h * cell_m, color=INK, clip_on=False))
    ax.text(10_400, y, "10 km", va="center", fontsize=10, color=INK)
    ax.annotate("N", xy=(16_500, y + 0.028 * h * cell_m), xytext=(16_500, y - 0.004 * h * cell_m),
                ha="center", va="center", fontsize=10, color=INK, annotation_clip=False,
                arrowprops={"arrowstyle": "-|>", "color": INK})


def legend(fig, labels: Sequence[str], colors: tuple[str, ...], **kwargs) -> None:
    handles = [Patch(facecolor=c, edgecolor="#777777", linewidth=0.5, label=text)
               for c, text in zip([*colors, MASKED], [*labels, "Not scored"])]
    fig.legend(handles=handles, frameon=False, labelcolor=INK, **kwargs)


def save_map(path: Path, rgb: np.ndarray, cell_m: float, title: str, labels: Sequence[str],
             shares: np.ndarray, colors: tuple[str, ...]) -> None:
    """One map with its legend and each entry's share of the scored area."""
    fig = plt.figure(figsize=(14.6, 10.5))
    draw(fig.add_axes((0.02, 0.07, 0.695, 0.88)), rgb, cell_m, title, True)
    legend(fig, [f"{c}  {100 * s:.1f}%" for c, s in zip(labels, shares)], colors,
           loc="center left", bbox_to_anchor=(0.72, 0.5), fontsize=11, title="Share of scored area",
           title_fontsize=11, alignment="left")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def write_shares(path: Path, header: list[str], labels: Sequence[str], shares: np.ndarray) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for label, values in zip(labels, shares.T):
            writer.writerow([label, *(f"{v:.5f}" for v in values)])


def write_geotiff(path: Path, classes: np.ndarray, labels: Sequence[str], colors: tuple[str, ...],
                  crs, transform) -> None:
    with rasterio.open(path, "w", driver="GTiff", height=classes.shape[0], width=classes.shape[1],
                       count=1, dtype="uint8", nodata=IGNORE_INDEX, crs=crs, transform=transform,
                       compress="deflate", tiled=True) as dst:
        dst.write(classes, 1)
        dst.write_colormap(1, {i: tuple(round(255 * v) for v in to_rgb(c))
                               for i, c in enumerate(colors)})
        dst.update_tags(1, **{f"class_{i}": name for i, name in enumerate(labels)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path, nargs="+", help="Folders from predict.py")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--cell", type=int, default=16,
                        help="Map cell in imagery pixels, a divisor of the chip size (default 16)")
    parser.add_argument("--partial", action="store_true",
                        help="Draw even if some chips have no prediction yet (they stay grey)")
    parser.add_argument("--out", type=Path, help="Output folder (default maps/<park>)")
    args = parser.parse_args()

    folders = [f.resolve() for f in args.predictions]
    made_from = [json.loads((f / "predictions.json").read_text()) for f in folders]
    if len({m["split"] for m in made_from}) > 1:
        raise SystemExit("These predictions are for different splits")
    names = [f.parent.name for f in folders]
    if len(set(names)) < len(names):
        raise SystemExit("Give each run once")
    titles = [f"{n} (β = {m['beta']:g})" for n, m in zip(names, made_from)] + ["NPS vegetation map"]

    cfg = yaml.safe_load(args.config.read_text())
    raw, chip_dir = ROOT / cfg["paths"]["raw"], ROOT / cfg["paths"]["chips"]
    everything = read_index(chip_dir / "index.csv", split=made_from[0]["split"])
    parks = {r["park"] for r in everything}
    if len(parks) != 1:
        raise SystemExit(f"Expected chips from one park, found {sorted(parks)}")
    park = parks.pop()

    # All maps use the same chips, so their class shares can be compared.
    done = [{p.stem for p in f.glob("*.png")} for f in folders]
    for name, d in zip(names, done):
        print(f"{name}: {sum(r['chip_id'] in d for r in everything):,} of {len(everything):,} chips")
    rows = [r for r in everything if all(r["chip_id"] in d for d in done)]
    if not rows or (len(rows) < len(everything) and not args.partial):
        raise SystemExit("Some chips have no prediction yet, so the map would have holes. Rerun "
                         "predict.py to finish them, or pass --partial to draw what is there.")

    compare = len(folders) == 2

    def read(row: dict) -> list[np.ndarray]:
        with np.load(chip_dir / row["path"]) as z:
            label = z["label"]
        maps = []
        for folder in folders:
            with Image.open(folder / f"{row['chip_id']}.png") as im:
                # The models have no class for the masked units, so leave those out everywhere.
                maps.append(np.where(label == IGNORE_INDEX, IGNORE_INDEX, np.array(im)))
        if compare:
            maps.append(agreement(*maps, label))
        return [*maps, label]

    maps, counts, (top, left) = assemble(rows, read, len(titles) + compare, cfg["chips"]["size_px"],
                                         args.cell)
    shares = counts / counts.sum(axis=1, keepdims=True)
    if compare:  # its values are agreement patterns, not classes, so keep it apart
        pattern_map, pattern_shares = maps[2], shares[2, :len(AGREEMENT_COLORS)]
        maps, shares = np.delete(maps, 2, axis=0), np.delete(shares, 2, axis=0)

    with rasterio.open(find_one(raw / park / "imagery", "*.tif")) as src:
        crs = src.crs
        transform = (src.transform @ rasterio.Affine.translation(left, top)
                     @ rasterio.Affine.scale(args.cell))
    height, width = maps.shape[1:]
    with rasterio.open(find_one(raw / park / "vegmap", "*_3m.tif")) as src, \
            WarpedVRT(src, crs=crs, transform=transform, width=width, height=height,
                      resampling=Resampling.nearest) as vrt:
        mapped = vrt.read_masks(1) > 0

    out = args.out or ROOT / "maps" / park
    out.mkdir(parents=True, exist_ok=True)
    cell_m = transform.a
    place = PARK_NAMES.get(park, park)
    rgbs = [colorize(m, mapped, COLORS) for m in maps]
    for name, title, rgb, share in zip(names, titles, rgbs, shares):
        save_map(out / f"{name}.png", rgb, cell_m, f"Predicted land cover, {place}: {title}",
                 CLASSES, share, COLORS)

    fig, axes = plt.subplots(1, len(titles), figsize=(6 * len(titles), 7.2), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.1, 1, 0.9))
    for i, (ax, rgb, title) in enumerate(zip(axes, rgbs, titles)):
        draw(ax, rgb, cell_m, title, i == 0)
    legend(fig, CLASSES, COLORS, loc="lower center", ncols=len(CLASSES) + 1, fontsize=11,
           columnspacing=1.4, handlelength=1.4)
    fig.savefig(out / "comparison.png", dpi=300)
    plt.close(fig)

    for name, m in zip([*names, "nps_map"], maps):
        write_geotiff(out / f"{name}.tif", m, CLASSES, COLORS, crs, transform)
    write_shares(out / "class_shares.csv", ["class", *names, "nps_map"], CLASSES, shares)

    if compare:
        a, b = names
        patterns = ["All three agree", f"Only {b} differs", f"Only {a} differs",
                    "Only the NPS map differs", "All three differ"]
        save_map(out / "agreement.png", colorize(pattern_map, mapped, AGREEMENT_COLORS), cell_m,
                 f"Agreement at {place}: {titles[0]}, {titles[1]} and the NPS map", patterns,
                 pattern_shares, AGREEMENT_COLORS)
        write_geotiff(out / "agreement.tif", pattern_map, patterns, AGREEMENT_COLORS, crs, transform)
        write_shares(out / "agreement_shares.csv", ["pattern", "share"], patterns,
                     pattern_shares[None])
    print(f"Saved maps in {out}")


if __name__ == "__main__":
    main()
