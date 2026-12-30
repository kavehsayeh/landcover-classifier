"""Prepare training chips for the land cover classifier.

Steps, for each park (run all, or pick with --steps):
  download  fetch the VMI map and NAIP orthomosaic zips from the NPS DataStore and unpack them
  labels    remap the VMI map to the 8 lifeform class ids plus a wetland flag (3 m grid)
  dem       build a 3DEP elevation raster on the label grid
  chips     cut aligned image / elevation / label chips on the imagery grid

Example:
  python scripts/prepare_data.py --parks MORA --steps labels dem
  python scripts/prepare_data.py            # everything, all parks (about 32 GB of imagery zips)
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import yaml

from landcover.classes import CLASSES, load_crosswalk
from landcover.data import chips as chipping
from landcover.data.dem import build_dem
from landcover.data.download import fetch_park, find_one
from landcover.data.labels import build_luts, read_vat, remap_raster

ROOT = Path(__file__).resolve().parents[1]
STEPS = ("download", "labels", "dem", "chips")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--sources", type=Path, default=ROOT / "configs" / "sources.yaml")
    parser.add_argument("--parks", nargs="+", help="Park codes (default: all in the config)")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    parser.add_argument("--skip-imagery", action="store_true",
                        help="Download only the vegetation maps (useful for a first look)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    sources = yaml.safe_load(args.sources.read_text())
    raw = ROOT / cfg["paths"]["raw"]
    interim = ROOT / cfg["paths"]["interim"]
    chip_dir = ROOT / cfg["paths"]["chips"]
    # Load crosswalk dict - key=str (original mapping unit code), value=MapUnit (custom class containing more data)
    units = load_crosswalk(ROOT / cfg["paths"]["crosswalk"]) 
    # Load chipping parameters
    chip_cfg = chipping.ChipConfig(**cfg["chips"], **cfg["split"])

    for park in args.parks or cfg["parks"]:
        spec = sources["parks"][park]
        print(f"== {park}: {spec['name']}")
        labels_tif = interim / park / "labels.tif"
        dem_tif = interim / park / "dem.tif"

        if "download" in args.steps:
            # download park data (with imagery depending on passed params)
            fetch_park(park, spec, raw, imagery=not args.skip_imagery)

        if "labels" in args.steps:
            vegmap = find_one(raw / park / "vegmap", "*_3m.tif") # read vegetation map
            vat = read_vat(vegmap.with_name(vegmap.name + ".vat.dbf")) # map numerical code to VMI code
            class_lut, wet_lut = build_luts(vat, units) # map numerical code to broad label
            remap_raster(vegmap, class_lut, wet_lut, labels_tif) # remap numerical codes to broad labels
            print(f"  wrote {labels_tif.relative_to(ROOT)}")

        if "dem" in args.steps:
            build_dem(labels_tif, dem_tif, sources["dem"]["url_template"])
            print(f"  wrote {dem_tif.relative_to(ROOT)}")

        if "chips" in args.steps:
            imagery = find_one(raw / park / "imagery", "*.tif") # read park imagery
            # Plan chip boundaries. Toss chips with many unlabeled regions. Split into train, test, and val.
            planned = chipping.plan_chips(park, imagery, labels_tif, chip_cfg)
            # Keep keep_fraction of the train and val chips (currently all of them). Below 1.0, train
            # chips are sampled to favour rare classes.
            selected = chipping.select_chips(planned, chip_cfg)
            # Process, write, and index chips. Data is now ready.
            rows = chipping.write_chips(selected, imagery, labels_tif, dem_tif, chip_dir, chip_cfg)
            chipping.write_index(rows, chip_dir / "index.csv")
            splits = Counter(r["split"] for r in rows)
            print(f"  {len(planned)} usable chips, {len(selected)} selected, {len(rows)} written "
                  f"({dict(splits)})")
            totals = [sum(r[f"n_{i}"] for r in rows) for i in range(len(CLASSES))]
            grand = sum(totals) or 1
            for name, n in zip(CLASSES, totals):
                print(f"    {name:<15} {100 * n / grand:5.1f}%")


if __name__ == "__main__":
    main()
