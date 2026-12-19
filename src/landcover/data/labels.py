"""Turn a park's VMI map raster into class-id and wetland rasters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from landcover.classes import IGNORE_INDEX, MapUnit


def read_vat(dbf_path: Path) -> dict[int, str]:
    """Read the raster attribute table: raster value -> VMI map unit code (e.g. 3 -> 'C20').

    Raster values are numbered per park, so the codes must come from each park's own table.
    """
    from dbfread import DBF

    return {int(r["Value"]): str(r["Code"]).strip() for r in DBF(str(dbf_path))}


def build_luts(vat: dict[int, str], units: dict[str, MapUnit]) -> tuple[np.ndarray, np.ndarray]:
    """Lookup tables from raster value to class id and to wetland flag (0/1, 255 = unknown)."""
    missing = sorted(set(vat.values()) - set(units))
    if missing:
        raise KeyError(f"Map units missing from the crosswalk: {missing}")
    class_lut = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    wet_lut = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    for value, code in vat.items():
        class_lut[value] = units[code].class_id
        wet_lut[value] = int(units[code].is_wetland)
    return class_lut, wet_lut


def remap_raster(src_path: Path, class_lut: np.ndarray, wet_lut: np.ndarray, out_path: Path) -> Path:
    """Write a 2-band uint8 GeoTIFF on the map's own grid: band 1 class id, band 2 wetland flag.

    Nodata and masked map units (developed, disturbed) become 255.
    """
    with rasterio.open(src_path) as src:
        if src.count != 1 or src.dtypes[0] != "uint8":
            raise ValueError(f"{src_path}: expected one uint8 band, got {src.count} {src.dtypes}")
        profile = src.profile | {"count": 2, "nodata": IGNORE_INDEX, "compress": "deflate",
                                 "tiled": True, "blockxsize": 256, "blockysize": 256}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **profile) as dst:
            for _, window in src.block_windows(1):
                values = src.read(1, window=window)
                dst.write(class_lut[values], 1, window=window)
                dst.write(wet_lut[values], 2, window=window)
            dst.set_band_description(1, "class_id")
            dst.set_band_description(2, "is_wetland")
    return out_path
