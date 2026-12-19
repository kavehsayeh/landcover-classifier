"""Build an elevation raster on the label grid from USGS 3DEP 1/3 arc-second tiles."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject, transform_bounds


def tiles_for_bounds(west: float, south: float, east: float, north: float) -> list[str]:
    """3DEP tile names (e.g. 'n47w122') covering a lon/lat box. Tiles are named by NW corner."""
    tiles = []
    for lat in range(math.floor(south) + 1, math.ceil(north) + 1):
        for lon in range(math.floor(west), math.ceil(east)):
            tiles.append(f"n{lat:02d}w{-lon:03d}")
    return tiles


def build_dem(reference: Path, out_path: Path, url_template: str) -> Path:
    """Write a float32 DEM (metres) matching the reference raster's grid, bilinear resampled.

    Tiles are read straight from the cloud-optimized GeoTIFFs, so only the needed part downloads.
    """
    with rasterio.open(reference) as ref:
        dst_crs, dst_transform = ref.crs, ref.transform
        height, width = ref.height, ref.width
        bounds = transform_bounds(ref.crs, "EPSG:4269", *ref.bounds, densify_pts=21)
    pad = 0.01
    padded = (bounds[0] - pad, bounds[1] - pad, bounds[2] + pad, bounds[3] + pad)
    urls = [f"/vsicurl/{url_template.format(tile=t)}" for t in tiles_for_bounds(*padded)]
    print(f"  merging {len(urls)} 3DEP tiles")
    sources = [rasterio.open(u) for u in urls]
    try:
        mosaic, mosaic_transform = merge(sources, bounds=padded, nodata=-999999.0)
        src_crs = sources[0].crs
    finally:
        for s in sources:
            s.close()
    dem = np.full((height, width), np.nan, dtype=np.float32)
    reproject(mosaic[0], dem, src_transform=mosaic_transform, src_crs=src_crs, src_nodata=-999999.0,
              dst_transform=dst_transform, dst_crs=dst_crs, dst_nodata=np.nan,
              resampling=Resampling.bilinear)
    profile = {"driver": "GTiff", "dtype": "float32", "count": 1, "height": height, "width": width,
               "crs": dst_crs, "transform": dst_transform, "nodata": np.nan, "compress": "deflate",
               "predictor": 3, "tiled": True, "blockxsize": 256, "blockysize": 256}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(dem, 1)
        dst.set_band_description(1, "elevation_m")
    return out_path
