# Landcover classifier

Natural land cover segmentation for Pacific Northwest national parks, built by fine tuning a pretrained Earth observation model on NPS vegetation inventory maps.

## Plan

| Piece | Choice |
|---|---|
| Parks | Mount Rainier (MORA, test), North Cascades (NOCA, train/val). Olympic (OLYM) was dropped because its imagery file is corrupt. |
| Labels | NCCN Vegetation Mapping Inventory maps (2020-21, 3 m), 67 map units bucketed into 8 lifeform classes |
| Imagery | Each project's NAIP 2009-2015 merged mosaic |
| Extra band | USGS 3DEP 10 m DEM |
| Model | Clay v1.5 encoder + segmentation head; UNet baseline; LandSegmenter zero-shot for comparison |
| Compute | RunPod L40S (target under about $40 of GPU time) |

## Classes

`data/crosswalk/vmi_class_crosswalk.csv` maps each VMI map unit to a lifeform group and an `is_wetland` flag, following the 2021 project reports (NRR 2021/2253-2255).

| id | class |
|---|---|
| 0 | Conifer |
| 1 | Broadleaf tree |
| 2 | Tall shrub |
| 3 | Shrubland |
| 4 | Herbaceous |
| 5 | Rock barren |
| 6 | Snow and ice |
| 7 | Water |
| 255 | Ignored (developed, other disturbed, nodata) |

## Layout

```
configs/            experiment configs (YAML)
data/crosswalk/     VMI map unit -> class crosswalk (raw rasters live outside git)
src/landcover/      package: classes, data prep, models, training
scripts/            command line entry points
tests/              pytest suite
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Preparing data

`scripts/prepare_data.py` runs four steps per park. Run them all, or pick with `--parks` and `--steps`.

```bash
# Quick look: labels and elevation only (about 160 MB of downloads)
python scripts/prepare_data.py --steps download labels dem --skip-imagery

# Everything, including the NAIP mosaics (about 70 GB of zips, more once unpacked)
python scripts/prepare_data.py
```

| Step | What it does | Output |
|---|---|---|
| `download` | Fetches each park's VMI map and NAIP 2009-15 orthomosaic from the NPS DataStore (`configs/sources.yaml`) and unpacks them. The mosaic zips use Deflate64, so this needs `7z` or `unzip` installed. | `data/raw/<PARK>/` |
| `labels` | Maps the VMI raster to the 8 class ids through the crosswalk, using each park's own attribute table. Masked units and nodata become 255. A second band keeps the wetland flag. | `data/interim/<PARK>/labels.tif` (3 m) |
| `dem` | Reads the USGS 3DEP 1/3 arc-second tiles straight from S3 and resamples them onto the label grid. | `data/interim/<PARK>/dem.tif` |
| `chips` | Cuts 256 px chips on the imagery grid, with labels and elevation warped to match. Mount Rainier is held out entirely as the test set (`split.test_parks`). North Cascades is split into train and val by 2.56 km blocks, so all chips in a block share a split. `chips.keep_fraction` (now 1.0) can thin train and val, picking train chips with a bias toward rare classes and val chips uniformly. Every test chip is kept, so the held-out park is scored in full. | `data/chips/<split>/<chip>.npz`, `data/chips/index.csv` |

Each `.npz` holds `image` (bands x 256 x 256, uint8), `dem` (metres, float32), `label` (uint8, 255 = ignore) and `wetland` (0/1).

Mosaic sizes: Mount Rainier 10.6 GB, North Cascades 21.2 GB and Olympic 38.1 GB. If a download drops, the script resumes it from where it stopped, retrying with backoff; rerunning the script also picks up a leftover `.part` file. Mount Rainier is the smallest download, so it's a good first run, but all of its chips go to test. Training uses North Cascades.

**Olympic is not used.** The DataStore copy of `olymortho.zip` is corrupt: the image `a17_olym_naipmerge_shadow_matched.tif` stops decompressing about 3.19 GB into its 31.8 GB, with both 7-Zip and unzip, and the server's own copy breaks at the same spot. Its entry is still in `configs/sources.yaml` in case NPS replaces the file.
