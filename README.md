# Landcover classifier

Natural land cover segmentation for Pacific Northwest national parks, built by fine tuning a pretrained Earth observation model on NPS vegetation inventory maps.

## Plan

| Piece | Choice |
|---|---|
| Parks | Mount Rainier (MORA), North Cascades (NOCA), Olympic (OLYM) |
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
