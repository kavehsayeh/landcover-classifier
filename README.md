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

# Everything, including the NAIP mosaics (about 32 GB of zips, more once unpacked)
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

## Training

The Clay encoder is vendored in `src/landcover/models/clay_encoder.py` (Apache-2.0, from the Clay Foundation repo), because the `claymodel` package on PyPI pins an old torch. Download the v1.5 weights (5.16 GB, of which the encoder used here is about 1.25 GB) once:

```bash
mkdir -p checkpoints
wget -O checkpoints/clay-v1.5.ckpt https://huggingface.co/made-with-clay/Clay/resolve/main/v1.5/clay-v1.5.ckpt
```

Then train in stages. Settings for each stage live under `train.stages` in `configs/default.yaml`.

```bash
# 1. Clay, encoder frozen: only the head trains (cheap)
python scripts/train.py --model clay --stage head
# 2. Clay, full fine tune starting from stage 1 (encoder at a tenth of the head's learning rate)
python scripts/train.py --model clay --stage full --init-from runs/clay_head/checkpoints/best.ckpt
# 3. UNet baseline (ResNet-34, ImageNet weights) trained end to end
python scripts/train.py --model unet --stage baseline
# 4. Head baseline: Clay's own example head on the same frozen encoder
python scripts/train.py --model clay_example --stage head
# Optional: our head without terrain, to separate the head design from the terrain input
python scripts/train.py --model clay --stage head --terrain --name clay_head_no_terrain
# Optional: up to about 3 h more training for a finished head run, stopping early if it stalls
python scripts/train.py --model clay --stage head_long --init-from runs/clay_head/checkpoints/best.ckpt
python scripts/train.py --model clay_example --stage head_long --init-from runs/clay_example_head/checkpoints/best.ckpt

# See on the validation chips whether weaker or stronger class weights would have scored better
python scripts/sweep_class_weights.py runs/unet_baseline/checkpoints/best.ckpt
# Then score the held-out park once at the beta it picked
python scripts/evaluate.py runs/unet_baseline/checkpoints/best.ckpt --beta 0.8

# Score any run on the held-out park (Mount Rainier)
python scripts/evaluate.py runs/clay_full/checkpoints/best.ckpt
```

| Piece | Choice |
|---|---|
| Inputs | 4 NAIP bands, standardised with Clay's NAIP statistics; elevation (capped at 2,800 m, about the highest in the training park; Mount Rainier reaches 4,390 m) and slope from the DEM |
| Clay model | Clay v1.5 encoder (8 px patches, 24 blocks). The head reads blocks 6, 12, 18 and 24, upsamples to full resolution, and fuses a small conv stem over the bands plus terrain. Terrain enters the head, not the encoder, because Clay's patch embedding expects wavelengths. |
| Head baseline | `clay_example`: the head from Clay's own segmentation example (last block only, two 3x3 convs, PixelShuffle x8, no terrain, about 26 M parameters), trained with the same frozen encoder, chips, loss and epochs as stage 1 |
| Clay metadata | One lat/lon per park and a fixed mid-July stamp, since the mosaics mix years and chips don't store coordinates |
| Loss | Cross entropy, ignoring 255, with class weights proportional to frequency^-0.5, capped at 10x (`class_weight_power`) |
| Class weight sweep | Predicts argmax_c [z_c - beta log w_c], with z the logits and w the loss weights. In the ideal case this equals training with `class_weight_power` x (1 - beta), so no retraining is needed. Validation chips only, never the test park. Saved as `runs/<run>/class_weight_sweep_val.json` |
| Augmentation | Random flips and 90 degree rotations |
| Schedule | AdamW, linear warmup then cosine to zero; bf16 mixed precision |
| Longer head runs | `head_long` starts from a finished run's best weights with a new optimizer and repeats the head schedule in cycles of 7 epochs, at most 3 cycles. Let b_k be the best val mIoU up to the end of cycle k, and b_0 the starting checkpoint's. Training stops once b_k - b_(k-1) < 0.003, or when another cycle would end after 3.5 h. Scores are compared only at cycle ends, because val mIoU drops when the learning rate restarts and recovers as it falls |
| Checkpoints | `runs/<model>_<stage>/checkpoints/best.ckpt` (best val mIoU, weights only, so a run cannot be resumed from it); metrics in `runs/<run>/logs/` as CSV |
| Evaluation | Overall accuracy, mIoU, macro F1, per-class IoU/precision/recall and the confusion matrix, saved as `runs/<run>/eval_<split>.json` |

For a quick check that everything runs on your machine before renting a GPU, train the UNet for a few steps on CPU:

```bash
python scripts/train.py --model unet --stage baseline --limit 64 --max-steps 5 --precision 32-true --workers 0
```

## Independent accuracy check

The NPS map is itself a model's prediction, so `evaluate.py` measures agreement with that map, not accuracy on the ground. This check asks who is right where they differ, using points labelled by eye without seeing any of the answers. It compares the map with one model or two, each at the beta chosen for it on the validation chips. Fix the models and their betas first, then do this once.

```bash
# 1. Predict Mount Rainier with each model. Stop with Ctrl-C at any time and rerun to continue.
python scripts/predict.py runs/unet_baseline/checkpoints/best.ckpt --beta 0.7
python scripts/predict.py runs/clay_full/checkpoints/best.ckpt --beta 0.6
# 2. Draw 300 points where the three don't all agree and 100 where they do
python scripts/pick_points.py runs/unet_baseline/predictions_test_beta0.7 \
    runs/clay_full/predictions_test_beta0.6
# 3. Open labeling/unet_baseline_vs_clay_full/label.html, label the points, and save labels.csv
# 4. Compare
python scripts/score_points.py labeling/unet_baseline_vs_clay_full labels.csv
```

The page shows each point in natural colour and infrared, without any answer. Don't open `answers_do_not_open.csv` until you have finished. Labels are kept in the browser as you go, and the page can also save them to a file and load them back.

| Piece | How it works |
|---|---|
| Predictions | `predict.py` takes chips in one fixed random order for every model, so a part-finished model already covers a random sample of the park. `pick_points.py` uses the chips that every model has done. A finished model also gets its `eval_test_beta<beta>.json`, the same as from `evaluate.py --beta`. |
| Class rules | The page's guide follows the park's [map class key and descriptions](https://irma.nps.gov/DataStore/Reference/Profile/2285187), so that a label means the same as a map class. For example, ground with more than about 10% plants is a plant class even if most of it is bare. The photo cues are general photo reading, not from the park. |
| Sampling | With two models a pixel has one of five patterns: all agree, the map alone, either model alone, or all different. The 300 points are split over the last four by their share of the park, with at least 20 each. Pixels are random within a pattern, at most one per chip. Pixels within 16 m of a chip border and masked pixels are left out. |
| Accuracy | Each pattern is weighted by its share of the park, so drawing more points where they differ does not distort the result. |
| Gaps | Where two of them agree they are right or wrong together, so the gap between them comes only from the patterns where they differ. One set of labels gives all three gaps, each with a 95% interval. |
| Edges | Points within 6 m of a map class boundary are also reported separately, since small shifts between map and photo matter most there. |
| Limits | Labels come from the same photos the models saw, by one person. Points marked unsure or bad image are left out, so the result covers only ground that can be judged from a photo. |

## Maps for the report

`make_maps.py` joins the chips saved by `predict.py` into maps of the whole test area. It needs every chip, so let both predictions finish. If you are doing the blind check above, finish labelling before you look at the maps.

```bash
python scripts/make_maps.py runs/unet_baseline/predictions_test_beta0.7 \
    runs/clay_full/predictions_test_beta0.6
```

This writes one PNG per model, the models next to the NPS map (`comparison.png`), GeoTIFFs of all three, and `class_shares.csv` to `maps/MORA/`.

| Piece | How it works |
|---|---|
| Joining | Chips lie on a regular grid without overlap, so each goes to its own place unchanged |
| Cell size | Each 16 x 16 px cell (16 m) shows its most common class. Pixels masked in the NPS map don't vote, and a cell with fewer than half its pixels left is grey. Change it with `--cell` |
| Class shares | Counted on the 1 m pixels, not the 16 m cells, over the same pixels for every map |
| Grey areas | Places the NPS map covers but we don't score: development, roads, burned areas, timberland with uncertain vegetation, and chips that were dropped |
| Extent | The NPS map reaches past the park boundary, and so do these maps |
