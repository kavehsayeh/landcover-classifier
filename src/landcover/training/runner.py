"""Glue between configs/default.yaml and the dataset, task and Lightning trainer."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from landcover.classes import CLASSES
from landcover.data.dataset import ChipDataset, ChipDatasetConfig, class_pixel_counts, class_weights
from landcover.training.task import SegmentationTask

STAGE_KEYS = ("epochs", "lr", "encoder_lr_mult", "freeze_encoder", "unfreeze_last_n", "seed",
              "cycle_epochs", "min_gain", "max_hours")


def dataset_config(cfg: dict) -> ChipDatasetConfig:
    return ChipDatasetConfig(
        bands=tuple(cfg["imagery"]["bands"]),
        terrain=tuple(cfg["model"].get("terrain", [])),
        pixel_size_m=float(cfg["model"].get("pixel_size_m", 1.0)),
        elevation_max_m=cfg["model"].get("elevation_max_m"),  # absent in runs made before the cap
    )


def make_dataset(cfg: dict, root: Path, split: str, augment: bool = False,
                 limit: int | None = None) -> ChipDataset:
    return ChipDataset(root / cfg["paths"]["chips"], split, dataset_config(cfg), augment=augment,
                       limit=limit, seed=cfg["train"].get("seed", 0))


def make_loader(ds: ChipDataset, cfg: dict, shuffle: bool) -> DataLoader:
    workers = int(cfg["train"].get("num_workers", 0))
    return DataLoader(ds, batch_size=int(cfg["train"]["batch_size"]), shuffle=shuffle,
                      num_workers=workers, pin_memory=True, drop_last=shuffle,
                      persistent_workers=workers > 0)


def stage_settings(cfg: dict, stage: str) -> dict:
    stages = cfg["train"]["stages"]
    if stage not in stages:
        raise ValueError(f"Unknown stage {stage!r}; config has {list(stages)}")
    settings = dict(stages[stage])
    unknown = set(settings) - set(STAGE_KEYS)
    if unknown:
        raise ValueError(f"Unknown keys in train.stages.{stage}: {sorted(unknown)}")
    if settings.get("cycle_epochs") and settings["epochs"] % settings["cycle_epochs"]:
        raise ValueError(f"train.stages.{stage}: epochs ({settings['epochs']}) must be a multiple of "
                         f"cycle_epochs ({settings['cycle_epochs']})")
    return settings


def make_task(cfg: dict, root: Path, model_name: str, stage: str, train_ds: ChipDataset,
              init_from: str | None = None) -> SegmentationTask:
    settings = stage_settings(cfg, stage)
    options = dict(cfg["model"].get(model_name) or {})
    if model_name.startswith("clay") and options.get("checkpoint"):
        if init_from:
            options["checkpoint"] = None  # weights come from the earlier run instead
        else:
            ckpt = Path(options["checkpoint"])
            options["checkpoint"] = str(ckpt if ckpt.is_absolute() else root / ckpt)
    power = float(cfg["train"].get("class_weight_power", 0.0))
    weights = None
    if power > 0:
        weights = class_weights(class_pixel_counts(train_ds.rows), power).tolist()
    return SegmentationTask(
        model_name=model_name, num_classes=len(CLASSES), wavelengths=train_ds.wavelengths,
        n_terrain=len(train_ds.cfg.terrain), model_options=options, lr=float(settings["lr"]),
        encoder_lr_mult=float(settings.get("encoder_lr_mult", 0.1)),
        weight_decay=float(cfg["train"].get("weight_decay", 0.01)),
        warmup_frac=float(cfg["train"].get("warmup_frac", 0.05)), class_weights=weights,
        freeze_encoder=bool(settings.get("freeze_encoder", False)),
        unfreeze_last_n=settings.get("unfreeze_last_n"), init_from=init_from,
        cycles=int(settings["epochs"]) // int(settings.get("cycle_epochs") or settings["epochs"]),
    )


def load_task(checkpoint: Path) -> SegmentationTask:
    """Rebuild a trained task from its checkpoint, for scoring or prediction.

    All weights are in the checkpoint, so the Clay file, the ImageNet weights and the earlier run
    that training started from are not needed.
    """
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    options = dict(ckpt["hyper_parameters"].get("model_options") or {})
    options.pop("checkpoint", None)
    if "encoder_weights" in options:
        options["encoder_weights"] = None
    task = SegmentationTask(**{**ckpt["hyper_parameters"], "model_options": options,
                               "init_from": None})
    task.load_state_dict(ckpt["state_dict"])
    return task
