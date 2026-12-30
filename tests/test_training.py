import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from landcover.classes import CLASSES, IGNORE_INDEX
from landcover.data.dataset import (
    ChipDataset,
    ChipDatasetConfig,
    class_weights,
    metadata_vectors,
    random_dihedral,
    slope_degrees,
    terrain_features,
)
from landcover.models.clay import ClaySegmenter, load_clay_encoder
from landcover.models.clay_encoder import Encoder
from landcover.training import stopping
from landcover.training.metrics import scores_from_confusion, update_confusion
from landcover.training.runner import stage_settings
from landcover.training.task import SegmentationTask

TINY_CLAY = {"patch_size": 8, "dim": 64, "depth": 4, "heads": 2, "dim_head": 32, "mlp_ratio": 2.0}
WAVES = [0.65, 0.56, 0.48, 0.842]


def _make_chips(root, n_train=6, n_val=3, size=64):
    rng = np.random.default_rng(0)
    rows = []
    for split, n in (("train", n_train), ("val", n_val)):
        for i in range(n):
            label = rng.integers(0, len(CLASSES), (size, size)).astype(np.uint8)
            label[:4] = IGNORE_INDEX
            path = root / split / f"NOCA_{i:06d}_000000.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path, image=rng.integers(1, 255, (4, size, size)).astype(np.uint8),
                dem=(1000 + rng.random((size, size)) * 50).astype(np.float32), label=label,
                wetland=np.zeros((size, size), np.uint8))
            counts = np.bincount(label[label != IGNORE_INDEX], minlength=len(CLASSES))
            rows.append({"chip_id": path.stem, "park": "NOCA", "split": split,
                         "path": f"{split}/{path.name}",
                         **{f"n_{k}": int(c) for k, c in enumerate(counts)}})
    with open(root / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root


def _batch(ds, n=2):
    return torch.utils.data.default_collate([ds[i] for i in range(n)])


def test_dataset_item_shapes(tmp_path):
    ds = ChipDataset(_make_chips(tmp_path), "train")
    item = ds[0]
    assert len(ds) == 6
    assert item["image"].shape == (4, 64, 64) and item["image"].dtype == torch.float32
    assert item["terrain"].shape == (2, 64, 64)
    assert item["label"].dtype == torch.int64 and item["label"][0, 0] == IGNORE_INDEX
    assert item["time"].shape == (4,) and item["latlon"].shape == (4,)
    assert ds.wavelengths == WAVES


def test_dataset_terrain_choice_and_limit(tmp_path):
    ds = ChipDataset(_make_chips(tmp_path), "train", ChipDatasetConfig(terrain=("elevation",)),
                     limit=2)
    assert len(ds) == 2 and ds[0]["terrain"].shape == (1, 64, 64)


def test_slope_of_a_plane():
    y, x = np.mgrid[0:10, 0:10].astype(np.float32)
    assert np.allclose(slope_degrees(x * 1.0, 1.0), 45.0)  # rises 1 m per 1 m pixel
    assert np.allclose(slope_degrees(y * 0.0, 1.0), 0.0)


def test_elevation_cap():
    dem = np.array([[1200.0, 2800.0, 4390.0]] * 3, np.float32)
    free = terrain_features(dem, ChipDatasetConfig(terrain=("elevation",)))
    capped = terrain_features(dem, ChipDatasetConfig(terrain=("elevation",), elevation_max_m=2800))
    assert np.allclose(free[0, 0], [0.0, 2.0, 3.9875])
    assert np.allclose(capped[0, 0], [0.0, 2.0, 2.0])
    # Slope still comes from the real elevations
    steep = terrain_features(dem, ChipDatasetConfig(terrain=("slope",), elevation_max_m=2800))
    assert steep[0, 0, 2] > 1.9


def test_dihedral_keeps_arrays_aligned():
    rng = np.random.default_rng(3)
    a = np.arange(16).reshape(1, 4, 4)
    for _ in range(8):
        img, lab = random_dihedral(rng, a, a[0].copy())
        assert np.array_equal(img[0], lab)


def test_metadata_vectors_are_unit_circles():
    time, latlon = metadata_vectors("MORA", ChipDatasetConfig())
    assert np.allclose(time[0] ** 2 + time[1] ** 2, 1) and np.allclose(latlon[2] ** 2 + latlon[3] ** 2, 1)


def test_class_weights_favour_rare_classes():
    w = class_weights(np.array([900.0, 90.0, 10.0, 0.0]), power=0.5)
    assert w[0] < w[1] < w[2] and w[3] == 0
    assert np.isclose((w * np.array([0.9, 0.09, 0.01, 0])).sum(), 1.0)
    assert np.allclose(class_weights(np.array([5.0, 1.0]), power=0.0), 1.0)


def test_scores_from_confusion():
    cm = torch.zeros(3, 3, dtype=torch.long)
    target = torch.tensor([0, 0, 1, 1, IGNORE_INDEX])
    preds = torch.tensor([0, 1, 1, 1, 2])
    update_confusion(cm, preds, target)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]
    s = scores_from_confusion(cm, ("a", "b", "c"))
    assert s["overall_accuracy"] == pytest.approx(0.75)
    assert s["per_class"]["a"]["iou"] == pytest.approx(0.5)
    assert s["per_class"]["b"]["iou"] == pytest.approx(2 / 3)
    assert s["miou"] == pytest.approx((0.5 + 2 / 3) / 2)  # class c absent, left out of the mean


def test_clay_segmenter_forward_and_freezing(tmp_path):
    ds = ChipDataset(_make_chips(tmp_path), "train")
    model = ClaySegmenter(len(CLASSES), WAVES, n_terrain=2, feature_layers=(2, 4),
                          head_channels=64, encoder_kwargs=TINY_CLAY)
    out = model(_batch(ds))
    assert out.shape == (2, len(CLASSES), 64, 64)
    model.set_encoder_trainable(False)
    assert not model.encoder_parameters() and model.head_parameters()
    model.set_encoder_trainable(True, last_n_blocks=1)
    trainable = {n for n, p in model.encoder.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(("transformer.layers.3.", "transformer.norm."))
                             for n in trainable)


@pytest.mark.parametrize("trainable", [True, False])
def test_clay_respects_outer_no_grad(tmp_path, trainable):
    batch = _batch(ChipDataset(_make_chips(tmp_path), "train"))
    model = ClaySegmenter(len(CLASSES), WAVES, n_terrain=2, feature_layers=(2, 4),
                          head_channels=64, encoder_kwargs=TINY_CLAY)
    model.set_encoder_trainable(trainable)

    def features():
        return model._encode(batch["image"], batch["time"], batch["latlon"])

    assert all(f.requires_grad == trainable for f in features())
    with torch.no_grad():
        assert not any(f.requires_grad for f in features())
        assert not model(batch).requires_grad


def test_frozen_unet_encoder_does_not_change(tmp_path):
    import lightning as L
    ds = ChipDataset(_make_chips(tmp_path), "train")
    task = SegmentationTask("unet", len(CLASSES), WAVES, 2,
                            {"encoder": "resnet18", "encoder_weights": None}, lr=1e-2,
                            freeze_encoder=True, warmup_frac=0.0)
    net = task.model.net
    before = {k: v.clone() for k, v in net.state_dict().items()}  # includes BatchNorm statistics
    trainer = L.Trainer(max_epochs=2, accelerator="cpu", logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, num_sanity_val_steps=0)
    loader = torch.utils.data.DataLoader(ds, batch_size=2)
    trainer.fit(task, loader, torch.utils.data.DataLoader(ChipDataset(tmp_path, "val"), batch_size=2))
    changed = {k for k, v in net.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and not any(k.startswith("encoder.") for k in changed)
    # Unfreezing brings BatchNorm updates back
    task.model.train()
    assert not net.encoder.bn1.training
    task.model.set_encoder_trainable(True)
    assert net.encoder.bn1.training and task.model.encoder_parameters()


def test_clay_example_head(tmp_path):
    ds = ChipDataset(_make_chips(tmp_path), "train", ChipDatasetConfig(terrain=()))
    model = ClaySegmenter(len(CLASSES), WAVES, n_terrain=0, head="clay_example",
                          encoder_kwargs=TINY_CLAY)
    assert model.feature_layers == (TINY_CLAY["depth"],)
    model.set_encoder_trainable(False)
    assert model(_batch(ds)).shape == (2, len(CLASSES), 64, 64)
    # Full-size head matches Clay's example: 1024 -> 512 -> 512 -> 64*8*8, then 64 -> classes
    big = ClaySegmenter(len(CLASSES), WAVES, n_terrain=0, head="clay_example",
                        encoder_kwargs={**TINY_CLAY, "dim": 1024, "depth": 1, "heads": 1})
    n_head = sum(p.numel() for p in big.head_parameters())
    assert 25e6 < n_head < 27e6


def test_fusion_head_without_terrain(tmp_path):
    ds = ChipDataset(_make_chips(tmp_path), "train", ChipDatasetConfig(terrain=()))
    assert ds[0]["terrain"].shape == (0, 64, 64)
    model = ClaySegmenter(len(CLASSES), WAVES, n_terrain=0, feature_layers=(2, 4),
                          head_channels=64, encoder_kwargs=TINY_CLAY)
    assert model(_batch(ds)).shape == (2, len(CLASSES), 64, 64)


def test_encoder_keeps_float32_residuals_under_autocast():
    enc = Encoder(**TINY_CLAY)
    seen = []
    enc.transformer.layers[0][0].register_forward_pre_hook(lambda m, a: seen.append(a[0].dtype))
    time, latlon = (torch.from_numpy(v)[None] for v in metadata_vectors("NOCA", ChipDatasetConfig()))
    with torch.autocast("cpu", torch.bfloat16):
        enc.forward_features(torch.randn(1, 4, 64, 64), time, latlon, torch.tensor(1.0),
                             torch.tensor(WAVES), (4,))
    assert seen == [torch.float32]


def test_clay_checkpoint_loading(tmp_path):
    src = Encoder(**TINY_CLAY)
    state = {f"model.encoder.{k}": v for k, v in src.state_dict().items()}
    state["model.decoder.dummy"] = torch.zeros(1)
    torch.save({"state_dict": state}, tmp_path / "clay.ckpt")
    dst = Encoder(**TINY_CLAY)
    load_clay_encoder(dst, tmp_path / "clay.ckpt")
    assert torch.equal(dst.cls_token, src.cls_token)
    torch.save({"state_dict": {"model.decoder.x": torch.zeros(1)}}, tmp_path / "bad.ckpt")
    with pytest.raises(ValueError):
        load_clay_encoder(dst, tmp_path / "bad.ckpt")


@pytest.mark.parametrize("model_name,options", [
    ("unet", {"encoder": "resnet18", "encoder_weights": None}),
    ("clay", {"feature_layers": [2, 4], "head_channels": 64, "encoder_kwargs": TINY_CLAY}),
    ("clay_example", {"encoder_kwargs": TINY_CLAY}),
])
def test_training_runs_end_to_end(tmp_path, model_name, options):
    import lightning as L
    ds = ChipDataset(_make_chips(tmp_path), "train")
    task = SegmentationTask(model_name, len(CLASSES), WAVES, 2, options, lr=1e-2,
                            freeze_encoder=model_name.startswith("clay"), warmup_frac=0.0)
    loader = torch.utils.data.DataLoader(ds, batch_size=2)
    val = torch.utils.data.DataLoader(ChipDataset(tmp_path, "val"), batch_size=2)
    trainer = L.Trainer(max_steps=6, accelerator="cpu", logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, num_sanity_val_steps=0)
    trainer.fit(task, loader, val)
    assert task.last_scores is not None and 0 <= task.last_scores["miou"] <= 1
    if model_name.startswith("clay"):  # frozen encoder must not have changed
        assert not any(p.requires_grad for p in task.model.encoder.parameters())


def _learning_rates(cycles, steps):
    task = SegmentationTask("clay_example", len(CLASSES), WAVES, 0, {"encoder_kwargs": TINY_CLAY},
                            lr=1e-3, freeze_encoder=True, warmup_frac=0.1, cycles=cycles)
    task.trainer = SimpleNamespace(estimated_stepping_batches=steps)
    conf = task.configure_optimizers()
    rates = []
    for _ in range(steps + 1):
        rates.append(conf["optimizer"].param_groups[0]["lr"])
        conf["optimizer"].step()
        conf["lr_scheduler"]["scheduler"].step()
    return np.array(rates)


def test_learning_rate_cycles_repeat_the_single_schedule():
    one, three = _learning_rates(1, 40), _learning_rates(3, 120)
    assert np.isclose(one.max(), 1e-3) and one[39] < 1e-5 and one[40] == 0
    assert np.allclose(three[:120], np.tile(one[:40], 3)) and three[120] == 0


@pytest.mark.parametrize("scores,max_hours,stops_after", [
    ([0.58, 0.61, 0.59, 0.62, 0.60, 0.63], None, 6),  # every cycle gains, despite each restart's dip
    ([0.58, 0.61, 0.59, 0.612, 0.60, 0.63], None, 4),  # the second cycle gains 0.002 only
    ([0.58, 0.60, 0.59, 0.62, 0.60, 0.63], None, 2),  # the first does not beat the start
    ([0.58, 0.61, 0.59, 0.62, 0.60, 0.63], 5.0, 4),  # a third 2 h cycle would end after 6 h
])
def test_cycle_stopping(monkeypatch, scores, max_hours, stops_after):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(stopping.time, "monotonic", lambda: clock.now)
    trainer = SimpleNamespace(callback_metrics={}, max_epochs=6, should_stop=False)
    callback = stopping.CycleStopping(cycle_epochs=2, min_gain=0.003, max_hours=max_hours)
    callback.set_start(0.60)
    callback.on_train_start(trainer, None)
    for trainer.current_epoch, score in enumerate(scores):
        clock.now += 3600.0
        trainer.callback_metrics["val/miou"] = torch.tensor(score)
        callback.on_train_epoch_end(trainer, None)
        if trainer.should_stop:
            break
    assert trainer.current_epoch + 1 == stops_after


def test_cycle_stopping_ends_a_real_run_and_keeps_its_last_epoch(tmp_path):
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    ds = ChipDataset(_make_chips(tmp_path), "train", ChipDatasetConfig(terrain=()))
    task = SegmentationTask("clay_example", len(CLASSES), WAVES, 0, {"encoder_kwargs": TINY_CLAY},
                            freeze_encoder=True, cycles=3)
    callback = stopping.CycleStopping(cycle_epochs=1, min_gain=0.003)
    callback.set_start(1.0)  # nothing can beat this
    checkpoint = ModelCheckpoint(tmp_path / "ckpt", monitor="val/miou", mode="max")
    trainer = L.Trainer(max_epochs=3, accelerator="cpu", logger=False, enable_progress_bar=False,
                        callbacks=[checkpoint, callback])
    trainer.fit(task, torch.utils.data.DataLoader(ds, batch_size=2),
                torch.utils.data.DataLoader(ChipDataset(tmp_path, "val", ds.cfg), batch_size=2))
    assert trainer.current_epoch == 1
    assert Path(checkpoint.best_model_path).exists()


def test_head_long_stage_settings():
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / "default.yaml").read_text())
    long, head = stage_settings(cfg, "head_long"), stage_settings(cfg, "head")
    assert long["lr"] == head["lr"] and long["freeze_encoder"] and long["min_gain"] > 0
    cfg["train"]["stages"]["head_long"]["epochs"] = 10
    with pytest.raises(ValueError, match="multiple of cycle_epochs"):
        stage_settings(cfg, "head_long")
