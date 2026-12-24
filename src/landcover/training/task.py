"""LightningModule that trains any of the segmentation models in landcover.models."""

from __future__ import annotations

import math
from pathlib import Path

import lightning as L
import torch
import torch.nn.functional as F

from landcover.classes import CLASSES, IGNORE_INDEX
from landcover.models import build_model
from landcover.training.metrics import scores_from_confusion, update_confusion


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_")


class SegmentationTask(L.LightningModule):
    """Cross-entropy training with separate learning rates for encoder and head.

    freeze_encoder=True trains only the head (stage 1). With freeze_encoder=False the encoder
    trains too, at lr * encoder_lr_mult; unfreeze_last_n limits that to the encoder's last N blocks
    (Clay only). The learning rate warms up linearly for warmup_frac of the steps, then follows a
    cosine to zero. With cycles > 1 that schedule repeats, each time over 1/cycles of the steps.
    """

    def __init__(self, model_name: str, num_classes: int, wavelengths: list[float],
                 n_terrain: int, model_options: dict | None = None, lr: float = 1e-3,
                 encoder_lr_mult: float = 0.1, weight_decay: float = 0.01,
                 warmup_frac: float = 0.05, class_weights: list[float] | None = None,
                 freeze_encoder: bool = False, unfreeze_last_n: int | None = None,
                 init_from: str | None = None, cycles: int = 1):
        super().__init__()
        self.save_hyperparameters()
        self.model = build_model(model_name, num_classes, wavelengths, n_terrain, model_options)
        if init_from:
            self.load_weights(init_from)
        self._set_trainable(freeze_encoder, unfreeze_last_n)
        weights = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        self.register_buffer("class_weights", weights, persistent=False)
        self.class_names = CLASSES[:num_classes]
        self.register_buffer("confusion", torch.zeros(num_classes, num_classes, dtype=torch.long),
                             persistent=False)
        self.last_scores: dict | None = None

    # -- setup ---------------------------------------------------------------------------------

    def load_weights(self, path: str | Path) -> None:
        """Start from the model weights of an earlier run (e.g. the head-only stage)."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()
                 if k.startswith("model.")}
        self.model.load_state_dict(state, strict=True)

    def _set_trainable(self, freeze_encoder: bool, unfreeze_last_n: int | None) -> None:
        if hasattr(self.model, "set_encoder_trainable"):
            self.model.set_encoder_trainable(not freeze_encoder, unfreeze_last_n)
        elif freeze_encoder:
            for p in self.model.net.encoder.parameters():
                p.requires_grad = False

    def configure_optimizers(self):
        hp = self.hparams
        groups = [{"params": self.model.head_parameters(), "lr": hp.lr}]
        enc = self.model.encoder_parameters()
        if enc:
            groups.append({"params": enc, "lr": hp.lr * hp.encoder_lr_mult})
        optimizer = torch.optim.AdamW(groups, weight_decay=hp.weight_decay)
        total = max(1, int(self.trainer.estimated_stepping_batches))
        cycle = max(1, total // hp.cycles)
        warmup = int(cycle * hp.warmup_frac)

        def schedule(step: int) -> float:
            if step < cycle * hp.cycles:  # past the last cycle the rate stays at zero
                step %= cycle
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, cycle - warmup)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    # -- steps ---------------------------------------------------------------------------------

    def forward(self, batch: dict) -> torch.Tensor:
        return self.model(batch)

    def _loss(self, logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.float(), label, weight=self.class_weights,
                               ignore_index=IGNORE_INDEX)

    def training_step(self, batch, batch_idx):
        logits = self(batch)
        loss = self._loss(logits, batch["label"])
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True,
                 batch_size=logits.shape[0])
        return loss

    def _eval_step(self, batch, stage: str):
        logits = self(batch)
        loss = self._loss(logits, batch["label"])
        self.log(f"{stage}/loss", loss, on_epoch=True, prog_bar=True, batch_size=logits.shape[0])
        update_confusion(self.confusion, logits.argmax(1), batch["label"])

    def _eval_epoch_end(self, stage: str):
        scores = scores_from_confusion(self.confusion, self.class_names)
        scores["confusion"] = self.confusion.cpu().tolist()
        self.last_scores = scores
        self.log(f"{stage}/miou", scores["miou"], prog_bar=True)
        self.log(f"{stage}/overall_accuracy", scores["overall_accuracy"])
        self.log(f"{stage}/macro_f1", scores["macro_f1"])
        for name, s in scores["per_class"].items():
            self.log(f"{stage}/iou_{_slug(name)}", s["iou"])
        self.confusion.zero_()

    def on_validation_epoch_start(self):
        self.confusion.zero_()

    def validation_step(self, batch, batch_idx):
        self._eval_step(batch, "val")

    def on_validation_epoch_end(self):
        self._eval_epoch_end("val")

    def on_test_epoch_start(self):
        self.confusion.zero_()

    def test_step(self, batch, batch_idx):
        self._eval_step(batch, "test")

    def on_test_epoch_end(self):
        self._eval_epoch_end("test")
