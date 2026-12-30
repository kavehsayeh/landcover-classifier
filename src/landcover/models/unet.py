"""UNet baseline: a standard CNN segmenter over the bands and terrain stacked as one input."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn


class UNetSegmenter(nn.Module):
    def __init__(self, num_classes: int, n_bands: int = 4, n_terrain: int = 2,
                 encoder: str = "resnet34", encoder_weights: str | None = "imagenet"):
        super().__init__()
        # smp adapts the first conv of a pretrained encoder to more than 3 input channels
        self.net = smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights,
                            in_channels=n_bands + n_terrain, classes=num_classes)
        self._encoder_frozen = False

    def set_encoder_trainable(self, trainable: bool, last_n_blocks: int | None = None) -> None:
        """Freeze or unfreeze the whole encoder. last_n_blocks applies to Clay only; ignored here."""
        for p in self.net.encoder.parameters():
            p.requires_grad = trainable
        self._encoder_frozen = not trainable
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._encoder_frozen:
            # requires_grad=False does not stop BatchNorm from updating its running mean and variance
            self.net.encoder.eval()
        return self

    def encoder_parameters(self):
        return [p for p in self.net.encoder.parameters() if p.requires_grad]

    def head_parameters(self):
        enc = {id(p) for p in self.net.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc and p.requires_grad]

    def forward(self, batch: dict) -> torch.Tensor:
        return self.net(torch.cat([batch["image"], batch["terrain"]], dim=1))
