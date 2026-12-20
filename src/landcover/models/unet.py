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

    def encoder_parameters(self):
        return [p for p in self.net.encoder.parameters() if p.requires_grad]

    def head_parameters(self):
        enc = {id(p) for p in self.net.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc and p.requires_grad]

    def forward(self, batch: dict) -> torch.Tensor:
        return self.net(torch.cat([batch["image"], batch["terrain"]], dim=1))
