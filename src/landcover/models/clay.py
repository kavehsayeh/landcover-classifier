"""Clay v1.5 encoder with a segmentation head.

Two heads are available (`head=`):

fusion (default): this project's head, which also takes terrain features.

Elevation is not a wavelength, so it does not go through Clay's wavelength-conditioned patch
embedding. Instead the head fuses terrain at full resolution, next to a small convolutional stem
on the raw bands, which also helps recover edges lost to Clay's 8 px patches.

Head layout (for 256 px chips and patch size 8):
  tokens from 4 encoder blocks -> 1x1 conv each -> concat -> 32x32 fused map
  -> three (upsample x2, conv) stages to 256x256
  -> concat with a conv stem over [bands, terrain] at 256x256 -> conv -> class logits

clay_example: the head from Clay's own segmentation example (Segmentor in
claymodel/finetune/segment/factory.py, Apache-2.0), kept as a baseline for the fusion head. It reads
only the last encoder block and takes no terrain:
  32x32 tokens -> 3x3 conv 1024->512, BN, ReLU -> 3x3 conv 512->512, BN, ReLU
  -> 3x3 conv 512->64*8*8 -> PixelShuffle(8) -> 3x3 conv 64->classes (about 26 M parameters)
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from landcover.models.clay_encoder import Encoder

HEADS = ("fusion", "clay_example")
CLAY_V15_LARGE = {"patch_size": 8, "dim": 1024, "depth": 24, "heads": 16, "dim_head": 64,
                  "mlp_ratio": 4.0}


def conv_bn_relu(cin: int, cout: int, k: int = 3) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def load_clay_encoder(encoder: Encoder, ckpt_path: str | Path) -> None:
    """Copy the `model.encoder.*` weights of an official Clay checkpoint into `encoder`.

    Raises if any encoder parameter is missing or has the wrong shape, so a wrong checkpoint
    fails loudly instead of training from random weights.
    """
    # Lightning checkpoints hold more than tensors, so weights_only must be off. Only load
    # checkpoints you trust (the official Hugging Face file).
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    enc_state = {re.sub(r"^model\.encoder\.", "", k): v for k, v in state.items()
                 if k.startswith("model.encoder.")}
    if not enc_state:
        raise ValueError(f"No model.encoder.* weights in {ckpt_path}")
    own = encoder.state_dict()
    bad = {k: (tuple(v.shape), tuple(own[k].shape)) for k, v in enc_state.items()
           if k in own and v.shape != own[k].shape}
    missing = sorted(set(own) - set(enc_state))
    if bad or missing:
        raise ValueError(f"Checkpoint does not fit the encoder. Shape mismatches: {bad}. "
                         f"Missing: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    encoder.load_state_dict({k: v for k, v in enc_state.items() if k in own})


class ClaySegmenter(nn.Module):
    def __init__(self, num_classes: int, wavelengths: list[float], n_terrain: int = 2,
                 gsd: float = 1.0, checkpoint: str | Path | None = None,
                 feature_layers: tuple[int, ...] = (6, 12, 18, 24), head_channels: int = 256,
                 encoder_kwargs: dict | None = None, head: str = "fusion"):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"Unknown head {head!r}; choose from {HEADS}")
        self.head = head
        self.encoder = Encoder(**(encoder_kwargs or CLAY_V15_LARGE))
        if checkpoint:
            load_clay_encoder(self.encoder, checkpoint)
        depth = len(self.encoder.transformer.layers)
        if head == "clay_example":
            feature_layers = (depth,)  # last block only, as in Clay's example
        if max(feature_layers) > depth or min(feature_layers) < 1:
            raise ValueError(f"feature_layers {feature_layers} outside 1..{depth}")
        self.feature_layers = tuple(feature_layers)
        self.register_buffer("waves", torch.tensor(wavelengths, dtype=torch.float32),
                             persistent=False)
        self.register_buffer("gsd", torch.tensor(gsd, dtype=torch.float32), persistent=False)
        self._encoder_frozen = False
        self._trainable_blocks: int | None = None

        if head == "clay_example":
            self._build_clay_example_head(num_classes)
        else:
            self._build_fusion_head(num_classes, len(wavelengths), n_terrain, head_channels)

    def _build_clay_example_head(self, num_classes: int) -> None:
        D, hidden, c_out, r = self.encoder.dim, 512, 64, self.encoder.patch_size
        self.conv1 = nn.Conv2d(D, hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.conv_ps = nn.Conv2d(hidden, c_out * r * r, kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=r)
        self.conv_out = nn.Conv2d(c_out, num_classes, kernel_size=3, padding=1)

    def _build_fusion_head(self, num_classes: int, n_bands: int, n_terrain: int,
                           head_channels: int) -> None:
        D, c = self.encoder.dim, head_channels
        self.lateral = nn.ModuleList([nn.Conv2d(D, c, 1) for _ in self.feature_layers])
        self.fuse = conv_bn_relu(c * len(self.feature_layers), c)
        self.up = nn.ModuleList([conv_bn_relu(c, c // 2), conv_bn_relu(c // 2, c // 4),
                                 conv_bn_relu(c // 4, c // 8)])
        stem_c = max(32, c // 8)
        self.stem = nn.Sequential(conv_bn_relu(n_bands + n_terrain, stem_c),
                                  conv_bn_relu(stem_c, stem_c))
        self.final = nn.Sequential(conv_bn_relu(c // 8 + stem_c, stem_c),
                                   nn.Conv2d(stem_c, num_classes, 1))

    # -- freezing ------------------------------------------------------------------------------

    def set_encoder_trainable(self, trainable: bool, last_n_blocks: int | None = None) -> None:
        """Freeze the encoder, or unfreeze it (all of it, or only its last N blocks)."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        self._encoder_frozen = not trainable
        self._trainable_blocks = None
        if trainable:
            blocks = self.encoder.transformer.layers
            if last_n_blocks is None or last_n_blocks >= len(blocks):
                for p in self.encoder.parameters():
                    p.requires_grad = True
            else:
                self._trainable_blocks = last_n_blocks
                for block in blocks[len(blocks) - last_n_blocks:]:
                    for p in block.parameters():
                        p.requires_grad = True
                for p in self.encoder.transformer.norm.parameters():
                    p.requires_grad = True
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._encoder_frozen:
            self.encoder.eval()  # no dropout or batch norm in the encoder, but keep it explicit
        return self

    def encoder_parameters(self):
        return [p for p in self.encoder.parameters() if p.requires_grad]

    def head_parameters(self):
        enc = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc and p.requires_grad]

    # -- forward -------------------------------------------------------------------------------

    def _encode(self, image, time, latlon):
        # With a frozen encoder, skip autograd bookkeeping entirely: saves memory and time.
        # Otherwise leave the caller's grad mode alone, so an outer torch.no_grad() still applies.
        ctx = torch.no_grad() if self._encoder_frozen else nullcontext()
        with ctx:
            return self.encoder.forward_features(image, time, latlon, self.gsd, self.waves,
                                                 self.feature_layers)

    def forward(self, batch: dict) -> torch.Tensor:
        image, terrain = batch["image"], batch["terrain"]
        H, W = image.shape[-2:]
        p = self.encoder.patch_size
        if H % p or W % p:
            raise ValueError(f"Chip size {H}x{W} must be a multiple of the patch size {p}")
        h, w = H // p, W // p
        feats = self._encode(image, batch["time"], batch["latlon"])
        if self.head == "clay_example":
            x = rearrange(feats[0], "b (h w) d -> b d h w", h=h, w=w)
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            return self.conv_out(self.pixel_shuffle(self.conv_ps(x)))
        x = torch.cat([lat(rearrange(f, "b (h w) d -> b d h w", h=h, w=w))
                       for lat, f in zip(self.lateral, feats)], dim=1)
        x = self.fuse(x)
        for up in self.up:
            x = up(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        if x.shape[-2:] != (H, W):
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        s = self.stem(torch.cat([image, terrain], dim=1))
        return self.final(torch.cat([x, s], dim=1))
