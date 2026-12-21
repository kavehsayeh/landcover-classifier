"""Segmentation models: Clay v1.5 fine tune and a UNet baseline."""

from __future__ import annotations

from torch import nn

MODELS = ("clay", "clay_example", "unet")


def build_model(name: str, num_classes: int, wavelengths: list[float], n_terrain: int,
                options: dict | None = None) -> nn.Module:
    """Build a model by name. `options` is the matching `model.<name>` section of the config."""
    options = dict(options or {})
    if name in ("clay", "clay_example"):
        # clay_example: Clay's own example segmentation head, a baseline for our fusion head
        from landcover.models.clay import ClaySegmenter
        if "feature_layers" in options:
            options["feature_layers"] = tuple(options["feature_layers"])
        if name == "clay_example":
            options["head"] = "clay_example"
        return ClaySegmenter(num_classes=num_classes, wavelengths=wavelengths,
                             n_terrain=n_terrain, **options)
    if name == "unet":
        from landcover.models.unet import UNetSegmenter
        return UNetSegmenter(num_classes=num_classes, n_bands=len(wavelengths),
                             n_terrain=n_terrain, **options)
    raise ValueError(f"Unknown model {name!r}; choose from {MODELS}")
