"""Fill the labelling page template with a set of points."""

from __future__ import annotations

import json
from pathlib import Path

from landcover.classes import CLASSES

TEMPLATE = Path(__file__).with_name("page.html")


def build_page(set_id: str, points: list[dict], pixel_size_m: float = 1.0) -> str:
    """Return the page's HTML. `points` must not carry the model's or the map's answer."""
    data = json.dumps({"set": set_id, "pixel": pixel_size_m, "classes": CLASSES,
                       "points": points}).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", data)
