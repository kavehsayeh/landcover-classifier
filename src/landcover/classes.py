"""Class scheme: map NCCN VMI map units to lifeform classes."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

CLASSES: tuple[str, ...] = (
    "Conifer",
    "Broadleaf tree",
    "Tall shrub",
    "Shrubland",
    "Herbaceous",
    "Rock barren",
    "Snow and ice",
    "Water",
)
IGNORE_INDEX = 255
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

DEFAULT_CROSSWALK = Path(__file__).resolve().parents[2] / "data" / "crosswalk" / "vmi_class_crosswalk.csv"


@dataclass(frozen=True)
class MapUnit:
    code: str
    name: str
    parks: tuple[str, ...]
    lifeform_group: str
    is_wetland: bool

    @property
    def class_id(self) -> int:
        """Training label for this unit; masked groups map to IGNORE_INDEX."""
        return CLASS_TO_ID.get(self.lifeform_group, IGNORE_INDEX)


def load_crosswalk(path: str | Path = DEFAULT_CROSSWALK) -> dict[str, MapUnit]:
    """Read the crosswalk CSV into a dict keyed by map unit code."""
    units: dict[str, MapUnit] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            group = row["lifeform_group"].strip()
            if group not in CLASS_TO_ID and "(mask)" not in group:
                raise ValueError(f"Unknown lifeform group {group!r} for {row['map_unit_code']}")
            units[row["map_unit_code"].strip()] = MapUnit(
                code=row["map_unit_code"].strip(),
                name=row["map_unit_name"].strip(),
                parks=tuple(row["parks"].split()),
                lifeform_group=group,
                is_wetland=row["is_wetland"].strip().lower() == "yes",
            )
    return units
