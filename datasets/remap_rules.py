"""
Source-to-unified remap rules for Stage-1 surface segmentation.

Rules are explicit on purpose so dataset adapters remain interpretable and easy
to audit against documentation.
"""

from __future__ import annotations

from datasets.label_map import IGNORE_LABEL_ID, UNIFIED_SURFACE_NAME_TO_ID


def _surface_id(name: str) -> int:
    return UNIFIED_SURFACE_NAME_TO_ID[name]


RUGD_NAME_TO_UNIFIED = {
    "void": IGNORE_LABEL_ID,
    "dirt": _surface_id("dirt"),
    "sand": _surface_id("sand"),
    "grass": _surface_id("grass"),
    "tree": IGNORE_LABEL_ID,
    "pole": IGNORE_LABEL_ID,
    "water": _surface_id("water"),
    "sky": IGNORE_LABEL_ID,
    "vehicle": IGNORE_LABEL_ID,
    "container/generic-object": IGNORE_LABEL_ID,
    "asphalt": _surface_id("asphalt"),
    "gravel": _surface_id("gravel"),
    "building": IGNORE_LABEL_ID,
    "mulch": _surface_id("dirt"),
    "rock-bed": _surface_id("gravel"),
    "log": IGNORE_LABEL_ID,
    "bicycle": IGNORE_LABEL_ID,
    "person": IGNORE_LABEL_ID,
    "fence": IGNORE_LABEL_ID,
    "bush": IGNORE_LABEL_ID,
    "sign": IGNORE_LABEL_ID,
    "rock": _surface_id("gravel"),
    "bridge": _surface_id("concrete"),
    "concrete": _surface_id("concrete"),
    "picnic-table": IGNORE_LABEL_ID,
}

RELLIS_ID_TO_NAME = {
    0: "void",
    1: "dirt",
    3: "grass",
    4: "tree",
    5: "pole",
    6: "water",
    7: "sky",
    8: "vehicle",
    9: "object",
    10: "asphalt",
    12: "building",
    15: "log",
    17: "person",
    18: "fence",
    19: "bush",
    23: "concrete",
    27: "barrier",
    31: "puddle",
    33: "mud",
    34: "rubble",
}

RELLIS_ID_TO_UNIFIED = {
    0: IGNORE_LABEL_ID,
    1: _surface_id("dirt"),
    3: _surface_id("grass"),
    4: IGNORE_LABEL_ID,
    5: IGNORE_LABEL_ID,
    6: _surface_id("water"),
    7: IGNORE_LABEL_ID,
    8: IGNORE_LABEL_ID,
    9: IGNORE_LABEL_ID,
    10: _surface_id("asphalt"),
    12: IGNORE_LABEL_ID,
    15: IGNORE_LABEL_ID,
    17: IGNORE_LABEL_ID,
    18: IGNORE_LABEL_ID,
    19: IGNORE_LABEL_ID,
    23: _surface_id("concrete"),
    27: IGNORE_LABEL_ID,
    31: _surface_id("water"),
    33: _surface_id("mud"),
    34: _surface_id("gravel"),
}
RELLIS_NAME_TO_UNIFIED = {
    RELLIS_ID_TO_NAME[label_id]: unified_id
    for label_id, unified_id in RELLIS_ID_TO_UNIFIED.items()
}
RSCD_NAME_TO_UNIFIED = {
    "dry_asphalt_severe": _surface_id("asphalt"),
    "dry_asphalt_slight": _surface_id("asphalt"),
    "dry_asphalt_smooth": _surface_id("asphalt"),
    "dry_concrete_severe": _surface_id("concrete"),
    "dry_concrete_slight": _surface_id("concrete"),
    "dry_concrete_smooth": _surface_id("concrete"),
    "dry_gravel": _surface_id("gravel"),
    "dry_mud": _surface_id("mud"),
    "wet_asphalt_severe": _surface_id("asphalt"),
    "wet_asphalt_slight": _surface_id("asphalt"),
    "wet_asphalt_smooth": _surface_id("asphalt"),
    "wet_concrete_severe": _surface_id("concrete"),
    "wet_concrete_slight": _surface_id("concrete"),
    "wet_concrete_smooth": _surface_id("concrete"),
    "wet_gravel": _surface_id("gravel"),
    "wet_mud": _surface_id("mud"),
    "water_asphalt_severe": _surface_id("water"),
    "water_asphalt_slight": _surface_id("water"),
    "water_asphalt_smooth": _surface_id("water"),
    "water_concrete_severe": _surface_id("water"),
    "water_concrete_slight": _surface_id("water"),
    "water_concrete_smooth": _surface_id("water"),
    "water_gravel": _surface_id("water"),
    "water_mud": _surface_id("water"),
    "fresh_snow": _surface_id("snow"),
    "melted_snow": _surface_id("snow"),
    "ice": _surface_id("ice"),
}


__all__ = [
    "RELLIS_ID_TO_NAME",
    "RELLIS_ID_TO_UNIFIED",
    "RELLIS_NAME_TO_UNIFIED",
    "RSCD_NAME_TO_UNIFIED",
    "RUGD_NAME_TO_UNIFIED",
]
