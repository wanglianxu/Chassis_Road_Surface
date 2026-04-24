"""
Unified surface label definitions used by Stage-1 segmentation.

Label space schema:
- ids are stable and versioned as ``unified_surface_v1``
- ``0`` is always the ignore label
- total classes for Stage-1 segmentation head: 11
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np


UNIFIED_SURFACE_LABEL_SCHEMA = "unified_surface_v1"
IGNORE_LABEL_ID = 0

UNIFIED_SURFACE_LABELS: Dict[int, str] = {
    0: "ignore",
    1: "asphalt",
    2: "concrete",
    3: "dirt",
    4: "mud",
    5: "gravel",
    6: "sand",
    7: "grass",
    8: "snow",
    9: "ice",
    10: "water",
}

UNIFIED_SURFACE_NAME_TO_ID: Dict[str, int] = {
    name: label_id for label_id, name in UNIFIED_SURFACE_LABELS.items()
}
NUM_UNIFIED_SURFACE_CLASSES = len(UNIFIED_SURFACE_LABELS)

# Human-readable color intent:
# - ignore: black
# - asphalt: dark gray
# - concrete: light gray
# - dirt: brown
# - mud: dark brown
# - gravel: orange
# - sand: light beige
# - grass: deep green
# - snow: near white
# - ice: light blue
# - water: bright blue
UNIFIED_SURFACE_PALETTE: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (64, 64, 64),
    2: (180, 180, 180),
    3: (140, 90, 50),
    4: (90, 60, 35),
    5: (255, 128, 0),
    6: (255, 229, 204),
    7: (0, 153, 0),
    8: (245, 245, 245),
    9: (180, 220, 255),
    10: (0, 128, 255),
}


def get_unified_label_name(label_id: int) -> str:
    """Return the stable label name for a unified label id."""

    try:
        return UNIFIED_SURFACE_LABELS[int(label_id)]
    except KeyError as exc:
        raise KeyError(f"Unknown unified surface label id: {label_id}") from exc


def get_unified_label_id(label_name: str) -> int:
    """Return the stable label id for a unified label name."""

    try:
        return UNIFIED_SURFACE_NAME_TO_ID[label_name]
    except KeyError as exc:
        raise KeyError(f"Unknown unified surface label name: {label_name}") from exc


def unified_label_items() -> Iterable[Tuple[int, str]]:
    """Expose label items in id order for configs, docs, and visualization."""

    return tuple(UNIFIED_SURFACE_LABELS.items())


def decode_unified_mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert a unified single-channel mask into an RGB visualization image."""

    mask = np.asarray(mask, dtype=np.int64)
    rgb = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for label_id, color in UNIFIED_SURFACE_PALETTE.items():
        rgb[mask == label_id] = color
    return rgb


__all__ = [
    "IGNORE_LABEL_ID",
    "NUM_UNIFIED_SURFACE_CLASSES",
    "UNIFIED_SURFACE_LABELS",
    "UNIFIED_SURFACE_LABEL_SCHEMA",
    "UNIFIED_SURFACE_NAME_TO_ID",
    "UNIFIED_SURFACE_PALETTE",
    "decode_unified_mask_to_rgb",
    "get_unified_label_id",
    "get_unified_label_name",
    "unified_label_items",
]
