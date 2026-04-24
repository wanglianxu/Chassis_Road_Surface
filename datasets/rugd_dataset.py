"""
RUGD dataset utilities for Stage-1 surface segmentation.

Core decode chain:
1. Parse ``RUGD_annotation-colormap.txt``
2. Convert RGB mask -> RUGD class-id mask
3. Remap RUGD class ids -> unified_surface_v1 ids
4. Warn and fall back to ``ignore`` for unknown colors or class names
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple
import warnings

import numpy as np
from PIL import Image

from datasets.label_map import IGNORE_LABEL_ID
from datasets.remap_rules import RUGD_NAME_TO_UNIFIED


DEFAULT_RUGD_COLORMAP_PATH = Path("data/RUGD/RUGD_annotations/RUGD_annotation-colormap.txt")


@dataclass(frozen=True)
class RUGDColorEntry:
    rugd_id: int
    name: str
    color: Tuple[int, int, int]


def parse_rugd_colormap(colormap_path: str | Path) -> List[RUGDColorEntry]:
    """Parse the official RUGD colormap text file."""

    path = Path(colormap_path)
    entries: List[RUGDColorEntry] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split()
        if len(parts) < 5:
            raise ValueError(
                f"Invalid RUGD colormap line {line_number} in {path}: {raw_line!r}"
            )

        rugd_id = int(parts[0])
        name = " ".join(parts[1:-3])
        rgb = tuple(int(value) for value in parts[-3:])
        if len(rgb) != 3:
            raise ValueError(f"Invalid RGB tuple on line {line_number} in {path}")
        entries.append(RUGDColorEntry(rugd_id=rugd_id, name=name, color=rgb))

    if not entries:
        raise ValueError(f"No colormap entries found in {path}")
    return entries


def build_rugd_color_lookup(
    entries: Sequence[RUGDColorEntry],
) -> Tuple[Dict[Tuple[int, int, int], int], Dict[int, str], Dict[int, Tuple[int, int, int]]]:
    """Build RGB->class-id and class-id metadata lookups."""

    color_to_rugd_id: Dict[Tuple[int, int, int], int] = {}
    rugd_id_to_name: Dict[int, str] = {}
    rugd_id_to_color: Dict[int, Tuple[int, int, int]] = {}

    for entry in entries:
        if entry.color in color_to_rugd_id:
            raise ValueError(f"Duplicate RGB color in RUGD colormap: {entry.color}")
        if entry.rugd_id in rugd_id_to_name:
            raise ValueError(f"Duplicate RUGD class id in colormap: {entry.rugd_id}")

        color_to_rugd_id[entry.color] = entry.rugd_id
        rugd_id_to_name[entry.rugd_id] = entry.name
        rugd_id_to_color[entry.rugd_id] = entry.color

    return color_to_rugd_id, rugd_id_to_name, rugd_id_to_color


def load_rugd_colormap(
    colormap_path: str | Path,
) -> Tuple[Dict[Tuple[int, int, int], int], Dict[int, str], Dict[int, Tuple[int, int, int]]]:
    return build_rugd_color_lookup(parse_rugd_colormap(colormap_path))


def _encode_rgb_triplets(rgb_values: np.ndarray) -> np.ndarray:
    rgb_values = rgb_values.astype(np.uint32, copy=False)
    return (
        (rgb_values[..., 0] << 16)
        | (rgb_values[..., 1] << 8)
        | rgb_values[..., 2]
    )


def decode_rugd_rgb_mask(
    rgb_mask: np.ndarray,
    color_to_rugd_id: Mapping[Tuple[int, int, int], int],
    *,
    unknown_label: int = IGNORE_LABEL_ID,
) -> np.ndarray:
    """Convert an RGB RUGD mask to a single-channel RUGD class-id mask."""

    rgb_mask = np.asarray(rgb_mask, dtype=np.uint8)
    if rgb_mask.ndim != 3 or rgb_mask.shape[-1] != 3:
        raise ValueError(f"Expected RGB mask with shape [H, W, 3], got {rgb_mask.shape}")

    flat_rgb = rgb_mask.reshape(-1, 3)
    encoded_pixels = _encode_rgb_triplets(flat_rgb)
    unique_encoded = np.unique(encoded_pixels)

    encoded_lookup = {
        ((r << 16) | (g << 8) | b): rugd_id
        for (r, g, b), rugd_id in color_to_rugd_id.items()
    }

    decoded_flat = np.full(flat_rgb.shape[0], unknown_label, dtype=np.int64)
    for encoded_value in unique_encoded:
        match_positions = encoded_pixels == encoded_value
        rugd_id = encoded_lookup.get(int(encoded_value))
        if rugd_id is None:
            r = int((encoded_value >> 16) & 255)
            g = int((encoded_value >> 8) & 255)
            b = int(encoded_value & 255)
            warnings.warn(
                f"Unknown RUGD RGB color {(r, g, b)} encountered; falling back to ignore.",
                stacklevel=2,
            )
            continue
        decoded_flat[match_positions] = rugd_id

    return decoded_flat.reshape(rgb_mask.shape[:2])


def remap_rugd_ids_to_unified(
    rugd_id_mask: np.ndarray,
    rugd_id_to_name: Mapping[int, str],
    *,
    remap_rules: Mapping[str, int] | None = None,
    unknown_label: int = IGNORE_LABEL_ID,
) -> np.ndarray:
    """Remap a RUGD class-id mask into the unified Stage-1 label space."""

    remap_rules = RUGD_NAME_TO_UNIFIED if remap_rules is None else remap_rules
    rugd_id_mask = np.asarray(rugd_id_mask, dtype=np.int64)
    unified_mask = np.full(rugd_id_mask.shape, unknown_label, dtype=np.uint8)

    for rugd_id in np.unique(rugd_id_mask):
        class_name = rugd_id_to_name.get(int(rugd_id))
        if class_name is None:
            warnings.warn(
                f"Unknown RUGD class id {int(rugd_id)} encountered; falling back to ignore.",
                stacklevel=2,
            )
            continue

        unified_id = remap_rules.get(class_name)
        if unified_id is None:
            warnings.warn(
                f"No unified remap rule for RUGD class '{class_name}'; falling back to ignore.",
                stacklevel=2,
            )
            continue

        unified_mask[rugd_id_mask == rugd_id] = unified_id

    return unified_mask


def decode_rugd_mask_to_unified(
    rgb_mask: np.ndarray,
    colormap_path: str | Path,
) -> np.ndarray:
    """Convenience wrapper: RGB RUGD mask -> unified single-channel mask."""

    color_to_rugd_id, rugd_id_to_name, _ = load_rugd_colormap(colormap_path)
    rugd_id_mask = decode_rugd_rgb_mask(rgb_mask, color_to_rugd_id)
    return remap_rugd_ids_to_unified(rugd_id_mask, rugd_id_to_name)


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(image_path).convert("RGB"))


def load_rugd_mask(mask_path: str | Path) -> np.ndarray:
    return load_rgb_image(mask_path)


def visualize_rugd_sample_arrays(
    image_rgb: np.ndarray,
    raw_mask_rgb: np.ndarray,
    unified_mask: np.ndarray,
    unified_mask_rgb: np.ndarray,
) -> np.ndarray:
    """Create a side-by-side visualization grid using only PIL/NumPy."""

    panels = []
    for panel in (image_rgb, raw_mask_rgb, unified_mask_rgb):
        array = np.asarray(panel, dtype=np.uint8)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("Visualization panels must be RGB arrays")
        panels.append(array)

    height = max(panel.shape[0] for panel in panels)
    width = sum(panel.shape[1] for panel in panels)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    cursor = 0
    for panel in panels:
        panel_height, panel_width = panel.shape[:2]
        canvas[:panel_height, cursor : cursor + panel_width] = panel
        cursor += panel_width

    return canvas


class RUGDSurfaceDataset:
    """Minimal Stage-1 RUGD dataset adapter with explicit decode metadata."""

    def __init__(
        self,
        image_root: str | Path,
        annotation_root: str | Path,
        colormap_path: str | Path = DEFAULT_RUGD_COLORMAP_PATH,
    ) -> None:
        self.image_root = Path(image_root)
        self.annotation_root = Path(annotation_root)
        self.colormap_path = Path(colormap_path)
        self.color_to_rugd_id, self.rugd_id_to_name, self.rugd_id_to_color = load_rugd_colormap(
            self.colormap_path
        )
        self.samples = self._discover_samples()

    def _discover_samples(self) -> List[Dict[str, object]]:
        samples: List[Dict[str, object]] = []
        for image_path in sorted(self.image_root.rglob("*.png")):
            relative_path = image_path.relative_to(self.image_root)
            mask_path = self.annotation_root / relative_path
            if not mask_path.exists():
                continue

            samples.append(
                {
                    "sample_id": relative_path.with_suffix("").as_posix(),
                    "source": "rugd",
                    "image_path": image_path,
                    "seg_label_path": mask_path,
                    "valid_tasks": ["segmentation"],
                }
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample = dict(self.samples[index])
        image_rgb = load_rgb_image(sample["image_path"])
        raw_mask_rgb = load_rugd_mask(sample["seg_label_path"])
        rugd_id_mask = decode_rugd_rgb_mask(raw_mask_rgb, self.color_to_rugd_id)
        unified_mask = remap_rugd_ids_to_unified(rugd_id_mask, self.rugd_id_to_name)
        sample.update(
            {
                "image_rgb": image_rgb,
                "raw_mask_rgb": raw_mask_rgb,
                "rugd_id_mask": rugd_id_mask,
                "unified_mask": unified_mask,
                "original_size": tuple(int(v) for v in image_rgb.shape[:2]),
                "meta": {
                    "label_schema": "unified_surface_v1",
                    "colormap_path": str(self.colormap_path),
                },
            }
        )
        return sample


__all__ = [
    "DEFAULT_RUGD_COLORMAP_PATH",
    "RUGDColorEntry",
    "RUGDSurfaceDataset",
    "build_rugd_color_lookup",
    "decode_rugd_mask_to_unified",
    "decode_rugd_rgb_mask",
    "load_rgb_image",
    "load_rugd_colormap",
    "load_rugd_mask",
    "parse_rugd_colormap",
    "remap_rugd_ids_to_unified",
    "visualize_rugd_sample_arrays",
]
