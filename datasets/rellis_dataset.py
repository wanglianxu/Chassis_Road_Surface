"""
RELLIS-3D dataset adapter for Stage-1 surface segmentation.

Data contract:
- ``pylon_camera_node_label_id`` is the training label source.
- ``pylon_camera_node_label_color`` is debug/visualization only.
- label-color images are never reverse-decoded into training labels.
- samples without label_id are skipped for segmentation training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping
import warnings

import numpy as np
from PIL import Image

from datasets.label_map import IGNORE_LABEL_ID
from datasets.remap_rules import RELLIS_ID_TO_NAME, RELLIS_ID_TO_UNIFIED


DEFAULT_RELLIS_ROOT = Path("data/RELLIS_3D")
RELLIS_IMAGE_DIRNAME = "pylon_camera_node"
RELLIS_LABEL_ID_DIRNAME = "pylon_camera_node_label_id"
RELLIS_LABEL_COLOR_DIRNAME = "pylon_camera_node_label_color"


@dataclass(frozen=True)
class RELLISSample:
    sample_id: str
    sequence_id: str
    image_path: Path
    label_id_path: Path
    label_color_path: Path | None


def load_rellis_image(image_path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(image_path).convert("RGB"))


def load_rellis_label_id(label_id_path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(label_id_path))


def load_rellis_label_color(label_color_path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(label_color_path).convert("RGB"))


def remap_rellis_label_ids_to_unified(
    label_id_mask: np.ndarray,
    *,
    remap_rules: Mapping[int, int] | None = None,
    unknown_label: int = IGNORE_LABEL_ID,
) -> np.ndarray:
    """Remap RELLIS-3D label_id mask to unified surface label ids."""

    remap_rules = RELLIS_ID_TO_UNIFIED if remap_rules is None else remap_rules
    label_id_mask = np.asarray(label_id_mask, dtype=np.int64)
    unified_mask = np.full(label_id_mask.shape, unknown_label, dtype=np.uint8)

    for raw_id in np.unique(label_id_mask):
        raw_id = int(raw_id)
        unified_id = remap_rules.get(raw_id)
        if unified_id is None:
            warnings.warn(
                f"Unknown RELLIS-3D label id {raw_id}; falling back to ignore.",
                stacklevel=2,
            )
            continue
        unified_mask[label_id_mask == raw_id] = unified_id

    return unified_mask


def _index_by_stem(directory: Path, suffixes: tuple[str, ...]) -> Dict[str, Path]:
    indexed: Dict[str, Path] = {}
    if not directory.exists():
        return indexed
    for suffix in suffixes:
        for path in sorted(directory.glob(f"*{suffix}")):
            indexed[path.stem] = path
    return indexed


class RELLIS3DSegmentationDataset:
    """RELLIS-3D dense segmentation adapter using label_id masks."""

    def __init__(self, root: str | Path = DEFAULT_RELLIS_ROOT) -> None:
        self.root = Path(root)
        self.samples = self._discover_samples()

    def _discover_samples(self) -> List[RELLISSample]:
        samples: List[RELLISSample] = []
        for sequence_dir in sorted(path for path in self.root.iterdir() if path.is_dir()):
            image_dir = sequence_dir / RELLIS_IMAGE_DIRNAME
            label_id_dir = sequence_dir / RELLIS_LABEL_ID_DIRNAME
            label_color_dir = sequence_dir / RELLIS_LABEL_COLOR_DIRNAME

            image_by_stem = _index_by_stem(image_dir, (".jpg", ".png"))
            label_id_by_stem = _index_by_stem(label_id_dir, (".png",))
            label_color_by_stem = _index_by_stem(label_color_dir, (".png",))

            if not label_id_by_stem:
                warnings.warn(
                    f"No RELLIS-3D label_id masks found under {label_id_dir}; sequence skipped.",
                    stacklevel=2,
                )
                continue

            for stem, label_id_path in sorted(label_id_by_stem.items()):
                image_path = image_by_stem.get(stem)
                if image_path is None:
                    warnings.warn(
                        f"RELLIS-3D label_id {sequence_dir.name}/{stem} has no matching RGB image; skipped.",
                        stacklevel=2,
                    )
                    continue
                label_color_path = label_color_by_stem.get(stem)
                samples.append(
                    RELLISSample(
                        sample_id=f"{sequence_dir.name}/{stem}",
                        sequence_id=sequence_dir.name,
                        image_path=image_path,
                        label_id_path=label_id_path,
                        label_color_path=label_color_path,
                    )
                )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample = self.samples[index]
        image_rgb = load_rellis_image(sample.image_path)
        label_id_mask = load_rellis_label_id(sample.label_id_path)
        unified_mask = remap_rellis_label_ids_to_unified(label_id_mask)
        item: Dict[str, object] = {
            "sample_id": sample.sample_id,
            "source": "rellis3d",
            "image_path": sample.image_path,
            "seg_label_path": sample.label_id_path,
            "valid_tasks": ["seg"],
            "image_rgb": image_rgb,
            "label_id_mask": label_id_mask,
            "unified_mask": unified_mask,
            "original_size": tuple(int(v) for v in image_rgb.shape[:2]),
            "meta": {
                "label_schema": "unified_surface_v1",
                "sequence_id": sample.sequence_id,
                "label_source": "label_id",
                "label_color_path": str(sample.label_color_path) if sample.label_color_path else None,
                "label_color_usage": "debug_visualization_only",
            },
        }
        if sample.label_color_path is not None:
            item["label_color_rgb"] = load_rellis_label_color(sample.label_color_path)
        return item


__all__ = [
    "DEFAULT_RELLIS_ROOT",
    "RELLIS3DSegmentationDataset",
    "RELLIS_IMAGE_DIRNAME",
    "RELLIS_LABEL_COLOR_DIRNAME",
    "RELLIS_LABEL_ID_DIRNAME",
    "RELLISSample",
    "load_rellis_image",
    "load_rellis_label_color",
    "load_rellis_label_id",
    "remap_rellis_label_ids_to_unified",
]
