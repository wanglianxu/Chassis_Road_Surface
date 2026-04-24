"""
RSCD dataset adapter for Stage-1 data processing.

Important task boundary:
- RSCD is treated as surface/material auxiliary supervision
- RSCD is patch/image-level supervision rather than dense pixel segmentation
- RSCD samples therefore use ``valid_tasks=["surface_aux"]`` by default
- ``seg_label_path`` is intentionally ``None`` in manifest entries because
  there is no dense segmentation mask in the default RSCD setup
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping
import warnings

from PIL import Image, ImageDraw
import numpy as np

from datasets.label_map import (
    IGNORE_LABEL_ID,
    decode_unified_mask_to_rgb,
    get_unified_label_name,
)
from datasets.remap_rules import RSCD_NAME_TO_UNIFIED


DEFAULT_RSCD_ROOT = Path("data/RSCD/RSCD dataset-1million")
RSCD_SPLIT_DIRS = {
    "train": "train",
    "val": "vali_20k",
    "test": "test_50k",
}


@dataclass(frozen=True)
class RSCDLabelInfo:
    raw_label: str
    normalized_label: str
    condition: str
    base_material: str
    severity: str | None
    unified_label_id: int
    unified_label_name: str


def normalize_rscd_label(raw_label: str) -> str:
    return raw_label.strip().lower().replace("-", "_")


def infer_rscd_raw_label_from_path(image_path: str | Path, split: str) -> str:
    path = Path(image_path)
    if split == "train":
        return normalize_rscd_label(path.parent.name)

    stem = path.stem
    if "-" not in stem:
        warnings.warn(
            f"Unable to infer RSCD label from filename '{path.name}'; falling back to ignore.",
            stacklevel=2,
        )
        return "unknown"

    # Validation/test samples encode the original raw label after the first "-".
    return normalize_rscd_label(stem.split("-", maxsplit=1)[1])


def parse_rscd_label(raw_label: str) -> RSCDLabelInfo:
    normalized = normalize_rscd_label(raw_label)
    unified_label_id = RSCD_NAME_TO_UNIFIED.get(normalized, IGNORE_LABEL_ID)
    unified_label_name = get_unified_label_name(unified_label_id)

    if normalized == "unknown" or normalized not in RSCD_NAME_TO_UNIFIED:
        warnings.warn(
            f"Unknown RSCD raw label '{raw_label}'; falling back to ignore.",
            stacklevel=2,
        )
        return RSCDLabelInfo(
            raw_label=raw_label,
            normalized_label=normalized,
            condition="unknown",
            base_material="unknown",
            severity=None,
            unified_label_id=unified_label_id,
            unified_label_name=unified_label_name,
        )

    if normalized == "ice":
        return RSCDLabelInfo(
            raw_label=raw_label,
            normalized_label=normalized,
            condition="ice",
            base_material="ice",
            severity=None,
            unified_label_id=unified_label_id,
            unified_label_name=unified_label_name,
        )

    if normalized in {"fresh_snow", "melted_snow"}:
        return RSCDLabelInfo(
            raw_label=raw_label,
            normalized_label=normalized,
            condition="snow",
            base_material="snow",
            severity=None,
            unified_label_id=unified_label_id,
            unified_label_name=unified_label_name,
        )

    parts = normalized.split("_")
    if len(parts) == 2:
        condition, base_material = parts
        severity = None
    elif len(parts) == 3:
        condition, base_material, severity = parts
    else:
        warnings.warn(
            f"Unexpected RSCD label format '{raw_label}'; preserving raw label and falling back to best-effort metadata.",
            stacklevel=2,
        )
        condition = parts[0] if parts else "unknown"
        base_material = parts[1] if len(parts) > 1 else "unknown"
        severity = "_".join(parts[2:]) if len(parts) > 2 else None

    return RSCDLabelInfo(
        raw_label=raw_label,
        normalized_label=normalized,
        condition=condition,
        base_material=base_material,
        severity=severity,
        unified_label_id=unified_label_id,
        unified_label_name=unified_label_name,
    )


def load_rscd_image(image_path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(image_path).convert("RGB"))


def render_rscd_label_panel(
    raw_label: str,
    unified_label_name: str,
    *,
    width: int = 320,
    height: int = 240,
) -> np.ndarray:
    """Render a simple debug panel for patch-level RSCD labels."""

    unified_mask = np.full((height, width), IGNORE_LABEL_ID, dtype=np.uint8)
    if unified_label_name != "ignore":
        unified_mask.fill(RSCD_NAME_TO_UNIFIED[normalize_rscd_label(raw_label)])
    panel = Image.fromarray(decode_unified_mask_to_rgb(unified_mask))
    draw = ImageDraw.Draw(panel)
    draw.text((12, 12), f"raw: {raw_label}", fill=(255, 255, 255))
    draw.text((12, 36), f"unified: {unified_label_name}", fill=(255, 255, 255))
    return np.asarray(panel, dtype=np.uint8)


class RSCDSurfaceAuxDataset:
    """RSCD patch-level auxiliary supervision dataset."""

    def __init__(
        self,
        root: str | Path = DEFAULT_RSCD_ROOT,
        *,
        max_samples_per_split: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.max_samples_per_split = max_samples_per_split
        self.samples = self._discover_samples()

    def _discover_samples(self) -> List[Dict[str, object]]:
        samples: List[Dict[str, object]] = []
        for split, split_dir_name in RSCD_SPLIT_DIRS.items():
            split_root = self.root / split_dir_name
            if not split_root.exists():
                continue

            if split == "train":
                image_iter = sorted(split_root.rglob("*.jpg"))
            else:
                image_iter = sorted(split_root.glob("*.jpg"))

            split_count = 0
            for image_path in image_iter:
                if self.max_samples_per_split is not None and split_count >= self.max_samples_per_split:
                    break
                raw_label = infer_rscd_raw_label_from_path(image_path, split)
                label_info = parse_rscd_label(raw_label)
                relative_path = image_path.relative_to(self.root)
                samples.append(
                    {
                        "sample_id": relative_path.with_suffix("").as_posix(),
                        "source": "rscd",
                        "split": split,
                        "image_path": image_path,
                        "seg_label_path": None,
                        "valid_tasks": ["surface_aux"],
                        "raw_label": raw_label,
                        "label_info": label_info,
                    }
                )
                split_count += 1
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample = dict(self.samples[index])
        image_rgb = load_rscd_image(sample["image_path"])
        label_info: RSCDLabelInfo = sample["label_info"]
        sample.update(
            {
                "image_rgb": image_rgb,
                "original_size": tuple(int(v) for v in image_rgb.shape[:2]),
                "meta": {
                    "label_schema": "unified_surface_v1",
                    "raw_label": label_info.raw_label,
                    "normalized_label": label_info.normalized_label,
                    "condition": label_info.condition,
                    "base_material": label_info.base_material,
                    "severity": label_info.severity,
                    "unified_label_id": label_info.unified_label_id,
                    "unified_label_name": label_info.unified_label_name,
                    "task_positioning": (
                        "surface/material auxiliary supervision only; "
                        "not a dense segmentation ground truth by default"
                    ),
                },
            }
        )
        return sample


__all__ = [
    "DEFAULT_RSCD_ROOT",
    "RSCDLabelInfo",
    "RSCDSurfaceAuxDataset",
    "RSCD_SPLIT_DIRS",
    "infer_rscd_raw_label_from_path",
    "load_rscd_image",
    "normalize_rscd_label",
    "parse_rscd_label",
    "render_rscd_label_panel",
]
