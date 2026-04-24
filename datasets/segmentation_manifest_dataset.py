"""Manifest-backed dense segmentation dataset for Stage-1.

Dense mask supervision is limited to sources that actually provide pixel-level
labels:
- RUGD: RGB color masks decoded through the official colormap and remapped.
- RELLIS-3D: ``label_id`` masks remapped to the unified surface label space.

RSCD entries are intentionally skipped here because they are patch/image-level
``surface_aux`` supervision, not dense segmentation ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from datasets.label_map import IGNORE_LABEL_ID
from datasets.rellis_dataset import load_rellis_label_id, remap_rellis_label_ids_to_unified
from datasets.rugd_dataset import decode_rugd_mask_to_unified, load_rugd_mask


DENSE_SEGMENTATION_SOURCES = ("rugd", "rellis3d")


@dataclass(frozen=True)
class ManifestFilterStats:
    total_entries: int
    dense_entries: int
    skipped_by_source: Dict[str, int]
    skipped_missing_label: int


def _has_task(entry: dict, task_name: str) -> bool:
    return task_name in set(entry.get("valid_tasks", []))


def _is_dense_segmentation_entry(entry: dict) -> bool:
    source = entry.get("source")
    if source == "rugd":
        return _has_task(entry, "segmentation") and bool(entry.get("seg_label_path"))
    if source == "rellis3d":
        return _has_task(entry, "seg") and bool(entry.get("seg_label_path"))
    return False


def read_dense_segmentation_manifest(
    manifest_path: str | Path,
    *,
    sources: Sequence[str] = DENSE_SEGMENTATION_SOURCES,
    max_samples: int | None = None,
) -> tuple[List[dict], ManifestFilterStats]:
    """Read a unified manifest and keep only dense segmentation samples."""

    manifest_path = Path(manifest_path)
    allowed_sources = set(sources)
    entries: List[dict] = []
    skipped_by_source: Dict[str, int] = {}
    skipped_missing_label = 0
    total_entries = 0

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total_entries += 1
            entry = json.loads(line)
            source = str(entry.get("source", "unknown"))
            if source not in allowed_sources:
                skipped_by_source[source] = skipped_by_source.get(source, 0) + 1
                continue
            if not entry.get("seg_label_path"):
                skipped_missing_label += 1
                continue
            if not _is_dense_segmentation_entry(entry):
                skipped_by_source[source] = skipped_by_source.get(source, 0) + 1
                continue
            entries.append(entry)

    entries = _round_robin_by_source(entries)
    if max_samples is not None:
        entries = entries[:max_samples]

    stats = ManifestFilterStats(
        total_entries=total_entries,
        dense_entries=len(entries),
        skipped_by_source=skipped_by_source,
        skipped_missing_label=skipped_missing_label,
    )
    return entries, stats


def _round_robin_by_source(entries: Sequence[dict]) -> List[dict]:
    """Interleave sources so small validation dry-runs exercise each source."""

    grouped: Dict[str, List[dict]] = {}
    for entry in entries:
        grouped.setdefault(str(entry.get("source", "unknown")), []).append(entry)

    known_sources = [source for source in DENSE_SEGMENTATION_SOURCES if source in grouped]
    extra_sources = sorted(source for source in grouped if source not in DENSE_SEGMENTATION_SOURCES)
    ordered_sources = known_sources + extra_sources
    interleaved: List[dict] = []
    cursor = 0
    while True:
        added = False
        for source in ordered_sources:
            group = grouped[source]
            if cursor < len(group):
                interleaved.append(group[cursor])
                added = True
        if not added:
            break
        cursor += 1
    return interleaved


def _resize_image(image_rgb: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    height, width = size_hw
    return np.asarray(Image.fromarray(image_rgb).resize((width, height), Image.BILINEAR), dtype=np.uint8)


def _resize_mask(mask: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    height, width = size_hw
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((width, height), Image.NEAREST), dtype=np.uint8)


class ManifestSegmentationDataset(Dataset):
    """Lazy image/mask loader for RUGD + RELLIS-3D dense segmentation."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        image_size: Sequence[int] = (128, 192),
        sources: Sequence[str] = DENSE_SEGMENTATION_SOURCES,
        max_samples: int | None = None,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.entries, self.filter_stats = read_dense_segmentation_manifest(
            self.manifest_path,
            sources=sources,
            max_samples=max_samples,
        )
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        if not self.entries:
            raise ValueError(f"No dense segmentation samples found in manifest: {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.entries)

    def _load_unified_mask(self, entry: dict) -> np.ndarray:
        source = entry["source"]
        if source == "rugd":
            raw_mask_rgb = load_rugd_mask(entry["seg_label_path"])
            colormap_path = entry.get("meta", {}).get("colormap_path")
            if not colormap_path:
                raise ValueError(f"RUGD entry missing meta.colormap_path: {entry.get('sample_id')}")
            return decode_rugd_mask_to_unified(raw_mask_rgb, colormap_path)
        if source == "rellis3d":
            label_id_mask = load_rellis_label_id(entry["seg_label_path"])
            return remap_rellis_label_ids_to_unified(label_id_mask)
        raise ValueError(f"Unsupported dense segmentation source: {source}")

    def __getitem__(self, index: int) -> dict:
        entry = self.entries[index]
        image_rgb = np.asarray(Image.open(entry["image_path"]).convert("RGB"), dtype=np.uint8)
        unified_mask = self._load_unified_mask(entry)

        image_rgb = _resize_image(image_rgb, self.image_size)
        unified_mask = _resize_mask(unified_mask, self.image_size)

        image = torch.from_numpy(image_rgb.copy()).permute(2, 0, 1).float().div(255.0)
        image = (image - self.mean) / self.std
        mask = torch.from_numpy(unified_mask.astype(np.int64))
        return {
            "image": image,
            "mask": mask,
            "source": entry["source"],
            "sample_id": entry["sample_id"],
            "image_path": entry["image_path"],
            "seg_label_path": entry["seg_label_path"],
        }


def segmentation_collate_fn(batch: Sequence[dict]) -> dict:
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "mask": torch.stack([item["mask"] for item in batch], dim=0),
        "source": [item["source"] for item in batch],
        "sample_id": [item["sample_id"] for item in batch],
        "image_path": [item["image_path"] for item in batch],
        "seg_label_path": [item["seg_label_path"] for item in batch],
    }


__all__ = [
    "DENSE_SEGMENTATION_SOURCES",
    "ManifestFilterStats",
    "ManifestSegmentationDataset",
    "read_dense_segmentation_manifest",
    "segmentation_collate_fn",
]
