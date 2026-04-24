"""
Build unified Stage-1 manifests for RUGD, RSCD, and RELLIS-3D.

Manifest assumptions:
- RUGD contributes dense segmentation supervision
- RSCD contributes patch-level ``surface_aux`` supervision only
- RELLIS-3D contributes dense segmentation supervision from label_id masks
- RUGD split is derived deterministically by top-level sequence to reduce
  sequence leakage when no official split file is provided locally
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Iterable, List

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.rscd_dataset import DEFAULT_RSCD_ROOT, RSCDSurfaceAuxDataset
from datasets.rellis_dataset import DEFAULT_RELLIS_ROOT, RELLIS3DSegmentationDataset
from datasets.rugd_dataset import DEFAULT_RUGD_COLORMAP_PATH, RUGDSurfaceDataset


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build unified jsonl manifests for RUGD, RSCD, and RELLIS-3D.")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["rugd", "rscd"],
        choices=["rugd", "rscd", "rellis3d"],
        help="Data sources to include in the output manifests.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data_manifest"),
        help="Directory for train/val/test jsonl outputs.",
    )
    parser.add_argument(
        "--rugd-image-root",
        type=Path,
        default=Path("data/RUGD/RUGD_frames-with-annotations"),
        help="RUGD RGB image root.",
    )
    parser.add_argument(
        "--rugd-annotation-root",
        type=Path,
        default=Path("data/RUGD/RUGD_annotations"),
        help="RUGD RGB annotation root.",
    )
    parser.add_argument(
        "--rugd-colormap",
        type=Path,
        default=DEFAULT_RUGD_COLORMAP_PATH,
        help="RUGD_annotation-colormap.txt path.",
    )
    parser.add_argument(
        "--rscd-root",
        type=Path,
        default=DEFAULT_RSCD_ROOT,
        help="RSCD dataset root.",
    )
    parser.add_argument(
        "--rellis-root",
        type=Path,
        default=DEFAULT_RELLIS_ROOT,
        help="RELLIS-3D dataset root containing sequence directories.",
    )
    parser.add_argument(
        "--limit-per-split",
        type=int,
        default=None,
        help="Optional cap for quick debugging; applies per split after merge.",
    )
    return parser


def _image_size(image_path: Path) -> List[int]:
    with Image.open(image_path) as image:
        width, height = image.size
    return [height, width]


def _assign_rugd_sequence_splits(sequence_names: Iterable[str]) -> Dict[str, str]:
    names = sorted(set(sequence_names))
    if not names:
        return {}

    if len(names) == 1:
        return {names[0]: "train"}

    val_count = max(1, round(len(names) * 0.1))
    test_count = max(1, round(len(names) * 0.1))
    train_count = len(names) - val_count - test_count
    if train_count < 1:
        train_count = max(1, len(names) - 2)
        remaining = len(names) - train_count
        val_count = 1 if remaining > 0 else 0
        test_count = remaining - val_count

    split_map: Dict[str, str] = {}
    for name in names[:train_count]:
        split_map[name] = "train"
    for name in names[train_count : train_count + val_count]:
        split_map[name] = "val"
    for name in names[train_count + val_count :]:
        split_map[name] = "test"
    return split_map


def _assign_sequence_splits(sequence_names: Iterable[str]) -> Dict[str, str]:
    names = sorted(set(sequence_names))
    if not names:
        return {}
    if len(names) == 1:
        return {names[0]: "train"}
    if len(names) == 2:
        return {names[0]: "train", names[1]: "val"}
    return {
        name: "train" if index < max(1, len(names) - 2) else ("val" if index == len(names) - 2 else "test")
        for index, name in enumerate(names)
    }


def build_rugd_manifest_entries(
    image_root: Path,
    annotation_root: Path,
    colormap_path: Path,
) -> List[Dict[str, object]]:
    dataset = RUGDSurfaceDataset(image_root=image_root, annotation_root=annotation_root, colormap_path=colormap_path)
    sequence_split_map = _assign_rugd_sequence_splits(
        sample["sample_id"].split("/", maxsplit=1)[0] for sample in dataset.samples
    )
    entries: List[Dict[str, object]] = []
    for sample in dataset.samples:
        image_path = Path(sample["image_path"])
        sample_id = str(sample["sample_id"])
        sequence_name = sample_id.split("/", maxsplit=1)[0]
        entries.append(
            {
                "sample_id": sample_id,
                "source": "rugd",
                "split": sequence_split_map.get(sequence_name, "train"),
                "image_path": str(image_path),
                "seg_label_path": str(sample["seg_label_path"]),
                "valid_tasks": ["segmentation"],
                "original_size": _image_size(image_path),
                "meta": {
                    "label_schema": "unified_surface_v1",
                    "sequence_id": sequence_name,
                    "colormap_path": str(colormap_path),
                    "split_assumption": (
                        "deterministic split by top-level RUGD sequence because no official split file "
                        "was configured in the local repo"
                    ),
                    "raw_annotation_format": "rgb_colormap_mask",
                },
            }
        )
    return entries


def build_rscd_manifest_entries(root: Path, *, limit_per_split: int | None = None) -> List[Dict[str, object]]:
    dataset = RSCDSurfaceAuxDataset(root=root, max_samples_per_split=limit_per_split)
    entries: List[Dict[str, object]] = []
    for sample in dataset.samples:
        image_path = Path(sample["image_path"])
        label_info = sample["label_info"]
        entries.append(
            {
                "sample_id": str(sample["sample_id"]),
                "source": "rscd",
                "split": str(sample["split"]),
                "image_path": str(image_path),
                "seg_label_path": None,
                "valid_tasks": ["surface_aux"],
                "original_size": _image_size(image_path),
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
                        "surface/material auxiliary supervision only; not a dense segmentation "
                        "ground truth by default"
                    ),
                },
            }
        )
    return entries


def build_rellis_manifest_entries(root: Path) -> List[Dict[str, object]]:
    dataset = RELLIS3DSegmentationDataset(root=root)
    sequence_split_map = _assign_sequence_splits(sample.sequence_id for sample in dataset.samples)
    entries: List[Dict[str, object]] = []
    for sample in dataset.samples:
        image_path = Path(sample.image_path)
        meta: Dict[str, object] = {
            "label_schema": "unified_surface_v1",
            "sequence_id": sample.sequence_id,
            "label_source": "label_id",
            "label_color_path": str(sample.label_color_path) if sample.label_color_path else None,
            "label_color_usage": "debug_visualization_only",
        }
        entries.append(
            {
                "sample_id": sample.sample_id,
                "source": "rellis3d",
                "split": sequence_split_map.get(sample.sequence_id, "train"),
                "image_path": str(image_path),
                "seg_label_path": str(sample.label_id_path),
                "valid_tasks": ["seg"],
                "original_size": _image_size(image_path),
                "meta": meta,
            }
        )
    return entries


def limit_entries_per_split(entries: List[Dict[str, object]], limit: int | None) -> List[Dict[str, object]]:
    if limit is None:
        return entries

    kept: List[Dict[str, object]] = []
    split_counts: Dict[str, int] = {}
    for entry in entries:
        split = str(entry["split"])
        split_counts.setdefault(split, 0)
        if split_counts[split] >= limit:
            continue
        kept.append(entry)
        split_counts[split] += 1
    return kept


def write_manifest(output_path: Path, entries: List[Dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main() -> None:
    args = build_argparser().parse_args()

    all_entries: List[Dict[str, object]] = []
    if "rugd" in args.sources:
        rugd_entries = build_rugd_manifest_entries(
            image_root=args.rugd_image_root,
            annotation_root=args.rugd_annotation_root,
            colormap_path=args.rugd_colormap,
        )
        all_entries.extend(limit_entries_per_split(rugd_entries, args.limit_per_split))
    if "rscd" in args.sources:
        rscd_entries = build_rscd_manifest_entries(root=args.rscd_root, limit_per_split=args.limit_per_split)
        all_entries.extend(limit_entries_per_split(rscd_entries, args.limit_per_split))
    if "rellis3d" in args.sources:
        rellis_entries = build_rellis_manifest_entries(root=args.rellis_root)
        all_entries.extend(limit_entries_per_split(rellis_entries, args.limit_per_split))

    for split in ("train", "val", "test"):
        split_entries = [entry for entry in all_entries if entry["split"] == split]
        output_path = args.output_dir / f"{split}.jsonl"
        write_manifest(output_path, split_entries)
        print(f"Wrote {len(split_entries)} entries to {output_path}")


if __name__ == "__main__":
    main()
