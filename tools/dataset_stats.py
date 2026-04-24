"""
Dataset statistics for unified Stage-1 manifests.

Outputs:
- sample counts per source and per split
- class histogram per source
- RUGD pixel histogram in unified label space
- RSCD patch/sample histogram in unified label space
- RELLIS-3D pixel histogram in unified label space
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.label_map import UNIFIED_SURFACE_LABELS
from datasets.rellis_dataset import load_rellis_label_id, remap_rellis_label_ids_to_unified
from datasets.rugd_dataset import decode_rugd_mask_to_unified, load_rugd_mask


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Report per-source dataset statistics from unified manifests.")
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("data_manifest"),
        help="Directory containing train/val/test jsonl files.",
    )
    return parser


def iter_manifest_entries(manifest_path: Path) -> Iterable[Dict[str, object]]:
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> None:
    args = build_argparser().parse_args()
    sample_counts: Dict[str, int] = {}
    split_counts: Dict[str, int] = {}
    source_class_hist: Dict[str, Dict[str, int]] = {}

    for split in ("train", "val", "test"):
        manifest_path = args.manifest_dir / f"{split}.jsonl"
        if not manifest_path.exists():
            continue
        for entry in iter_manifest_entries(manifest_path):
            source = entry["source"]
            sample_counts[source] = sample_counts.get(source, 0) + 1
            split_key = f"{source}:{entry['split']}"
            split_counts[split_key] = split_counts.get(split_key, 0) + 1
            source_class_hist.setdefault(source, {name: 0 for name in UNIFIED_SURFACE_LABELS.values()})

            if source == "rscd":
                unified_name = entry["meta"]["unified_label_name"]
                source_class_hist[source][unified_name] += 1
            elif source == "rugd":
                raw_mask_rgb = load_rugd_mask(entry["seg_label_path"])
                colormap_path = entry["meta"]["colormap_path"]
                unified_mask = decode_rugd_mask_to_unified(raw_mask_rgb, colormap_path)
                for label_id, label_name in UNIFIED_SURFACE_LABELS.items():
                    source_class_hist[source][label_name] += int((unified_mask == label_id).sum())
            elif source == "rellis3d":
                label_id_mask = load_rellis_label_id(entry["seg_label_path"])
                unified_mask = remap_rellis_label_ids_to_unified(label_id_mask)
                for label_id, label_name in UNIFIED_SURFACE_LABELS.items():
                    source_class_hist[source][label_name] += int((unified_mask == label_id).sum())

    print("Per-source sample counts:")
    for source, count in sorted(sample_counts.items()):
        print(f"  {source}: {count}")

    print("\nPer-source split counts:")
    for split_key, count in sorted(split_counts.items()):
        print(f"  {split_key}: {count}")

    print("\nPer-source class histogram:")
    for source, histogram in sorted(source_class_hist.items()):
        print(f"  {source}:")
        total = sum(histogram.values())
        for label_name, count in histogram.items():
            if count:
                print(f"    {label_name}: {count}")
        if total and histogram.get("ignore", 0):
            ignore_ratio = histogram["ignore"] / total
            print(f"    ignore_ratio: {ignore_ratio:.6f}")


if __name__ == "__main__":
    main()
