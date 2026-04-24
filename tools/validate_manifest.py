"""
Validate unified Stage-1 manifest jsonl files.

The validator intentionally uses standard-library checks so it can run in a
minimal environment without extra schema dependencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Iterable, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


REQUIRED_FIELDS = [
    "sample_id",
    "source",
    "split",
    "image_path",
    "seg_label_path",
    "valid_tasks",
    "original_size",
    "meta",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate Stage-1 manifest jsonl files.")
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("data_manifest"),
        help="Directory containing train/val/test jsonl files.",
    )
    parser.add_argument(
        "--manifest-paths",
        nargs="*",
        type=Path,
        default=None,
        help="Optional explicit manifest paths. If omitted, train/val/test under --manifest-dir are used.",
    )
    parser.add_argument(
        "--check-files-exist",
        action="store_true",
        help="Also verify that image_path and seg_label_path (if not null) exist.",
    )
    return parser


def iter_manifest_entries(manifest_path: Path) -> Iterable[Dict[str, object]]:
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{manifest_path}:{line_number} is not valid JSON: {exc}") from exc


def validate_entry(entry: Dict[str, object], *, check_files_exist: bool) -> List[str]:
    errors: List[str] = []
    for field in REQUIRED_FIELDS:
        if field not in entry:
            errors.append(f"missing required field '{field}'")

    if errors:
        return errors

    if not isinstance(entry["sample_id"], str) or not entry["sample_id"]:
        errors.append("sample_id must be a non-empty string")
    if entry["source"] not in {"rugd", "rscd", "rellis3d"}:
        errors.append("source must be one of {'rugd', 'rscd', 'rellis3d'}")
    if entry["split"] not in {"train", "val", "test"}:
        errors.append("split must be one of {'train', 'val', 'test'}")
    if not isinstance(entry["image_path"], str) or not entry["image_path"]:
        errors.append("image_path must be a non-empty string")
    if entry["seg_label_path"] is not None and not isinstance(entry["seg_label_path"], str):
        errors.append("seg_label_path must be a string or null")
    if not isinstance(entry["valid_tasks"], list) or not entry["valid_tasks"]:
        errors.append("valid_tasks must be a non-empty list")
    if not isinstance(entry["original_size"], list) or len(entry["original_size"]) != 2:
        errors.append("original_size must be [height, width]")
    if not isinstance(entry["meta"], dict):
        errors.append("meta must be an object/dict")

    if check_files_exist and isinstance(entry["image_path"], str):
        if not Path(entry["image_path"]).exists():
            errors.append(f"image_path does not exist: {entry['image_path']}")
    if check_files_exist and isinstance(entry["seg_label_path"], str):
        if not Path(entry["seg_label_path"]).exists():
            errors.append(f"seg_label_path does not exist: {entry['seg_label_path']}")
    if check_files_exist and entry.get("source") == "rellis3d":
        label_color_path = entry.get("meta", {}).get("label_color_path") if isinstance(entry.get("meta"), dict) else None
        if isinstance(label_color_path, str) and not Path(label_color_path).exists():
            print(f"WARNING: RELLIS-3D label_color_path does not exist: {label_color_path}")

    if entry.get("source") == "rugd" and "segmentation" not in entry.get("valid_tasks", []):
        errors.append("rugd entries must include 'segmentation' in valid_tasks")
    if entry.get("source") == "rscd" and "surface_aux" not in entry.get("valid_tasks", []):
        errors.append("rscd entries must include 'surface_aux' in valid_tasks")
    if entry.get("source") == "rellis3d":
        if "seg" not in entry.get("valid_tasks", []):
            errors.append("rellis3d entries must include 'seg' in valid_tasks")
        if entry.get("meta", {}).get("label_source") != "label_id":
            errors.append("rellis3d entries must set meta.label_source='label_id'")

    return errors


def main() -> None:
    args = build_argparser().parse_args()
    manifest_paths = args.manifest_paths or [
        args.manifest_dir / "train.jsonl",
        args.manifest_dir / "val.jsonl",
        args.manifest_dir / "test.jsonl",
    ]

    total_entries = 0
    total_errors = 0
    for manifest_path in manifest_paths:
        if not manifest_path.exists():
            print(f"Missing manifest: {manifest_path}")
            total_errors += 1
            continue

        manifest_entries = list(iter_manifest_entries(manifest_path))
        total_entries += len(manifest_entries)
        for index, entry in enumerate(manifest_entries, start=1):
            errors = validate_entry(entry, check_files_exist=args.check_files_exist)
            if errors:
                total_errors += len(errors)
                for error in errors:
                    print(f"{manifest_path}:{index}: {error}")

    if total_errors:
        raise SystemExit(f"Manifest validation failed with {total_errors} issue(s).")

    print(f"Validated {total_entries} manifest entries successfully.")


if __name__ == "__main__":
    main()
