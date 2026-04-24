from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from datasets.label_map import IGNORE_LABEL_ID, get_unified_label_id
from datasets.rellis_dataset import (
    RELLIS3DSegmentationDataset,
    remap_rellis_label_ids_to_unified,
)
from tools.build_manifests import build_rellis_manifest_entries
from tools.validate_manifest import validate_entry


def _write_rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((6, 8, 3), color, dtype=np.uint8)).save(path)


def _write_id_mask(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(values.astype(np.uint8)).save(path)


def test_rellis_label_id_remap_to_unified_space():
    label_id = np.array(
        [
            [1, 3, 6, 10],
            [23, 31, 33, 34],
        ],
        dtype=np.uint8,
    )

    unified = remap_rellis_label_ids_to_unified(label_id)

    expected = np.array(
        [
            [
                get_unified_label_id("dirt"),
                get_unified_label_id("grass"),
                get_unified_label_id("water"),
                get_unified_label_id("asphalt"),
            ],
            [
                get_unified_label_id("concrete"),
                get_unified_label_id("water"),
                get_unified_label_id("mud"),
                get_unified_label_id("gravel"),
            ],
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(unified, expected)


def test_rellis_unknown_label_id_warns_and_falls_back_to_ignore():
    label_id = np.array([[255]], dtype=np.uint8)

    with pytest.warns(UserWarning, match="Unknown RELLIS-3D label id"):
        unified = remap_rellis_label_ids_to_unified(label_id)

    assert int(unified[0, 0]) == IGNORE_LABEL_ID


def test_rellis_label_color_is_meta_only_and_label_id_drives_remap(tmp_path: Path):
    sequence_root = tmp_path / "00000"
    stem = "frame000000-000"
    _write_rgb(sequence_root / "pylon_camera_node" / f"{stem}.jpg", (10, 20, 30))
    _write_id_mask(
        sequence_root / "pylon_camera_node_label_id" / f"{stem}.png",
        np.array([[1, 1], [1, 1]], dtype=np.uint8),
    )
    _write_rgb(sequence_root / "pylon_camera_node_label_color" / f"{stem}.png", (255, 0, 0))

    dataset = RELLIS3DSegmentationDataset(tmp_path)
    sample = dataset[0]

    assert sample["source"] == "rellis3d"
    assert sample["valid_tasks"] == ["seg"]
    assert sample["meta"]["label_source"] == "label_id"
    assert sample["meta"]["label_color_path"].endswith(f"{stem}.png")
    assert sample["meta"]["label_color_usage"] == "debug_visualization_only"
    assert set(np.unique(sample["unified_mask"]).tolist()) == {get_unified_label_id("dirt")}


def test_rellis_manifest_entry_matches_unified_schema(tmp_path: Path):
    sequence_root = tmp_path / "00000"
    stem = "frame000000-000"
    _write_rgb(sequence_root / "pylon_camera_node" / f"{stem}.jpg", (10, 20, 30))
    _write_id_mask(
        sequence_root / "pylon_camera_node_label_id" / f"{stem}.png",
        np.array([[3, 3], [3, 3]], dtype=np.uint8),
    )

    entries = build_rellis_manifest_entries(tmp_path)

    assert len(entries) == 1
    entry = entries[0]
    assert entry["source"] == "rellis3d"
    assert entry["image_path"].endswith(".jpg")
    assert entry["seg_label_path"].endswith(".png")
    assert entry["valid_tasks"] == ["seg"]
    assert entry["meta"]["label_source"] == "label_id"
    assert entry["meta"]["label_color_path"] is None
    assert validate_entry(entry, check_files_exist=True) == []
