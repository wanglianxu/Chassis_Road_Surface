from pathlib import Path

from PIL import Image
import numpy as np
import pytest

from datasets.label_map import IGNORE_LABEL_ID, get_unified_label_id
from datasets.rscd_dataset import (
    RSCDSurfaceAuxDataset,
    infer_rscd_raw_label_from_path,
    parse_rscd_label,
)


def _write_rgb_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 10, 3), color, dtype=np.uint8)).save(path)


def test_infer_rscd_raw_label_from_train_and_eval_layout(tmp_path: Path):
    train_path = tmp_path / "train" / "water_asphalt_smooth" / "sample.jpg"
    val_path = tmp_path / "vali_20k" / "2022012600154714-wet-asphalt-smooth.jpg"

    assert infer_rscd_raw_label_from_path(train_path, "train") == "water_asphalt_smooth"
    assert infer_rscd_raw_label_from_path(val_path, "val") == "wet_asphalt_smooth"


def test_parse_rscd_label_remaps_patch_labels_to_unified_space():
    water_info = parse_rscd_label("water_asphalt_smooth")
    snow_info = parse_rscd_label("fresh_snow")
    ice_info = parse_rscd_label("ice")

    assert water_info.unified_label_id == get_unified_label_id("water")
    assert water_info.condition == "water"
    assert water_info.base_material == "asphalt"

    assert snow_info.unified_label_id == get_unified_label_id("snow")
    assert snow_info.condition == "snow"

    assert ice_info.unified_label_id == get_unified_label_id("ice")
    assert ice_info.base_material == "ice"


def test_parse_rscd_label_warns_and_falls_back_to_ignore_for_unknown_label():
    with pytest.warns(UserWarning, match="Unknown RSCD raw label"):
        label_info = parse_rscd_label("mystery_surface")
    assert label_info.unified_label_id == IGNORE_LABEL_ID


def test_rscd_dataset_adapter_reads_train_val_test_layout(tmp_path: Path):
    _write_rgb_image(
        tmp_path / "train" / "dry_asphalt_smooth" / "train_sample.jpg",
        (10, 20, 30),
    )
    _write_rgb_image(
        tmp_path / "vali_20k" / "2022012600154714-wet-asphalt-smooth.jpg",
        (20, 30, 40),
    )
    _write_rgb_image(
        tmp_path / "test_50k" / "2022012600154714-water-concrete-smooth.jpg",
        (30, 40, 50),
    )

    dataset = RSCDSurfaceAuxDataset(tmp_path)

    assert len(dataset) == 3
    sample_by_split = {dataset[idx]["split"]: dataset[idx] for idx in range(len(dataset))}

    train_sample = sample_by_split["train"]
    assert train_sample["source"] == "rscd"
    assert train_sample["valid_tasks"] == ["surface_aux"]
    assert train_sample["seg_label_path"] is None
    assert train_sample["meta"]["unified_label_name"] == "asphalt"
    assert train_sample["original_size"] == (8, 10)

    val_sample = sample_by_split["val"]
    assert val_sample["meta"]["raw_label"] == "wet_asphalt_smooth"
    assert val_sample["meta"]["unified_label_id"] == get_unified_label_id("asphalt")

    test_sample = sample_by_split["test"]
    assert test_sample["meta"]["raw_label"] == "water_concrete_smooth"
    assert test_sample["meta"]["unified_label_name"] == "water"
