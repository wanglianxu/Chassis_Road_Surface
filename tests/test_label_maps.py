import numpy as np

from datasets.label_map import (
    IGNORE_LABEL_ID,
    NUM_UNIFIED_SURFACE_CLASSES,
    UNIFIED_SURFACE_LABELS,
    UNIFIED_SURFACE_LABEL_SCHEMA,
    UNIFIED_SURFACE_NAME_TO_ID,
    decode_unified_mask_to_rgb,
    get_unified_label_id,
    get_unified_label_name,
)
from datasets.remap_rules import RUGD_NAME_TO_UNIFIED


def test_unified_surface_schema_matches_stage1_contract():
    assert UNIFIED_SURFACE_LABEL_SCHEMA == "unified_surface_v1"
    assert NUM_UNIFIED_SURFACE_CLASSES == 11
    assert len(UNIFIED_SURFACE_LABELS) == NUM_UNIFIED_SURFACE_CLASSES
    assert UNIFIED_SURFACE_LABELS[0] == "ignore"
    assert UNIFIED_SURFACE_LABELS[8] == "snow"
    assert UNIFIED_SURFACE_LABELS[9] == "ice"
    assert UNIFIED_SURFACE_LABELS[10] == "water"
    assert IGNORE_LABEL_ID == 0


def test_unified_surface_label_ids_are_contiguous():
    assert sorted(UNIFIED_SURFACE_LABELS) == list(range(NUM_UNIFIED_SURFACE_CLASSES))


def test_unified_surface_name_id_roundtrip():
    for label_id, label_name in UNIFIED_SURFACE_LABELS.items():
        assert get_unified_label_name(label_id) == label_name
        assert get_unified_label_id(label_name) == label_id
        assert UNIFIED_SURFACE_NAME_TO_ID[label_name] == label_id


def test_rugd_remap_rules_cover_expected_surface_classes():
    assert RUGD_NAME_TO_UNIFIED["asphalt"] == get_unified_label_id("asphalt")
    assert RUGD_NAME_TO_UNIFIED["concrete"] == get_unified_label_id("concrete")
    assert RUGD_NAME_TO_UNIFIED["dirt"] == get_unified_label_id("dirt")
    assert RUGD_NAME_TO_UNIFIED["gravel"] == get_unified_label_id("gravel")
    assert RUGD_NAME_TO_UNIFIED["sand"] == get_unified_label_id("sand")
    assert RUGD_NAME_TO_UNIFIED["grass"] == get_unified_label_id("grass")
    assert RUGD_NAME_TO_UNIFIED["water"] == get_unified_label_id("water")
    assert RUGD_NAME_TO_UNIFIED["tree"] == IGNORE_LABEL_ID
    assert RUGD_NAME_TO_UNIFIED["vehicle"] == IGNORE_LABEL_ID


def test_decode_unified_mask_to_rgb_returns_rgb_image():
    mask = np.array([[0, 1, 10], [3, 8, 9]], dtype=np.uint8)
    rgb = decode_unified_mask_to_rgb(mask)
    assert rgb.shape == (2, 3, 3)
    assert rgb.dtype == np.uint8
    assert tuple(rgb[0, 0]) == (0, 0, 0)
    assert tuple(rgb[0, 1]) == (64, 64, 64)
    assert tuple(rgb[0, 2]) == (0, 128, 255)
