from pathlib import Path

import numpy as np
import pytest

from datasets.label_map import IGNORE_LABEL_ID, get_unified_label_id
from datasets.rugd_dataset import (
    decode_rugd_rgb_mask,
    load_rugd_colormap,
    parse_rugd_colormap,
    remap_rugd_ids_to_unified,
)


def _write_colormap(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "0 void 0 0 0",
                "1 dirt 108 64 20",
                "3 grass 0 102 0",
                "6 water 0 128 255",
                "10 asphalt 64 64 64",
                "23 concrete 101 101 11",
            ]
        ),
        encoding="utf-8",
    )


def test_parse_rugd_colormap_reads_official_line_format(tmp_path: Path):
    colormap_path = tmp_path / "RUGD_annotation-colormap.txt"
    _write_colormap(colormap_path)

    entries = parse_rugd_colormap(colormap_path)

    assert len(entries) == 6
    assert entries[0].rugd_id == 0
    assert entries[0].name == "void"
    assert entries[-1].color == (101, 101, 11)


def test_decode_rugd_rgb_mask_and_remap_to_unified(tmp_path: Path):
    colormap_path = tmp_path / "RUGD_annotation-colormap.txt"
    _write_colormap(colormap_path)
    color_to_rugd_id, rugd_id_to_name, _ = load_rugd_colormap(colormap_path)

    rgb_mask = np.array(
        [
            [[64, 64, 64], [101, 101, 11], [108, 64, 20]],
            [[0, 102, 0], [0, 128, 255], [0, 0, 0]],
        ],
        dtype=np.uint8,
    )

    rugd_id_mask = decode_rugd_rgb_mask(rgb_mask, color_to_rugd_id)
    unified_mask = remap_rugd_ids_to_unified(rugd_id_mask, rugd_id_to_name)

    expected_rugd = np.array([[10, 23, 1], [3, 6, 0]], dtype=np.int64)
    expected_unified = np.array(
        [
            [
                get_unified_label_id("asphalt"),
                get_unified_label_id("concrete"),
                get_unified_label_id("dirt"),
            ],
            [
                get_unified_label_id("grass"),
                get_unified_label_id("water"),
                IGNORE_LABEL_ID,
            ],
        ],
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(rugd_id_mask, expected_rugd)
    np.testing.assert_array_equal(unified_mask, expected_unified)


def test_decode_rugd_rgb_mask_warns_and_falls_back_for_unknown_color(tmp_path: Path):
    colormap_path = tmp_path / "RUGD_annotation-colormap.txt"
    _write_colormap(colormap_path)
    color_to_rugd_id, _, _ = load_rugd_colormap(colormap_path)

    rgb_mask = np.array([[[1, 2, 3]]], dtype=np.uint8)

    with pytest.warns(UserWarning, match="Unknown RUGD RGB color"):
        decoded = decode_rugd_rgb_mask(rgb_mask, color_to_rugd_id)

    assert decoded.shape == (1, 1)
    assert int(decoded[0, 0]) == IGNORE_LABEL_ID
