from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from datasets.segmentation_manifest_dataset import ManifestSegmentationDataset, segmentation_collate_fn


def _write_image(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def test_manifest_segmentation_dataset_decodes_rugd_rellis_and_skips_rscd(tmp_path: Path) -> None:
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    image[..., 0] = 32

    colormap_path = tmp_path / "RUGD_annotation-colormap.txt"
    colormap_path.write_text("1 asphalt 10 20 30\n2 concrete 40 50 60\n", encoding="utf-8")

    rugd_image = tmp_path / "rugd_image.png"
    rugd_mask = tmp_path / "rugd_mask.png"
    _write_image(rugd_image, image)
    _write_image(rugd_mask, np.full((4, 5, 3), (10, 20, 30), dtype=np.uint8))

    rellis_image = tmp_path / "rellis_image.png"
    rellis_label_id = tmp_path / "rellis_label_id.png"
    _write_image(rellis_image, image)
    _write_image(rellis_label_id, np.full((4, 5), 10, dtype=np.uint8))

    rscd_image = tmp_path / "rscd.jpg"
    _write_image(rscd_image, image)

    manifest = tmp_path / "train.jsonl"
    entries = [
        {
            "sample_id": "rugd/0",
            "source": "rugd",
            "split": "train",
            "image_path": str(rugd_image),
            "seg_label_path": str(rugd_mask),
            "valid_tasks": ["segmentation"],
            "original_size": [4, 5],
            "meta": {"colormap_path": str(colormap_path), "label_schema": "unified_surface_v1"},
        },
        {
            "sample_id": "rscd/0",
            "source": "rscd",
            "split": "train",
            "image_path": str(rscd_image),
            "seg_label_path": None,
            "valid_tasks": ["surface_aux"],
            "original_size": [4, 5],
            "meta": {"unified_label_name": "asphalt", "label_schema": "unified_surface_v1"},
        },
        {
            "sample_id": "rellis/0",
            "source": "rellis3d",
            "split": "train",
            "image_path": str(rellis_image),
            "seg_label_path": str(rellis_label_id),
            "valid_tasks": ["seg"],
            "original_size": [4, 5],
            "meta": {"label_source": "label_id", "label_schema": "unified_surface_v1"},
        },
    ]
    manifest.write_text("\n".join(json.dumps(entry) for entry in entries), encoding="utf-8")

    dataset = ManifestSegmentationDataset(manifest, image_size=[8, 10])
    assert len(dataset) == 2
    assert dataset.filter_stats.skipped_by_source["rscd"] == 1

    first = dataset[0]
    second = dataset[1]
    assert first["source"] == "rugd"
    assert first["image"].shape == (3, 8, 10)
    assert first["mask"].shape == (8, 10)
    assert int(first["mask"].unique().item()) == 1
    assert second["source"] == "rellis3d"
    assert int(second["mask"].unique().item()) == 1

    loader = DataLoader(dataset, batch_size=2, collate_fn=segmentation_collate_fn)
    batch = next(iter(loader))
    assert batch["image"].shape == (2, 3, 8, 10)
    assert batch["mask"].shape == (2, 8, 10)
    assert batch["source"] == ["rugd", "rellis3d"]
