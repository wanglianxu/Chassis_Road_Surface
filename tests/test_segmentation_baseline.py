from __future__ import annotations

import math

import torch

from datasets.label_map import IGNORE_LABEL_ID, NUM_UNIFIED_SURFACE_CLASSES
from engine.seg_metrics import SegmentationMetrics
from losses.seg_losses import SegmentationLoss
from models.segmentation_baseline import SegmentationBaseline


def test_segmentation_baseline_forward_shape() -> None:
    model = SegmentationBaseline(num_classes=NUM_UNIFIED_SURFACE_CLASSES, base_channels=8, decoder_channels=16)
    model.eval()
    image = torch.randn(2, 3, 64, 96)
    with torch.no_grad():
        output = model(image)
    assert set(output) == {"surface_logits"}
    assert output["surface_logits"].shape == (2, NUM_UNIFIED_SURFACE_CLASSES, 64, 96)


def test_segmentation_loss_respects_ignore_index() -> None:
    logits = torch.zeros(1, NUM_UNIFIED_SURFACE_CLASSES, 2, 2, requires_grad=True)
    logits.data[:, 1, :, :] = 6.0
    target = torch.tensor([[[1, IGNORE_LABEL_ID], [1, IGNORE_LABEL_ID]]], dtype=torch.long)

    loss_fn = SegmentationLoss(ignore_index=IGNORE_LABEL_ID)
    losses = loss_fn(logits, target)
    losses["loss_total"].backward()

    assert losses["loss_seg"].item() < 0.05
    assert torch.isfinite(logits.grad).all()


def test_segmentation_metrics_compute_expected_iou() -> None:
    metric = SegmentationMetrics(NUM_UNIFIED_SURFACE_CLASSES, ignore_index=IGNORE_LABEL_ID)
    logits = torch.full((1, NUM_UNIFIED_SURFACE_CLASSES, 2, 2), -10.0)
    logits[:, 1, 0, 0] = 10.0
    logits[:, 1, 0, 1] = 10.0
    logits[:, 2, 1, 0] = 10.0
    logits[:, 2, 1, 1] = 10.0
    target = torch.tensor([[[1, 1], [2, IGNORE_LABEL_ID]]], dtype=torch.long)

    metric.update(logits, target)
    result = metric.compute()

    assert math.isclose(result["pixel_accuracy"], 1.0)
    assert math.isclose(result["per_class_iou"]["asphalt"], 1.0)
    assert math.isclose(result["per_class_iou"]["concrete"], 1.0)
    assert result["per_class_iou"]["ignore"] is None
