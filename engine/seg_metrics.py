"""Metrics for Stage-1 dense surface segmentation."""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor
import torch.nn.functional as F

from datasets.label_map import IGNORE_LABEL_ID, UNIFIED_SURFACE_LABELS


class SegmentationMetrics:
    """Confusion-matrix based segmentation metrics."""

    def __init__(self, num_classes: int, *, ignore_index: int = IGNORE_LABEL_ID) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.confusion_matrix = torch.zeros((self.num_classes, self.num_classes), dtype=torch.int64)

    def update(self, surface_logits: Tensor, target: Tensor) -> None:
        if surface_logits.shape[-2:] != target.shape[-2:]:
            surface_logits = F.interpolate(surface_logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
        pred = surface_logits.argmax(dim=1).detach().cpu().to(torch.int64)
        target = target.detach().cpu().to(torch.int64)

        valid = target != self.ignore_index
        if not valid.any():
            return
        pred = pred[valid]
        target = target[valid]
        in_range = (target >= 0) & (target < self.num_classes) & (pred >= 0) & (pred < self.num_classes)
        if not in_range.any():
            return
        encoded = target[in_range] * self.num_classes + pred[in_range]
        hist = torch.bincount(encoded, minlength=self.num_classes * self.num_classes)
        self.confusion_matrix += hist.reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict[str, object]:
        cm = self.confusion_matrix.to(torch.float64)
        true_positive = torch.diag(cm)
        gt = cm.sum(dim=1)
        pred = cm.sum(dim=0)
        union = gt + pred - true_positive
        valid_union = union > 0
        iou = torch.full((self.num_classes,), float("nan"), dtype=torch.float64)
        iou[valid_union] = true_positive[valid_union] / union[valid_union]

        valid_classes = valid_union.clone()
        if 0 <= self.ignore_index < self.num_classes:
            valid_classes[self.ignore_index] = False
        miou = float(iou[valid_classes].mean().item()) if valid_classes.any() else float("nan")
        total = cm.sum()
        pixel_accuracy = float(true_positive.sum().item() / total.item()) if total.item() > 0 else float("nan")
        per_class_iou = {
            UNIFIED_SURFACE_LABELS.get(class_id, str(class_id)): (
                None if torch.isnan(iou[class_id]) else float(iou[class_id].item())
            )
            for class_id in range(self.num_classes)
        }
        return {
            "miou": miou,
            "pixel_accuracy": pixel_accuracy,
            "per_class_iou": per_class_iou,
            "confusion_matrix": self.confusion_matrix.tolist(),
        }


def summarize_metrics(metrics: Dict[str, object], *, prefix: str = "") -> str:
    head = f"{prefix} " if prefix else ""
    lines = [
        f"{head}mIoU: {metrics['miou']:.6f}",
        f"{head}pixel_accuracy: {metrics['pixel_accuracy']:.6f}",
        f"{head}per_class_iou:",
    ]
    per_class = metrics["per_class_iou"]
    assert isinstance(per_class, dict)
    for name, value in per_class.items():
        value_text = "n/a" if value is None else f"{value:.6f}"
        lines.append(f"  {name}: {value_text}")
    return "\n".join(lines)


__all__ = ["SegmentationMetrics", "summarize_metrics"]
