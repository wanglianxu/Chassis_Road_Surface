"""Losses for Stage-1 surface segmentation."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from datasets.label_map import IGNORE_LABEL_ID


class SegmentationLoss(nn.Module):
    """Dense segmentation CE loss with explicit ignore handling.

    Expected tensors:
    - ``surface_logits``: ``[B, C, H, W]``
    - ``target``: ``[B, H, W]`` with unified label ids
    """

    def __init__(
        self,
        *,
        ignore_index: int = IGNORE_LABEL_ID,
        class_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        weight = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", weight)
        self.ignore_index = int(ignore_index)

    def forward(self, surface_logits: Tensor, target: Tensor) -> Dict[str, Tensor]:
        if surface_logits.ndim != 4:
            raise ValueError(f"Expected logits [B, C, H, W], got {tuple(surface_logits.shape)}")
        if target.ndim != 3:
            raise ValueError(f"Expected target [B, H, W], got {tuple(target.shape)}")
        if surface_logits.shape[-2:] != target.shape[-2:]:
            surface_logits = F.interpolate(
                surface_logits,
                size=target.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        loss_seg = F.cross_entropy(
            surface_logits,
            target.long(),
            weight=self.class_weights,
            ignore_index=self.ignore_index,
        )
        return {"loss_seg": loss_seg, "loss_total": loss_seg}


__all__ = ["SegmentationLoss"]
