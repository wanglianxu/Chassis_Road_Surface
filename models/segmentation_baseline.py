"""Stage-1 segmentation-only baseline.

The model intentionally stays inside the Stage-1 output boundary:
- input image tensor: ``[B, 3, H, W]``
- output ``surface_logits``: ``[B, C, H, W]``
- no risk, severity, roughness, multimodal fusion, or Stage-2 sidecar output

It uses a compact CNN encoder with a SegFormer-style/FPN-lite decoder. The
decoder projects multi-scale features to one channel width, upsamples them to
the highest-resolution feature map, fuses them, and upsamples logits back to the
input image size for straightforward dense CE supervision.
"""

from __future__ import annotations

from typing import Dict, List

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from datasets.label_map import NUM_UNIFIED_SURFACE_CLASSES


class ConvBNAct(nn.Module):
    """Small convolution block used by the baseline encoder and decoder."""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class SegmentationBaseline(nn.Module):
    """Lightweight FPN-lite baseline for unified surface segmentation."""

    def __init__(
        self,
        num_classes: int = NUM_UNIFIED_SURFACE_CLASSES,
        *,
        in_channels: int = 3,
        base_channels: int = 32,
        decoder_channels: int = 64,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.stem = nn.Sequential(
            ConvBNAct(in_channels, c1, stride=2),
            ConvBNAct(c1, c1),
        )
        self.stage2 = nn.Sequential(ConvBNAct(c1, c2, stride=2), ConvBNAct(c2, c2))
        self.stage3 = nn.Sequential(ConvBNAct(c2, c3, stride=2), ConvBNAct(c3, c3))
        self.stage4 = nn.Sequential(ConvBNAct(c3, c4, stride=2), ConvBNAct(c4, c4))

        self.projections = nn.ModuleList(
            [
                nn.Conv2d(c1, decoder_channels, kernel_size=1),
                nn.Conv2d(c2, decoder_channels, kernel_size=1),
                nn.Conv2d(c3, decoder_channels, kernel_size=1),
                nn.Conv2d(c4, decoder_channels, kernel_size=1),
            ]
        )
        self.fuse = nn.Sequential(
            ConvBNAct(decoder_channels * 4, decoder_channels),
            nn.Conv2d(decoder_channels, num_classes, kernel_size=1),
        )
        self.num_classes = num_classes

    def forward_features(self, image: Tensor) -> List[Tensor]:
        """Return multi-scale features with strides 2, 4, 8, and 16."""

        p2 = self.stem(image)
        p3 = self.stage2(p2)
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)
        return [p2, p3, p4, p5]

    def forward(self, image: Tensor) -> Dict[str, Tensor]:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"Expected image tensor [B, 3, H, W], got {tuple(image.shape)}")

        input_size = image.shape[-2:]
        features = self.forward_features(image)
        target_size = features[0].shape[-2:]
        projected: List[Tensor] = []
        for feature, projection in zip(features, self.projections):
            x = projection(feature)
            if x.shape[-2:] != target_size:
                x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
            projected.append(x)

        logits = self.fuse(torch.cat(projected, dim=1))
        surface_logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        return {"surface_logits": surface_logits}


def build_segmentation_baseline(config: Dict[str, object] | None = None) -> SegmentationBaseline:
    """Build the baseline from a plain config dictionary."""

    config = {} if config is None else dict(config)
    return SegmentationBaseline(
        num_classes=int(config.get("num_classes", NUM_UNIFIED_SURFACE_CLASSES)),
        in_channels=int(config.get("in_channels", 3)),
        base_channels=int(config.get("base_channels", 32)),
        decoder_channels=int(config.get("decoder_channels", 64)),
    )


__all__ = ["SegmentationBaseline", "build_segmentation_baseline"]
