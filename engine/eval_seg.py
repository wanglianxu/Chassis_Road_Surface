"""Evaluate the Stage-1 segmentation-only surface baseline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict

import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.label_map import IGNORE_LABEL_ID, NUM_UNIFIED_SURFACE_CLASSES
from datasets.segmentation_manifest_dataset import ManifestSegmentationDataset, segmentation_collate_fn
from engine.seg_metrics import SegmentationMetrics, summarize_metrics
from models.segmentation_baseline import build_segmentation_baseline


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Stage-1 segmentation-only baseline.")
    parser.add_argument("--config", type=Path, required=True, help="Training/eval YAML config.")
    parser.add_argument("--manifest", type=Path, required=True, help="Validation/test jsonl manifest.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional model state_dict checkpoint.")
    parser.add_argument("--limit-batches", type=int, default=None, help="Evaluate at most N batches.")
    return parser


def load_config(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


@torch.no_grad()
def evaluate(model: torch.nn.Module, dataloader: DataLoader, device: torch.device, *, limit_batches: int | None) -> Dict[str, object]:
    model.eval()
    overall = SegmentationMetrics(NUM_UNIFIED_SURFACE_CLASSES, ignore_index=IGNORE_LABEL_ID)
    per_source: Dict[str, SegmentationMetrics] = {}
    for batch_index, batch in enumerate(dataloader):
        if limit_batches is not None and batch_index >= limit_batches:
            break
        image = batch["image"].to(device)
        target = batch["mask"].to(device)
        logits = model(image)["surface_logits"]
        overall.update(logits, target)
        for item_index, source in enumerate(batch["source"]):
            metric = per_source.setdefault(source, SegmentationMetrics(NUM_UNIFIED_SURFACE_CLASSES, ignore_index=IGNORE_LABEL_ID))
            metric.update(logits[item_index : item_index + 1], target[item_index : item_index + 1])
    return {
        "overall": overall.compute(),
        "per_source": {source: metric.compute() for source, metric in per_source.items()},
    }


def main() -> None:
    args = build_argparser().parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() and config.get("device", "auto") != "cpu" else "cpu")
    dataset_cfg = dict(config.get("dataset", {}))
    eval_cfg = dict(config.get("eval", {}))

    dataset = ManifestSegmentationDataset(
        args.manifest,
        image_size=dataset_cfg.get("image_size", [128, 192]),
        sources=dataset_cfg.get("dense_sources", ["rugd", "rellis3d"]),
        max_samples=dataset_cfg.get("max_samples"),
        mean=dataset_cfg.get("mean", [0.485, 0.456, 0.406]),
        std=dataset_cfg.get("std", [0.229, 0.224, 0.225]),
    )
    print(
        f"Loaded {len(dataset)} dense segmentation samples from {args.manifest}; "
        f"skipped_by_source={dataset.filter_stats.skipped_by_source}; "
        f"skipped_missing_label={dataset.filter_stats.skipped_missing_label}"
    )
    dataloader = DataLoader(
        dataset,
        batch_size=int(eval_cfg.get("batch_size", config.get("train", {}).get("batch_size", 2))),
        shuffle=False,
        num_workers=int(eval_cfg.get("num_workers", config.get("train", {}).get("num_workers", 0))),
        pin_memory=bool(eval_cfg.get("pin_memory", False)),
        collate_fn=segmentation_collate_fn,
    )

    model = build_segmentation_baseline(dict(config.get("model", {}))).to(device)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location=device)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state)

    limit_batches = args.limit_batches
    metrics = evaluate(model, dataloader, device, limit_batches=limit_batches)
    print("Overall")
    print(summarize_metrics(metrics["overall"]))
    print("confusion_matrix:")
    print(metrics["overall"]["confusion_matrix"])
    for source, source_metrics in metrics["per_source"].items():
        print(f"Source: {source}")
        print(summarize_metrics(source_metrics, prefix=source))
        print(f"{source} confusion_matrix:")
        print(source_metrics["confusion_matrix"])


if __name__ == "__main__":
    main()
