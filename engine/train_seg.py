"""Train the Stage-1 segmentation-only surface baseline."""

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
from losses.seg_losses import SegmentationLoss
from models.segmentation_baseline import build_segmentation_baseline


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Stage-1 segmentation-only baseline.")
    parser.add_argument("--config", type=Path, required=True, help="Training YAML config.")
    parser.add_argument("--manifest-train", type=Path, required=True, help="Train jsonl manifest.")
    parser.add_argument("--manifest-val", type=Path, required=True, help="Validation jsonl manifest.")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after N optimizer steps for dry-runs.")
    return parser


def load_config(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data


def _dataset_config(config: Dict[str, object]) -> Dict[str, object]:
    return dict(config.get("dataset", {}))


def build_dataloader(manifest: Path, config: Dict[str, object], *, shuffle: bool) -> DataLoader:
    dataset_cfg = _dataset_config(config)
    train_cfg = dict(config.get("train", {}))
    dataset = ManifestSegmentationDataset(
        manifest,
        image_size=dataset_cfg.get("image_size", [128, 192]),
        sources=dataset_cfg.get("dense_sources", ["rugd", "rellis3d"]),
        max_samples=dataset_cfg.get("max_samples"),
        mean=dataset_cfg.get("mean", [0.485, 0.456, 0.406]),
        std=dataset_cfg.get("std", [0.229, 0.224, 0.225]),
    )
    print(
        f"Loaded {len(dataset)} dense segmentation samples from {manifest}; "
        f"skipped_by_source={dataset.filter_stats.skipped_by_source}; "
        f"skipped_missing_label={dataset.filter_stats.skipped_missing_label}"
    )
    return DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 2)),
        shuffle=shuffle,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=bool(train_cfg.get("pin_memory", False)),
        collate_fn=segmentation_collate_fn,
    )


@torch.no_grad()
def evaluate(model: torch.nn.Module, dataloader: DataLoader, device: torch.device, *, limit_batches: int) -> Dict[str, object]:
    model.eval()
    overall = SegmentationMetrics(NUM_UNIFIED_SURFACE_CLASSES, ignore_index=IGNORE_LABEL_ID)
    per_source: Dict[str, SegmentationMetrics] = {}
    for batch_index, batch in enumerate(dataloader):
        if batch_index >= limit_batches:
            break
        image = batch["image"].to(device)
        target = batch["mask"].to(device)
        logits = model(image)["surface_logits"]
        overall.update(logits, target)
        for item_index, source in enumerate(batch["source"]):
            source_metrics = per_source.setdefault(
                source,
                SegmentationMetrics(NUM_UNIFIED_SURFACE_CLASSES, ignore_index=IGNORE_LABEL_ID),
            )
            source_metrics.update(logits[item_index : item_index + 1], target[item_index : item_index + 1])
    return {
        "overall": overall.compute(),
        "per_source": {source: metric.compute() for source, metric in per_source.items()},
    }


def main() -> None:
    args = build_argparser().parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() and config.get("device", "auto") != "cpu" else "cpu")

    train_loader = build_dataloader(args.manifest_train, config, shuffle=True)
    val_loader = build_dataloader(args.manifest_val, config, shuffle=False)

    model_cfg = dict(config.get("model", {}))
    model = build_segmentation_baseline(model_cfg).to(device)
    loss_fn = SegmentationLoss(ignore_index=int(config.get("loss", {}).get("ignore_index", IGNORE_LABEL_ID))).to(device)

    optim_cfg = dict(config.get("optimizer", {}))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optim_cfg.get("lr", 1e-3)),
        weight_decay=float(optim_cfg.get("weight_decay", 1e-4)),
    )

    max_steps = args.max_steps if args.max_steps is not None else int(config.get("train", {}).get("max_steps", 1000))
    model.train()
    step = 0
    while step < max_steps:
        for batch in train_loader:
            image = batch["image"].to(device)
            target = batch["mask"].to(device)
            output = model(image)
            losses = loss_fn(output["surface_logits"], target)
            optimizer.zero_grad(set_to_none=True)
            losses["loss_total"].backward()
            optimizer.step()

            step += 1
            print(
                f"step={step} "
                f"loss_seg={losses['loss_seg'].item():.6f} "
                f"loss_total={losses['loss_total'].item():.6f}"
            )
            if step >= max_steps:
                break

    val_batches = int(config.get("eval", {}).get("limit_batches", 2))
    metrics = evaluate(model, val_loader, device, limit_batches=val_batches)
    print("Validation overall")
    print(summarize_metrics(metrics["overall"]))
    for source, source_metrics in metrics["per_source"].items():
        print(f"Validation source={source}")
        print(summarize_metrics(source_metrics, prefix=source))


if __name__ == "__main__":
    main()
