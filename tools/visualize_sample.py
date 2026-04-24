"""
Visualize a sample from the unified Stage-1 manifest.

Supports:
- RUGD: original image, raw RGB mask, remapped unified mask, overlay
- RSCD: original image, raw patch label panel, remapped unified label panel, overlay
- RELLIS-3D: original image, label_color, remapped unified mask, overlay
- optional model prediction panels when --prediction-config is provided
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.label_map import decode_unified_mask_to_rgb, get_unified_label_id
from datasets.rellis_dataset import (
    load_rellis_image,
    load_rellis_label_color,
    load_rellis_label_id,
    remap_rellis_label_ids_to_unified,
)
from datasets.rscd_dataset import load_rscd_image
from datasets.rugd_dataset import decode_rugd_mask_to_unified, load_rgb_image, load_rugd_mask
from models.segmentation_baseline import build_segmentation_baseline


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize a manifest sample with source-specific decoding.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to a jsonl manifest.")
    parser.add_argument(
        "--source",
        choices=["rugd", "rscd", "rellis3d"],
        default=None,
        help="Optional source filter before applying --index.",
    )
    parser.add_argument("--index", type=int, default=0, help="Zero-based sample index within the manifest.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/visualize_sample.png"),
        help="Output image path.",
    )
    parser.add_argument(
        "--prediction-config",
        type=Path,
        default=None,
        help="Optional segmentation config; when set, append predicted mask and prediction overlay panels.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional segmentation model checkpoint.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Prediction device.")
    return parser


def _render_text_panel(title: str, lines: list[str], *, fill: tuple[int, int, int], size: tuple[int, int]) -> np.ndarray:
    panel = Image.new("RGB", size, fill)
    draw = ImageDraw.Draw(panel)
    draw.text((12, 12), title, fill=(255, 255, 255))
    y = 38
    for line in lines:
        draw.text((12, y), line, fill=(255, 255, 255))
        y += 22
    return np.asarray(panel, dtype=np.uint8)


def _stack_panels(*panels: np.ndarray) -> np.ndarray:
    height = max(panel.shape[0] for panel in panels)
    width = sum(panel.shape[1] for panel in panels)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cursor = 0
    for panel in panels:
        panel_h, panel_w = panel.shape[:2]
        canvas[:panel_h, cursor : cursor + panel_w] = panel
        cursor += panel_w
    return canvas


def _predict_unified_mask(image_rgb: np.ndarray, config_path: Path, checkpoint_path: Path | None, device_arg: str) -> np.ndarray:
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    dataset_cfg = dict(config.get("dataset", {}))
    image_size = dataset_cfg.get("image_size", [128, 192])
    height, width = int(image_size[0]), int(image_size[1])
    mean = torch.tensor(dataset_cfg.get("mean", [0.485, 0.456, 0.406]), dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(dataset_cfg.get("std", [0.229, 0.224, 0.225]), dtype=torch.float32).view(3, 1, 1)

    resized = np.asarray(Image.fromarray(image_rgb).resize((width, height), Image.BILINEAR), dtype=np.uint8)
    tensor = torch.from_numpy(resized.copy()).permute(2, 0, 1).float().div(255.0)
    tensor = ((tensor - mean) / std).unsqueeze(0)

    use_cuda = torch.cuda.is_available() and device_arg != "cpu"
    device = torch.device("cuda" if (device_arg == "cuda" or (device_arg == "auto" and use_cuda)) else "cpu")
    model = build_segmentation_baseline(dict(config.get("model", {}))).to(device)
    if checkpoint_path is not None:
        state = torch.load(checkpoint_path, map_location=device)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        logits = model(tensor.to(device))["surface_logits"]
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    return np.asarray(
        Image.fromarray(pred).resize((image_rgb.shape[1], image_rgb.shape[0]), Image.NEAREST),
        dtype=np.uint8,
    )


def _append_prediction_panels(
    preview: np.ndarray,
    image_rgb: np.ndarray,
    config_path: Path | None,
    checkpoint_path: Path | None,
    device_arg: str,
) -> np.ndarray:
    if config_path is None:
        return preview
    pred_mask = _predict_unified_mask(image_rgb, config_path, checkpoint_path, device_arg)
    pred_rgb = decode_unified_mask_to_rgb(pred_mask)
    pred_overlay = ((image_rgb.astype(np.float32) * 0.55) + (pred_rgb.astype(np.float32) * 0.45)).astype(np.uint8)
    return _stack_panels(preview, pred_rgb, pred_overlay)


def _load_entry(manifest_path: Path, index: int, source: str | None) -> dict:
    with manifest_path.open("r", encoding="utf-8") as handle:
        entries = [json.loads(line) for line in handle if line.strip()]
    if source is not None:
        entries = [entry for entry in entries if entry.get("source") == source]
    return entries[index]


def visualize_rugd_entry(entry: dict) -> np.ndarray:
    image_rgb = load_rgb_image(entry["image_path"])
    raw_mask_rgb = load_rugd_mask(entry["seg_label_path"])
    unified_mask = decode_rugd_mask_to_unified(raw_mask_rgb, entry["meta"]["colormap_path"])
    unified_rgb = decode_unified_mask_to_rgb(unified_mask)
    overlay = ((image_rgb.astype(np.float32) * 0.55) + (unified_rgb.astype(np.float32) * 0.45)).astype(np.uint8)
    return _stack_panels(image_rgb, raw_mask_rgb, unified_rgb, overlay)


def visualize_rscd_entry(entry: dict) -> np.ndarray:
    image_rgb = load_rscd_image(entry["image_path"])
    raw_panel = _render_text_panel(
        "RSCD raw label",
        [
            f"source: {entry['source']}",
            f"split: {entry['split']}",
            f"raw: {entry['meta']['raw_label']}",
        ],
        fill=(40, 40, 40),
        size=(image_rgb.shape[1], image_rgb.shape[0]),
    )
    unified_mask = np.full(image_rgb.shape[:2], get_unified_label_id(entry["meta"]["unified_label_name"]), dtype=np.uint8)
    unified_panel = decode_unified_mask_to_rgb(unified_mask)
    unified_panel_img = Image.fromarray(unified_panel)
    draw = ImageDraw.Draw(unified_panel_img)
    draw.text((12, 12), "RSCD unified remap", fill=(255, 255, 255))
    draw.text((12, 38), f"label: {entry['meta']['unified_label_name']}", fill=(255, 255, 255))
    overlay = ((image_rgb.astype(np.float32) * 0.55) + (unified_panel.astype(np.float32) * 0.45)).astype(np.uint8)
    return _stack_panels(image_rgb, raw_panel, np.asarray(unified_panel_img, dtype=np.uint8), overlay)


def visualize_rellis_entry(entry: dict) -> np.ndarray:
    image_rgb = load_rellis_image(entry["image_path"])
    label_id_mask = load_rellis_label_id(entry["seg_label_path"])
    unified_mask = remap_rellis_label_ids_to_unified(label_id_mask)
    unified_rgb = decode_unified_mask_to_rgb(unified_mask)

    label_color_path = entry.get("meta", {}).get("label_color_path")
    if label_color_path:
        label_color_rgb = load_rellis_label_color(label_color_path)
    else:
        label_color_rgb = _render_text_panel(
            "RELLIS label_color missing",
            ["debug image unavailable"],
            fill=(30, 30, 30),
            size=(image_rgb.shape[1], image_rgb.shape[0]),
        )

    overlay = ((image_rgb.astype(np.float32) * 0.55) + (unified_rgb.astype(np.float32) * 0.45)).astype(np.uint8)
    return _stack_panels(image_rgb, label_color_rgb, unified_rgb, overlay)


def main() -> None:
    args = build_argparser().parse_args()
    entry = _load_entry(args.manifest, args.index, args.source)
    if entry["source"] == "rugd":
        preview = visualize_rugd_entry(entry)
        image_rgb = load_rgb_image(entry["image_path"])
    elif entry["source"] == "rscd":
        preview = visualize_rscd_entry(entry)
        image_rgb = load_rscd_image(entry["image_path"])
    elif entry["source"] == "rellis3d":
        preview = visualize_rellis_entry(entry)
        image_rgb = load_rellis_image(entry["image_path"])
    else:
        raise ValueError(f"Unsupported source for visualization: {entry['source']}")
    preview = _append_prediction_panels(
        preview,
        image_rgb,
        args.prediction_config,
        args.checkpoint,
        args.device,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(preview).save(args.output)
    print(f"Saved visualization to {args.output}")


if __name__ == "__main__":
    main()
