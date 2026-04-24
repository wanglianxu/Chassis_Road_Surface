"""
Visualize the RUGD RGB-mask decode pipeline.

Shows three panels side by side:
- original image
- raw RUGD RGB annotation
- remapped unified single-channel mask rendered as RGB
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.label_map import decode_unified_mask_to_rgb
from datasets.rugd_dataset import (
    DEFAULT_RUGD_COLORMAP_PATH,
    decode_rugd_rgb_mask,
    load_rgb_image,
    load_rugd_colormap,
    load_rugd_mask,
    remap_rugd_ids_to_unified,
    visualize_rugd_sample_arrays,
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize RUGD RGB-mask decoding and unified label remapping."
    )
    parser.add_argument("--image", type=Path, required=False, help="Path to the original RGB image.")
    parser.add_argument("--mask", type=Path, required=False, help="Path to the RUGD RGB annotation mask.")
    parser.add_argument(
        "--colormap",
        type=Path,
        default=DEFAULT_RUGD_COLORMAP_PATH,
        help="Path to RUGD_annotation-colormap.txt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/rugd_decode_preview.png"),
        help="Path to save the side-by-side visualization PNG.",
    )
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    if args.image is None or args.mask is None:
        parser.error("--image and --mask are required unless you only use --help.")

    color_to_rugd_id, rugd_id_to_name, _ = load_rugd_colormap(args.colormap)
    image_rgb = load_rgb_image(args.image)
    raw_mask_rgb = load_rugd_mask(args.mask)
    rugd_id_mask = decode_rugd_rgb_mask(raw_mask_rgb, color_to_rugd_id)
    unified_mask = remap_rugd_ids_to_unified(rugd_id_mask, rugd_id_to_name)
    unified_mask_rgb = decode_unified_mask_to_rgb(unified_mask)
    preview = visualize_rugd_sample_arrays(
        image_rgb=image_rgb,
        raw_mask_rgb=raw_mask_rgb,
        unified_mask=unified_mask,
        unified_mask_rgb=unified_mask_rgb,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(preview).save(args.output)
    print(f"Saved visualization to {args.output}")


if __name__ == "__main__":
    main()
