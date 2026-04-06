#!/usr/bin/env python3
"""Visualize COCO-style instance segmentation annotations per image.

By default this script loads
`/root/datasets/soohwan/soohwan_datasets/COCOA/COCO_amodal_val2014_with_classes_converted_like_coco.json`
and overlays each image's `annotation.segmentation` masks on top of the
corresponding image using `pycocotools`.

Outputs are saved as PNG files in `visualized_annotations/` under the current
working directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

DEFAULT_JSON_PATH = Path(
    "/root/datasets/soohwan/soohwan_datasets/COCOA/COCO_amodal_val2014_with_classes_converted_like_coco.json"
)
DEFAULT_IMAGE_ROOT = Path("/root/datasets/soohwan/soohwan_datasets/COCOA/val2014")
DEFAULT_OUTPUT_DIRNAME = "visualized_annotations"
MASK_ALPHA = 120


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize COCO instance segmentation annotations per image."
    )
    parser.add_argument(
        "--json-path",
        type=Path,
        default=DEFAULT_JSON_PATH,
        help="Path to the COCO-style annotation JSON.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=DEFAULT_IMAGE_ROOT,
        help="Directory that contains the corresponding image files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd() / DEFAULT_OUTPUT_DIRNAME,
        help="Directory where visualization images will be saved.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit for the number of images to visualize.",
    )
    return parser.parse_args()


def color_from_ann_id(ann_id: int) -> np.ndarray:
    rng = np.random.default_rng(ann_id)
    return rng.integers(0, 256, size=3, dtype=np.uint8)


def apply_mask(base: np.ndarray, mask: np.ndarray, color: np.ndarray) -> np.ndarray:
    alpha = MASK_ALPHA / 255.0
    result = base.copy()
    result[mask] = ((1.0 - alpha) * result[mask] + alpha * color).astype(np.uint8)
    return result


def visualize_image(coco: COCO, img_info: dict, image_root: Path, output_dir: Path) -> None:
    image_path = image_root / img_info["file_name"]
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    ann_ids = coco.getAnnIds(imgIds=[img_info["id"]])
    annotations = coco.loadAnns(ann_ids)

    image = Image.open(image_path).convert("RGB")
    image_array = np.array(image, dtype=np.uint8)

    for annotation in annotations:
        mask = coco.annToMask(annotation).astype(bool)
        color = color_from_ann_id(int(annotation["id"]))
        image_array = apply_mask(image_array, mask, color)

    output_image = Image.fromarray(image_array)
    output_path = output_dir / f"{Path(img_info['file_name']).stem}_vis.png"
    output_image.save(output_path)
    print(f"Saved: {output_path}")


def main() -> None:
    args = parse_args()
    json_path = args.json_path.expanduser().resolve()
    image_root = args.image_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not json_path.is_file():
        raise FileNotFoundError(f"Annotation JSON not found: {json_path}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image root directory not found: {image_root}")

    output_dir.mkdir(parents=True, exist_ok=True)

    coco = COCO(str(json_path))
    image_ids = coco.getImgIds()
    if args.max_images is not None:
        image_ids = image_ids[: args.max_images]

    for image_id in image_ids:
        img_info = coco.loadImgs([image_id])[0]
        visualize_image(coco, img_info, image_root, output_dir)


if __name__ == "__main__":
    main()
