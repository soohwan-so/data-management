#!/usr/bin/env python3
"""Convert COCOA with-classes annotations to COCO 2017 instance format.

This script reads a COCOA-style JSON file, replaces each annotation's
`segmentation` value with `visible_mask`, keeps the remaining COCO instance
fields unchanged, and writes the converted dataset to `output.json` in the
current working directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


COCO_TOP_LEVEL_KEYS = ("info", "licenses", "images", "annotations", "categories")
COCO_INSTANCE_ANNOTATION_KEYS = (
    "segmentation",
    "area",
    "iscrowd",
    "image_id",
    "bbox",
    "category_id",
    "id",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a COCOA *_with_classes.json file to COCO 2017 instance "
            "annotation format by replacing annotation.segmentation with "
            "annotation.visible_mask."
        )
    )
    parser.add_argument(
        "input_json",
        help="Path to the input COCOA JSON file to convert.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Input JSON must be a top-level object.")

    missing_keys = [key for key in COCO_TOP_LEVEL_KEYS if key not in data]
    if missing_keys:
        raise KeyError(f"Input JSON is missing required top-level keys: {missing_keys}")

    if not isinstance(data["annotations"], list):
        raise ValueError("Input JSON 'annotations' must be a list.")

    return data


def convert_annotation(annotation: dict, index: int) -> dict:
    if not isinstance(annotation, dict):
        raise ValueError(f"Annotation at index {index} must be an object.")

    if "visible_mask" not in annotation:
        raise KeyError(f"Annotation at index {index} is missing 'visible_mask'.")

    missing_keys = [
        key
        for key in COCO_INSTANCE_ANNOTATION_KEYS
        if key != "segmentation" and key not in annotation
    ]
    if missing_keys:
        raise KeyError(
            f"Annotation at index {index} is missing required COCO keys: {missing_keys}"
        )

    return {
        "segmentation": annotation["visible_mask"],
        "area": annotation["area"],
        "iscrowd": annotation["iscrowd"],
        "image_id": annotation["image_id"],
        "bbox": annotation["bbox"],
        "category_id": annotation["category_id"],
        "id": annotation["id"],
    }


def convert_dataset(data: dict) -> dict:
    return {
        "info": data["info"],
        "licenses": data["licenses"],
        "images": data["images"],
        "annotations": [
            convert_annotation(annotation, index)
            for index, annotation in enumerate(data["annotations"])
        ],
        "categories": data["categories"],
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_json).expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSON file not found: {input_path}")

    data = load_json(input_path)
    converted = convert_dataset(data)

    output_path = Path.cwd() / "output.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False)

    print(f"Saved converted JSON to: {output_path}")


if __name__ == "__main__":
    main()
