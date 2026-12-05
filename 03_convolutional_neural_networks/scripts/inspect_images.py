from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from cnn_chapter.data.chapter01_images import load_image_records


def main():
    parser = argparse.ArgumentParser(description="Inspect two Chapter 01 image samples.")
    parser.add_argument("--data-dir", default="../01_data_collection/data/processed/processed/cifar10")
    parser.add_argument("--asset-dir", default="../01_data_collection/data/processed/assets")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--output", default="reports/cifar10_sample_preview.png")
    args = parser.parse_args()

    path = Path(args.data_dir) / f"{args.split}.jsonl"
    records = load_image_records(path)
    asset_root = Path(args.asset_dir)
    chosen = records[:2]
    tile_w, tile_h, label_h = 256, 256, 48
    canvas = Image.new("RGB", (tile_w * len(chosen), tile_h + label_h), "white")
    draw = ImageDraw.Draw(canvas)

    for index, record in enumerate(chosen):
        payload = record["payload"]
        asset = asset_root / payload["asset_ref"]
        with Image.open(asset) as source:
            image = source.convert("RGB")
            original_size = image.size
            image.thumbnail((tile_w, tile_h))
            x = index * tile_w + (tile_w - image.width) // 2
            y = (tile_h - image.height) // 2
            canvas.paste(image, (x, y))
        label_name = record.get("metadata", {}).get("label_name", "unknown")
        draw.text(
            (index * tile_w + 8, tile_h + 8),
            f"label={payload['label']} ({label_name}), size={original_size}",
            fill="black",
        )
        print(json.dumps({
            "sample_id": record["sample_id"],
            "modality": record["modality"],
            "payload": payload,
            "metadata": record.get("metadata", {}),
            "asset_path": str(asset),
        }, indent=2, ensure_ascii=False))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f"Two-sample preview saved: {output}")


if __name__ == "__main__":
    main()
