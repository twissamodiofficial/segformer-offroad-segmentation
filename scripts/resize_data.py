"""Make half-size (1024x500) copies of every image and category mask.

The whole frame is scaled by exactly 0.5, no cropping, so each output pixel comes from one 2x2
block of input pixels. Images use the BOX filter (the average of the 4 pixels); masks use
NEAREST (one of the 4 pixels is copied) so labels are never blended into invented classes.

Full-resolution category masks stay in data/processed/labels_cat/ and are used to score
validation and test; the half-size files are what the model trains on.

Usage:
    python scripts/resize_data.py
"""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

JPEG_QUALITY = 95  # small files, artifacts invisible at this setting; originals are lossless PNG


def resize_one(job):
    source_image, source_mask, target_image, target_mask = job
    if not target_image.exists():
        with Image.open(source_image) as image:
            half = (image.width // 2, image.height // 2)
            target_image.parent.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").resize(half, Image.Resampling.BOX).save(target_image, quality=JPEG_QUALITY)
    if not target_mask.exists():
        with Image.open(source_mask) as mask:
            half = (mask.width // 2, mask.height // 2)
            target_mask.parent.mkdir(parents=True, exist_ok=True)
            mask.resize(half, Image.Resampling.NEAREST).save(target_mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/goose"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--full-masks", type=Path, default=Path("data/processed/labels_cat"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/half"))
    args = parser.parse_args()

    with open(args.manifest) as handle:
        rows = list(csv.DictReader(handle))

    jobs = []
    for row in rows:
        stem = Path(row["image_path"]).stem
        jobs.append((
            args.root / row["image_path"],
            args.full_masks / row["scene"] / Path(row["label_path"]).name,
            args.out / "images" / row["scene"] / f"{stem}.jpg",
            args.out / "masks" / row["scene"] / Path(row["label_path"]).name,
        ))

    with Pool(4) as pool:
        pool.map(resize_one, jobs, chunksize=32)
    print(f"{len(jobs)} frames resized into {args.out}")


if __name__ == "__main__":
    main()
