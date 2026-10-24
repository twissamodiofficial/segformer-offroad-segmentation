"""Convert GOOSE 64-class label masks into the 9 challenge categories.

Reads data/manifest.csv and configs/challenge_label_mapping.csv, writes one category mask per
frame to data/processed/labels_cat/ at full resolution (resizing comes later, as the last step).
Category ids: 0 other (ignored in loss/metrics), 1 artificial_structures, 2 artificial_ground,
3 natural_ground, 4 obstacle, 5 vehicle, 6 vegetation, 7 human, 8 sky.

Usage:
    python scripts/merge_labels.py
"""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

NUM_SOURCE_CLASSES = 64
NUM_CATEGORIES = 9


def load_lookup(mapping_csv):
    """Build an array where lookup[label_id] is the category id.

    Indexing a NumPy array with a whole mask (lookup[mask]) converts every pixel at once.
    """
    lookup = np.full(256, 255, dtype=np.uint8)  # 255 marks "id not in the mapping"
    with open(mapping_csv) as handle:
        for row in csv.DictReader(handle):
            # The column name is misspelled in the official file ("challege").
            lookup[int(row["label_key"])] = int(row["challege_category_id"])
    assert (lookup[:NUM_SOURCE_CLASSES] < NUM_CATEGORIES).all(), "mapping misses a class id"
    return lookup


def convert(job):
    source, target, lookup = job
    if target.exists():
        return
    mask = np.array(Image.open(source))
    category_mask = lookup[mask]
    # A leftover 255 would mean the mask used an id the mapping does not know.
    if category_mask.max() >= NUM_CATEGORIES:
        raise ValueError(f"{source} has an unmapped label id")
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(category_mask).save(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/goose"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--mapping", type=Path, default=Path("configs/challenge_label_mapping.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/labels_cat"))
    args = parser.parse_args()

    lookup = load_lookup(args.mapping)
    with open(args.manifest) as handle:
        rows = list(csv.DictReader(handle))

    jobs = []
    for row in rows:
        source = args.root / row["label_path"]
        # Same scene folder and filename, so the output can be matched back to the manifest.
        target = args.out / row["scene"] / Path(row["label_path"]).name
        jobs.append((source, target, lookup))

    with Pool(4) as pool:
        pool.map(convert, jobs, chunksize=32)
    print(f"{len(jobs)} category masks in {args.out}")


if __name__ == "__main__":
    main()
