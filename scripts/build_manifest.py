"""Pool GOOSE official train+val frames and assign our own site-level split.

Writes data/manifest.csv with one row per frame. Nothing is copied or moved on disk.
The split is by whole scene (drive); the reasoning is in the README ("Why we re-split the data").

Usage:
    python scripts/build_manifest.py
"""

import argparse
import csv
import re
from pathlib import Path

# Frozen split. Do not edit after seeing model results.
TEST_SCENES = {
    "2022-11-11_aying",
    "2022-12-07_aying_hills",
    "2023-01-20_aying_mangfall_2",
}
VAL_SCENES = {
    "2022-08-18_putzbrunn_feldwege",
    "2022-08-30_siegertsbrunn_feldwege",
    "2022-10-14_hohenbrunn_feldwege_waldwege",
}

# <scene>__<frame number>_<timestamp ns>_windshield_vis.png
IMAGE_PATTERN = re.compile(r"__(\d+)_(\d+)_windshield_vis\.png$")


def assign_split(scene):
    if scene in TEST_SCENES:
        return "test"
    if scene in VAL_SCENES:
        return "val"
    return "train"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/goose"))
    parser.add_argument("--out", type=Path, default=Path("data/manifest.csv"))
    args = parser.parse_args()

    rows = []
    for original_split in ("train", "val"):
        for scene_dir in sorted((args.root / "images" / original_split).iterdir()):
            scene = scene_dir.name
            for image in sorted(scene_dir.glob("*_windshield_vis.png")):
                match = IMAGE_PATTERN.search(image.name)
                # The label shares the image's stem; only the suffix differs.
                label = args.root / "labels" / original_split / scene / image.name.replace(
                    "_windshield_vis.png", "_labelids.png"
                )
                if not label.exists():
                    raise SystemExit(f"Missing label for {image}")
                rows.append({
                    "scene": scene,
                    "frame": int(match.group(1)),
                    "timestamp_ns": int(match.group(2)),
                    "image_path": image.relative_to(args.root).as_posix(),
                    "label_path": label.relative_to(args.root).as_posix(),
                    "original_split": original_split,
                    "split": assign_split(scene),
                })

    # Integrity checks: every frame once, and no scene split across our splits.
    paths = [row["image_path"] for row in rows]
    assert len(paths) == len(set(paths)), "a frame appears twice"
    scene_splits = {}
    for row in rows:
        scene_splits.setdefault(row["scene"], set()).add(row["split"])
    assert all(len(s) == 1 for s in scene_splits.values()), "a scene is in two splits"
    scenes = set(scene_splits)
    assert TEST_SCENES <= scenes and VAL_SCENES <= scenes, "unknown scene name in split definition"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for name in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == name]
        print(f"{name}: {len(part)} frames, {len({r['scene'] for r in part})} scenes")
    print(f"total: {len(rows)} -> {args.out}")


if __name__ == "__main__":
    main()
