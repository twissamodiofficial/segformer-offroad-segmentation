"""Delete the near-infrared (NIR) images from the GOOSE download.

We only use the visible-light RGB images (`*_windshield_vis.png`). The NIR images are half the
resolution and single channel, so they only take up disk space.

Only files ending in `_windshield_nir.png` under <root>/images are touched. Each one must have
a matching `_windshield_vis.png`, otherwise the script stops without deleting anything.

Usage:
    python scripts/remove_nir.py --dry-run   # show what would be deleted
    python scripts/remove_nir.py
"""

import argparse
from pathlib import Path

NIR_SUFFIX = "_windshield_nir.png"
VIS_SUFFIX = "_windshield_vis.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/goose"))
    parser.add_argument("--dry-run", action="store_true", help="only report, delete nothing")
    args = parser.parse_args()

    nir_files = sorted((args.root / "images").rglob(f"*{NIR_SUFFIX}"))
    if not nir_files:
        print("No NIR files found, nothing to do.")
        return

    # Safety check before deleting anything: every NIR frame must have its RGB twin.
    orphans = [f for f in nir_files if not f.with_name(f.name.replace(NIR_SUFFIX, VIS_SUFFIX)).exists()]
    if orphans:
        raise SystemExit(f"{len(orphans)} NIR files have no matching vis image, e.g. {orphans[0]}. Nothing deleted.")

    total_gb = sum(f.stat().st_size for f in nir_files) / 1e9
    print(f"{len(nir_files)} NIR files, {total_gb:.1f} GB")
    if args.dry_run:
        print("Dry run: nothing deleted.")
        return

    for f in nir_files:
        f.unlink()
    print("Deleted.")


if __name__ == "__main__":
    main()
