"""Download and extract the GOOSE 2D image dataset (CC BY-SA 4.0, goose-dataset.de).

By default this fetches the train and val splits (~25 GB of zips). The test split has no
labels, so it is only fetched with --include-test.

Usage:
    python scripts/download_goose.py                    # train + val
    python scripts/download_goose.py --include-test     # also the unlabeled test images
    python scripts/download_goose.py --mirror           # use the Fraunhofer mirror
    python scripts/download_goose.py --delete-zips      # free disk space after extracting

The full data is large (~25 GB of zips, roughly double that while extracting), so check free
disk space first. The plan is to download here, sample and resize, then copy only the
processed subset to the training cluster.
Standard library only. GOOSE publishes no checksums, so integrity is checked by opening the
zip (a truncated download has no central directory and fails) and by the CRC check that
extraction does for every file.
"""

import argparse
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_DEST = Path("data/raw/goose")
CHUNK_SIZE = 1024 * 1024  # 1 MiB

# name -> (primary URL, mirror URL, approximate size in GB as listed on the GOOSE site)
SPLITS = {
    "train": (
        "https://goose-dataset.de/storage/goose_2d_train.zip",
        "https://owncloud.fraunhofer.de/index.php/s/8v8aoO6B7dVzAJ4/download",
        22.5,
    ),
    "val": (
        "https://goose-dataset.de/storage/goose_2d_val.zip",
        "https://owncloud.fraunhofer.de/index.php/s/nXgZyiqVOUxrWI9/download",
        2.9,
    ),
    "test": (
        "https://goose-dataset.de/storage/goose_2d_test.zip",
        "https://owncloud.fraunhofer.de/index.php/s/pgSQyZeHNT1vsU1/download",
        3.4,
    ),
}


def download(url, target):
    """Download `url` to `target`, resuming a partial file if one exists."""
    already = target.stat().st_size if target.exists() else 0

    request = urllib.request.Request(url)
    if already:
        request.add_header("Range", f"bytes={already}-")
        print(f"  resuming from {already / 1e9:.2f} GB")

    try:
        response = urllib.request.urlopen(request)
    except urllib.error.HTTPError as error:
        # 416 means "the range starts past the end of the file": we already have all of it.
        if error.code == 416 and already:
            return
        raise

    with response:
        # A server that ignores Range replies 200 with the whole file; appending that to
        # the partial file would corrupt it, so only append on 206 (Partial Content).
        resumed = already > 0 and response.status == 206
        written = already if resumed else 0
        total = written + int(response.headers.get("Content-Length", 0))
        with open(target, "ab" if resumed else "wb") as out:
            while chunk := response.read(CHUNK_SIZE):
                out.write(chunk)
                written += len(chunk)
                print(f"\r  {written / 1e9:6.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()


def extract(archive, extract_dir):
    # Opening the zip fails for a truncated download; extraction checks each file's CRC.
    try:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extract_dir)
    except zipfile.BadZipFile as error:
        raise SystemExit(
            f"{archive} is not a valid zip ({error}). The download is probably incomplete: "
            "run the script again to resume it."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--include-test", action="store_true", help="also fetch unlabeled test images")
    parser.add_argument("--mirror", action="store_true", help="use the Fraunhofer mirror URLs")
    parser.add_argument("--no-extract", action="store_true", help="download only")
    parser.add_argument("--delete-zips", action="store_true", help="remove each zip after extracting it")
    args = parser.parse_args()

    names = ["train", "val"] + (["test"] if args.include_test else [])
    args.dest.mkdir(parents=True, exist_ok=True)

    for name in names:
        primary, mirror, size_gb = SPLITS[name]
        archive = args.dest / f"goose_2d_{name}.zip"
        marker = args.dest / f".extracted_{name}"
        print(f"\n{name} (~{size_gb} GB)")

        if marker.exists():
            print("  already extracted, skipping")
            continue

        download(mirror if args.mirror else primary, archive)

        if args.no_extract:
            continue

        # Extract into the shared root: the zips already contain images/<split> and
        # labels/<split> folders, so they merge into the layout the GOOSE docs describe.
        print("  extracting (this can take a while)...")
        extract(archive, args.dest)
        # The marker tells a rerun that extraction finished, not just started.
        marker.touch()
        print(f"  extracted into {args.dest}")

        if args.delete_zips:
            archive.unlink()
            print("  zip deleted")

    print("\nDone. Next: look at the folder layout (Phase 0).")


if __name__ == "__main__":
    main()
