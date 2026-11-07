# cv-segmentation

Fine-tuning a pretrained SegFormer for semantic segmentation of off-road and rural driving scenes
(GOOSE 2D dataset), with IoU and Dice implemented from a confusion matrix and checked against torchmetrics.

## Results

Our own 8-class merge of the GOOSE labels and our own split by scene (see below), so the numbers are not
comparable with the GOOSE benchmark. Mean IoU; validation is 1,119 frames from 3 scenes, test is 2,217
frames from 3 other scenes.

| Model | Validation | Test |
|---|---|---|
| Every pixel = vegetation | 0.057 | |
| Most common class at each pixel position | 0.138 | |
| SegFormer-B0, untrained decode head | 0.041 | |
| SegFormer-B0 fine-tuned, cross-entropy (mean of 2 seeds) | 0.715 | |
| SegFormer-B0 fine-tuned, cross-entropy + Dice (mean of 2 seeds) | 0.722 | |
| SegFormer-B2 fine-tuned, cross-entropy | 0.761 | |
| **SegFormer-B2 fine-tuned, cross-entropy + Dice** | **0.769** | **0.757** |

Only the last model was scored on test, once, after it was chosen on validation. The B2 rows are single
runs. Details, per-class scores and the seed spread are in `results/baselines.md`; where the model fails is in
`results/error_analysis.md` (weakest classes: obstacle and human, and the natural ground / vegetation boundary).

## Running it

```
pip install -r requirements.txt
python -m scripts.train --config configs.train.smoke           # small CPU run to check the pipeline
CONFIG=configs.train.b2_dice sbatch scripts/train.sh            # full run on the Slurm cluster
python -m scripts.eval_baseline constant --split val            # baselines
python -m scripts.visualize --checkpoint checkpoints/b2_dice/best.pt --model b2 --n 8
python -m scripts.confusion_matrix --checkpoint checkpoints/b2_dice/best.pt --model b2
python -m scripts.eval_test --run b2_dice --final               # test split, once
```

Each experiment is a Python file in `configs/train/`. `src/` holds the dataset, metrics, losses and training
loop, `scripts/` the entry points, `tests/` the unit tests (`python -m pytest`), and `results/` every recorded
score. `PLAN.md` is the original plan (written for a different dataset) and `working-note.md` records the
decisions made since.

## Data setup

Run these from the repo root. Create a Python 3.11 virtual environment and
`pip install -r requirements.txt` first (steps 1-5 only need NumPy and Pillow; the notebook also
needs Matplotlib and ipykernel).

1. **Download GOOSE 2D (train + val, about 25 GB of zips).** Check free disk space first; extracting
   needs roughly as much again. `--delete-zips` removes each zip after it is extracted.
   ```
   python3 scripts/download_goose.py --delete-zips
   ```
   A rerun resumes an interrupted download and skips splits that are already extracted.

2. **Remove the NIR images** (we use the RGB `vis` images only; frees about 2 GB).
   Use `--dry-run` first to see what would be deleted.
   ```
   python3 scripts/remove_nir.py
   ```

3. **Build the frame manifest and our split.** This pools GOOSE's official train and val frames and
   assigns whole scenes to our own train / val / test split (see "Why we re-split the data" below).
   Writes `data/manifest.csv`.
   ```
   python3 scripts/build_manifest.py
   ```

4. **Merge the 64 GOOSE classes into 9 categories.** Uses `configs/challenge_label_mapping.csv`
   (already in the repo; the official mapping file from
   https://goose-dataset.de/docs/resources/challenge_label_mapping.csv). Writes full-resolution
   category masks to `data/processed/labels_cat/`. If the mapping ever changes, delete that folder first.
   ```
   python3 scripts/merge_labels.py
   ```

5. **Make half-size copies for training.** Scales every frame by exactly 0.5 (2048x1000 to 1024x500,
   no cropping): images with the BOX filter (average of each 2x2 block), saved as JPEG quality 95;
   masks with nearest-neighbour so labels are never blended. The full-size masks from step 4 are
   kept: validation and test are scored against them, with the model's output scores upsampled.
   Writes `data/processed/half/` (about 1.5 GB).
   ```
   python3 scripts/resize_data.py
   ```

6. **Check the result by eye.** Open `notebooks/01_data_check.ipynb`: it shows images with their mask
   overlaid, checks that half-size and full-size masks agree, and confirms each scene is in one split.
   Measured dataset statistics are in `results/data_facts.md`.

Raw and processed data live under `data/raw/` and `data/processed/`, which are gitignored.
`data/manifest.csv` is committed so the split stays frozen.

## Why we re-split the data

**We merged GOOSE's official train and val and made our own split.** GOOSE's official val is cut from
the same recording sessions as its train: all 8 val scene names also appear in train, with
neighbouring frame numbers (e.g. `neubiberg_sunny` is train frames 193-378 and val frames 379-459).
Testing on it would measure "new stretches of places the model has seen", with a small leak at the
cut points. Instead we pool all 8,807 frames and assign **whole drives (scenes)** to one split,
never frames. The split is defined in `scripts/build_manifest.py`, written to `data/manifest.csv`,
and frozen before any training.

| Split | Scenes | Frames |
|---|---|---|
| Test | `aying`, `aying_hills`, `aying_mangfall_2` (rural roads, forest tracks, fields, some snow and motorway) | 2,217 |
| Validation | `putzbrunn`, `siegertsbrunn`, `hohenbrunn` (field paths and village streets) | 1,119 |
| Train | the other 17 scenes | 5,471 |

**Why this split: a controlled shift, not a complete domain change.** Test is a new area the model
never trains on, but it contains kinds of scenes that training also contains. Measured on our
9-category masks (share of pixels / share of frames containing the category):

| Category | Train | Val | Test |
|---|---|---|---|
| vegetation | 44.2% | 44.6% | 42.1% |
| natural ground | 20.9% | 23.1% | 23.9% |
| artificial ground | 13.5% | 7.8% | 16.8% |
| sky | 12.0% | 19.6% | 9.6% |
| obstacle | 4.1% | 1.8% | 2.6% |
| vehicle | 1.4% | 0.4% | 0.5% |
| human | 0.03% (15% of frames) | 0.02% (13%) | 0.01% (4%) |

The big categories are within a few points of each other. The differences that remain are real:
validation is more open (more sky, less road) than test, and test has few people.

**What training has that resembles the test scenes.** Each test drive covers several kinds of scene.
The "contains" column is our impression from five frames spread across each drive, not a measurement.
The "closest training scenes" column is measured: the distance is half the sum of absolute
differences between two scenes' category shares (excluding `other`), in percentage points of pixels
(0 = identical mix). It compares class mix only, not appearance.

| Test drive | Contains (impression) | Closest training scenes (distance) |
|---|---|---|
| `aying` | asphalt country road, forest gravel track, fields, village edge | `campus` (13.0), `garching_2` (16.3), `campus_rain_2` (20.0) |
| `aying_hills` | village road, forest tracks with frost, motorway underpass | `garching_uebungsplatz_2` (9.5), `garching` (10.5), `garching_2` (11.2) |
| `aying_mangfall_2` | frosty fields, snowy forest tracks, village streets, motorway | `campus` (10.9), `garching_2` (18.4), `campus_rain_2` (19.1) |

Each test drive has at least one training scene with a similar class mix (9.5 to 13 points), and the
farthest training scene from `aying` is 40.3 points away, so the shift is far from the worst case.
It is not tiny either: for comparison, the rejected Neubiberg scenes have nearest training scenes at
14.0 to 16.7 points, only moderately further. Snow and frost have little training coverage
(`campus_snow` has 31 frames), and we found no motorway scenes in training.

**What we rejected: Neubiberg as the test set.** It is the only town-street site. Its artificial
ground is 32.8% of pixels vs 12.3% in the training scenes, and vehicles appear in 91% of its frames
vs 27%. That would mostly measure a different domain, not generalization to a new place. It also
holds about half of all frames with people and most of the vehicles, so holding it out would starve
training of both. It stays in training.

**Known limits:**
- Test has snow and motorway frames that validation lacks, so validation cannot warn about those.
- We could not prove that no training drive covers the same roads as Aying (no location metadata in
  the download), only that we saw no overlap in sample frames.
- `human` is too rare for a stable score anywhere; always report it with its frame and pixel counts.
- The test result describes Aying, not every unseen environment.

## Data license

GOOSE is published under CC BY-SA 4.0 by its authors (goose-dataset.de). Credit them in anything
derived from it, and share derived data under the same license.
