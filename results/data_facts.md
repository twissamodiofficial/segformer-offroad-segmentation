# Data facts

Dataset: GOOSE 2D (CC BY-SA 4.0), visible-light (`vis`) RGB frames only. Measured on 2026-10-25 from the files in `data/`.

## Frames and scenes

- Total labeled frames: 8807 in 23 scenes (GOOSE official train 7,845 + official val 962, pooled).
- Image size: 2048x1000 for every frame (full resolution); processed copies are 1024x500.
- Labels: 64 GOOSE classes merged into 9 challenge categories with `configs/challenge_label_mapping.csv`. Category 0 (`other`: undefined, ego vehicle, outlier) is ignored in loss and metrics.

| Split | Scenes | Frames |
|---|---|---|
| train | 17 | 5471 |
| val | 3 | 1119 |
| test | 3 | 2217 |

Scene assignment is in `scripts/build_manifest.py` and `data/manifest.csv` (frozen before training); the reasoning is in the README.

## Category pixel share and frame coverage (full-resolution masks)

Each cell: share of all pixels in the split / share of frames in the split that contain at least one pixel of the category.

| Category | Train | Val | Test |
|---|---|---|---|
| 0 other | 1.34% / 100% | 1.40% / 100% | 1.30% / 100% |
| 1 artificial_structures | 2.67% / 47% | 1.35% / 60% | 3.23% / 52% |
| 2 artificial_ground | 13.47% / 48% | 7.76% / 37% | 16.79% / 69% |
| 3 natural_ground | 20.89% / 99% | 23.13% / 100% | 23.92% / 100% |
| 4 obstacle | 4.11% / 81% | 1.78% / 80% | 2.63% / 93% |
| 5 vehicle | 1.37% / 33% | 0.40% / 29% | 0.49% / 31% |
| 6 vegetation | 44.15% / 100% | 44.58% / 100% | 42.06% / 100% |
| 7 human | 0.03% / 15% | 0.02% / 13% | 0.01% / 4% |
| 8 sky | 11.96% / 98% | 19.57% / 95% | 9.57% / 91% |

## Notes

- `human` is rare everywhere (0.01-0.03% of pixels; in 4% of test frames). Report its frame and pixel counts next to any human IoU.
- Category `other` is 1.3-1.4% of pixels in every split, so the ignored fraction is similar across splits.
- Resizing: images were halved with the BOX filter and saved as JPEG (quality 95); masks with nearest-neighbour. Half-size masks agree with full-size masks on 99.4-99.9% of pixels in the 6 frames checked in `notebooks/01_data_check.ipynb`.
- Test scenes contain snow and motorway frames that validation lacks; no training scene is known to contain a motorway. Snow-covered ground is labeled natural ground by GOOSE's mapping.
