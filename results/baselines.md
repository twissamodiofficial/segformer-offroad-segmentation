# Baseline scores (validation split)

Scored on the validation split (1,119 frames, 3 scenes) at full 2048x1000 mask size, run 2026-10-25. Mean IoU and Dice average over classes present in the ground truth (all 8 are present in val). Pixel accuracy is listed only to show how misleading it is: the model that sees nothing scores 45%.

| Baseline | What it does | Mean IoU | Mean Dice | Pixel accuracy |
|---|---|---|---|---|
| 1. All vegetation | every pixel = vegetation | 0.0565 | 0.0778 | 0.4521 |
| 2. Position prior | most common training class at each pixel position (500x1024 table) | 0.1380 | 0.1950 | 0.5616 |
| 3. SegFormer-B0, random head | nvidia/mit-b0 pretrained encoder, randomly initialised decode head, seed 0 | 0.0405 | 0.0724 | 0.1321 |

## IoU per class

| Class | 1. All vegetation | 2. Position prior | 3. SegFormer-B0, random head |
|---|---|---|---|
| artificial_structures | 0.0000 | 0.0000 | 0.0219 |
| artificial_ground | 0.0000 | 0.0006 | 0.1258 |
| natural_ground | 0.0000 | 0.4535 | 0.0119 |
| obstacle | 0.0000 | 0.0000 | 0.0051 |
| vehicle | 0.0000 | 0.0000 | 0.0007 |
| vegetation | 0.4521 | 0.4881 | 0.1510 |
| human | 0.0000 | 0.0000 | 0.0006 |
| sky | 0.0000 | 0.1620 | 0.0070 |

Reading: the position prior shows that scene layout alone is worth about 0.14 mean IoU, so a trained model must clearly beat that. The random-head SegFormer scores below all-vegetation, as expected for an untrained head. Raw numbers, including per-scene scores, are in `baseline_*_val.json` in this folder.
