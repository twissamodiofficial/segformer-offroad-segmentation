# Error analysis: b2_dice, validation split

Model: SegFormer-B2 fine-tuned with cross-entropy + Dice for 14,000 steps (seed 0), the checkpoint chosen on validation and later scored once on test (`baselines.md`). Everything below uses the **validation** split only (1,119 frames, 3 scenes); no test predictions were examined.

Produced with:

```
python -m scripts.confusion_matrix --checkpoint checkpoints/b2_dice/best.pt --model b2
python -m scripts.visualize --checkpoint checkpoints/b2_dice/best.pt --model b2 --worst 12
python -m scripts.visualize --checkpoint checkpoints/b2_dice/best.pt --model b2 --worst 8 --by missed_class --class obstacle
```

Files: `confusion_b2_dice_val.json` (overall and per-scene pixel counts), `confusion_b2_dice_val.npz` (one 8x8 table per frame), the two `confusion_*.png` heatmaps, and `figures/b2_dice_val_worst*.png`. The pass reproduces the recorded validation mean IoU (0.7692).

## Measured

2,259,567,435 labelled pixels, of which 7.62% (172.2M) are wrong.

| Class | Recall | Precision | IoU |
|---|---|---|---|
| artificial_structures | 0.773 | 0.873 | 0.695 |
| artificial_ground | 0.947 | 0.953 | 0.904 |
| natural_ground | 0.837 | 0.895 | 0.763 |
| obstacle | 0.686 | 0.728 | 0.546 |
| vehicle | 0.889 | 0.903 | 0.811 |
| vegetation | 0.952 | 0.913 | 0.872 |
| human | 0.768 | 0.711 | 0.585 |
| sky | 0.986 | 0.991 | 0.977 |

**Where the wrong pixels are.** Confusions between the ground classes and vegetation account for 132.8M of the 172.2M wrong pixels (77.1%): natural_ground to vegetation 77.4M, vegetation to natural_ground 40.5M, artificial_ground to natural_ground 8.5M, natural_ground to artificial_ground 6.5M. Natural_ground and vegetation alone are 117.8M (68.4%).

**Where the weak classes go** (share of the class's pixels):

| True class | Found | Predicted as |
|---|---|---|
| obstacle | 68.6% | vegetation 16.6%, natural_ground 5.8%, artificial_structures 3.8%, sky 3.0% |
| artificial_structures | 77.3% | vegetation 10.0%, obstacle 8.3% |
| human | 76.8% | obstacle 6.8%, vehicle 6.7%, vegetation 5.5% |

Human has 0.47M pixels in the whole validation split (0.05M in the smallest scene), so its rows are noisy. Both obstacle and human have precision close to 0.7, so they are over-predicted as well as missed.

**By scene.**

| Scene | Pixel accuracy | Mean IoU | Largest confusions (share of true class) |
|---|---|---|---|
| 2022-08-18 putzbrunn | 0.9352 | 0.7402 | structures to vegetation 17.4%, obstacle to vegetation 11.1% |
| 2022-08-30 siegertsbrunn | 0.9103 | 0.7214 | obstacle to vegetation 25.0%, natural_ground to vegetation 18.9% |
| 2022-10-14 hohenbrunn | 0.9365 | 0.8049 | obstacle to vegetation 12.9%, natural_ground to vegetation 11.1% |

The same confusions appear in all three scenes; Siegertsbrunn has the most wrong pixels (95.2M, against 43.2M and 33.8M).

## Observed in the figures (qualitative, 20 frames)

These are readings of two figures, not measurements.

**Worst 12 frames by error rate** (pixel accuracy 57.6% to 73.8%):
- 9 of the 12 are Siegertsbrunn, 2 Putzbrunn, 1 Hohenbrunn.
- The errors are large areas of the wrong ground type (asphalt or gravel areas and tracks labelled artificial_ground or natural_ground and predicted as the other) and open fields predicted as the wrong class. Sky stays near-perfect.
- Several of these frames appear to be taken at dusk or in low light. Whether that causes the errors was not tested.
- In frame 140 the ground truth marks a large tree area as artificial_structures while the model predicts vegetation; the photo shows a tree, so this looks like a label problem.

**Eight frames with the most missed obstacle pixels:**
- Most are Hohenbrunn forest-path frames where a large patch of dense bushes beside the path (10-13% of the frame) is labelled obstacle and predicted as vegetation. Other cases are a fence, a heap of leaves, and a fence/wall where obstacle and artificial_structures are swapped.
- The missed areas are large patches, not thin objects, which does not support the earlier idea that obstacle misses come from thin structures lost at half resolution.
- Frame 547 is heavily overexposed with a large unlabelled area.
- In frame 787 the two cyclists (human) are found.

## Limits

- Neighbouring frames are near-duplicates (frames 785 to 787 and 796 show the same stretch of path), so the 8 "most missed" frames are about 3 situations, and 1,119 frames from 3 scenes carry less independent information than the count suggests.
- Single seed. The label observations above come from a handful of frames and were not checked against the dataset's annotation guidelines.
