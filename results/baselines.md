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


# Fine-tuned SegFormer-B0 (validation split)

Same validation split as above (1,119 frames, 3 scenes, full-size masks). Model: `nvidia/mit-b0` encoder with a new 8-class decode head, fine-tuned on the train split for 14,000 steps (batch 8, AdamW, lr 6e-5 with the head at 10x, 1% linear warmup then linear decay, bf16, augmentation on). The best checkpoint by validation mean IoU is scored (evaluated every 1,000 steps). The test split was not used. Runs on 2026-11-05 (seed 0) and 2026-11-06 (seed 1); raw numbers, including per-scene scores, are in `train_<run>_val.json`.

| Run | Loss | Seed | Best step | Mean IoU | Mean Dice | Pixel accuracy |
|---|---|---|---|---|---|---|
| b0_main | cross-entropy | 0 | 14000 | 0.7195 | 0.8237 | 0.9134 |
| b0_main_s1 | cross-entropy | 1 | 13000 | 0.7111 | 0.8164 | 0.9132 |
| b0_dice | cross-entropy + Dice | 0 | 14000 | 0.7232 | 0.8275 | 0.9115 |
| b0_dice_s1 | cross-entropy + Dice | 1 | 13000 | 0.7213 | 0.8260 | 0.9108 |
| **mean of 2 seeds** | cross-entropy | | | 0.7153 | 0.8201 | 0.9133 |
| **mean of 2 seeds** | cross-entropy + Dice | | | 0.7223 | 0.8268 | 0.9112 |

## IoU per class

| Class | b0_main | b0_main_s1 | b0_dice | b0_dice_s1 |
|---|---|---|---|---|
| artificial_structures | 0.6425 | 0.6284 | 0.6523 | 0.6521 |
| artificial_ground | 0.8777 | 0.8816 | 0.8724 | 0.8739 |
| natural_ground | 0.7357 | 0.7346 | 0.7280 | 0.7258 |
| obstacle | 0.4603 | 0.4554 | 0.4754 | 0.4765 |
| vehicle | 0.7509 | 0.7365 | 0.7541 | 0.7471 |
| vegetation | 0.8594 | 0.8598 | 0.8565 | 0.8554 |
| human | 0.4544 | 0.4177 | 0.4723 | 0.4648 |
| sky | 0.9751 | 0.9751 | 0.9746 | 0.9748 |

Reading: with two seeds per setting, the Dice loss (weight 1.0) scores 0.007 higher mean IoU, and both Dice runs are above both cross-entropy runs. Seed alone moved cross-entropy by 0.0084 mean IoU and Dice by 0.0019. The gain is on the rare classes (human, obstacle, artificial_structures) in all four seed pairs; natural_ground, artificial_ground and vegetation score slightly lower with Dice. Pixel accuracy is unchanged. Two seeds are too few for a significance test.


# Fine-tuned SegFormer-B2 (validation split)

Same setup, split and checkpoint selection as the B0 runs above, with the larger `nvidia/mit-b2` encoder (27.4M parameters vs 3.7M for B0) and the cross-entropy + Dice loss. Single run, seed 0, run on 2026-11-06. The test split was not used. Raw numbers are in `train_b2_dice_val.json`.

| Run | Encoder | Loss | Seed | Best step | Mean IoU | Mean Dice | Pixel accuracy |
|---|---|---|---|---|---|---|---|
| b0_dice (for comparison) | B0 | cross-entropy + Dice | 0 | 14000 | 0.7232 | 0.8275 | 0.9115 |
| b2_dice | B2 | cross-entropy + Dice | 0 | 14000 | 0.7692 | 0.8620 | 0.9238 |

| Class | b0_dice | b2_dice |
|---|---|---|
| artificial_structures | 0.6523 | 0.6950 |
| artificial_ground | 0.8724 | 0.9041 |
| natural_ground | 0.7280 | 0.7628 |
| obstacle | 0.4754 | 0.5461 |
| vehicle | 0.7541 | 0.8114 |
| vegetation | 0.8565 | 0.8724 |
| human | 0.4723 | 0.5849 |
| sky | 0.9746 | 0.9773 |

Reading: B2 scores 0.046 higher mean IoU than B0 with the same loss, steps and seed, and every class improves, the rare ones most (human +0.113, obstacle +0.071). The gap is about five times the largest seed-to-seed difference measured for B0 (0.0084), but B2 has only one seed. Mean IoU was still rising at the last evaluations (0.7598 at step 12000, 0.7683 at 13000, 0.7692 at 14000) while the learning rate decayed to zero, so whether more steps would help is not yet known. Training took about 1h46m.


# SegFormer-B2: loss and training length (validation split)

Three B2 runs, same setup, split and best-checkpoint selection as the sections above, seed 0. They differ in one thing each from `b2_dice`: `b2_ce` uses plain cross-entropy (`dice_weight` 0), `b2_dice_long` trains 28,000 steps with evaluation every 2,000 (and so a 280-step warmup). The test split was not used. Raw numbers are in `train_<run>_val.json`.

| Run | Loss | Steps | Best step | Mean IoU | Mean Dice | Pixel accuracy | Wall time (from logs) |
|---|---|---|---|---|---|---|---|
| b2_ce | cross-entropy | 14000 | 13000 | 0.7609 | 0.8553 | 0.9270 | about 1h31 |
| b2_dice | cross-entropy + Dice | 14000 | 14000 | 0.7692 | 0.8620 | 0.9238 | about 1h46 |
| b2_dice_long | cross-entropy + Dice | 28000 | 22000 | 0.7755 | 0.8660 | 0.9287 | about 2h19 |

| Class | b2_ce | b2_dice | b2_dice_long |
|---|---|---|---|
| artificial_structures | 0.6858 | 0.6950 | 0.6955 |
| artificial_ground | 0.9066 | 0.9041 | 0.9074 |
| natural_ground | 0.7775 | 0.7628 | 0.7836 |
| obstacle | 0.5285 | 0.5461 | 0.5369 |
| vehicle | 0.7867 | 0.8114 | 0.8145 |
| vegetation | 0.8781 | 0.8724 | 0.8803 |
| human | 0.5472 | 0.5849 | 0.6087 |
| sky | 0.9771 | 0.9773 | 0.9768 |

Reading: with the larger encoder, adding the Dice term raises mean IoU by 0.0083 (human +0.038, vehicle +0.025, obstacle +0.018, natural_ground -0.015) and lowers pixel accuracy by 0.0032, the same pattern as for B0 (+0.007 over two seeds). Doubling the training to 28,000 steps adds 0.0063 mean IoU over `b2_dice`; validation mean IoU is flat at 0.770 to 0.775 from step 16,000 on. These B2 comparisons are single runs, and the seed-to-seed spread measured on B0 was 0.0019 (Dice) and 0.0084 (cross-entropy) mean IoU, so the step-count difference is within that range and the loss difference is at its upper end.


# Final test-split evaluation: b2_dice

The chosen model, SegFormer-B2 fine-tuned with cross-entropy + Dice for 14,000 steps (seed 0), was selected using validation scores only and scored on the test split once, on 2026-11-06 (best checkpoint = step 14,000, `scripts/eval_test.py`). The test split has 2,217 frames from 3 scenes. Raw numbers, including per-scene scores, are in `test_b2_dice.json`. No setting was changed after this result.

| Split | Mean IoU | Mean Dice | Pixel accuracy |
|---|---|---|---|
| validation (same checkpoint) | 0.7692 | 0.8620 | 0.9238 |
| **test** | **0.7567** | **0.8525** | **0.9120** |

| Class | Val IoU | Test IoU | Change | Test pixels |
|---|---|---|---|---|
| artificial_structures | 0.6950 | 0.6839 | -0.0111 | 146,856,310 |
| artificial_ground | 0.9041 | 0.8980 | -0.0061 | 762,213,566 |
| natural_ground | 0.7628 | 0.7654 | +0.0026 | 1,085,977,629 |
| obstacle | 0.5461 | 0.4661 | -0.0799 | 119,566,410 |
| vehicle | 0.8114 | 0.8043 | -0.0071 | 22,174,051 |
| vegetation | 0.8724 | 0.8744 | +0.0020 | 1,909,639,093 |
| human | 0.5849 | 0.6146 | +0.0297 | 577,690 |
| sky | 0.9773 | 0.9467 | -0.0306 | 434,428,279 |

| Test scene | Mean IoU | Pixel accuracy |
|---|---|---|
| 2022-11-11_aying | 0.7350 | 0.9203 |
| 2022-12-07_aying_hills | 0.7474 | 0.9169 |
| 2023-01-20_aying_mangfall_2 | 0.7554 | 0.9042 |

Reading: mean IoU is 0.0126 lower on test than on validation, as expected for a model and checkpoint selected on validation. The largest per-class drops are obstacle (-0.080) and sky (-0.031); human is +0.030 but has only 577,690 test pixels in total, so its IoU is not reliable. The three test scenes score between 0.735 and 0.755 mean IoU. The test scenes are dated November 2022 to January 2023 and the validation scenes August to October 2022; whether that seasonal difference explains the sky and obstacle drops has not been checked. Single seed.
