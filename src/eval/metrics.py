"""Segmentation metrics (IoU, Dice, pixel accuracy) built on torchmetrics.

Inputs are integer class-id tensors, not scores: do the argmax (after upsampling the model's
scores to the label size) before calling `update`. Labels run from 0 to num_classes - 1; pixels
whose *target* equals `ignore_index` are left out of every number (we use 255 for category
"other").

Scores accumulate over `update` calls, so `compute` gives dataset-wide numbers from summed pixel
counts, not an average of per-image scores.
"""

import torch
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassJaccardIndex,
)

IGNORE_INDEX = 255


class SegmentationMetrics:
    def __init__(self, num_classes: int, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        shared = dict(num_classes=num_classes, ignore_index=ignore_index)
        # average="none" returns one score per class; we average ourselves so we control
        # which classes count towards the mean.
        self._iou = MulticlassJaccardIndex(average="none", **shared)
        # F1 over pixels is 2TP / (2TP + FP + FN), which is exactly the Dice score.
        self._dice = MulticlassF1Score(average="none", **shared)
        # Micro is the usual definition of pixel accuracy (all correct pixels / all pixels). It is
        # deliberately NOT the best metric: big classes dominate it, so "predict all background"
        # scores high. We report it only to show that trap; judge models by IoU and Dice.
        self._accuracy = MulticlassAccuracy(average="micro", **shared)
        # Rows are the true class, columns the predicted class.
        self._confusion = MulticlassConfusionMatrix(**shared)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """preds and target: integer tensors of the same shape, e.g. (batch, height, width)."""
        for metric in (self._iou, self._dice, self._accuracy, self._confusion):
            metric.update(preds, target)

    def reset(self) -> None:
        for metric in (self._iou, self._dice, self._accuracy, self._confusion):
            metric.reset()

    def compute(self) -> dict:
        iou = self._iou.compute()
        dice = self._dice.compute()
        # True pixels per class (ignored pixels excluded). Also useful to report next to rare classes.
        support = self._confusion.compute().sum(dim=1)
        # A class that never occurs in the ground truth has no meaningful score, so it is
        # left out of the means. If no class occurs at all, the means are NaN.
        present = support > 0
        return {
            "iou": iou,
            "dice": dice,
            "support": support,
            "pixel_accuracy": self._accuracy.compute().item(),
            "mean_iou": iou[present].mean().item(),
            "mean_dice": dice[present].mean().item(),
        }
