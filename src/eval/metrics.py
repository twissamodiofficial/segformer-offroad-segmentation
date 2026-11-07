"""Segmentation metrics (IoU, Dice, pixel accuracy), all derived from one confusion matrix.

Inputs are integer class-id tensors, not scores: do the argmax (after upsampling the model's
scores to the label size) before calling `update`. Labels run from 0 to num_classes - 1; pixels
whose *target* equals `ignore_index` are left out of every number (we use 255 for category
"other").

Scores accumulate over `update` calls, so `compute` gives dataset-wide numbers from summed pixel
counts, not an average of per-image scores.
"""

import torch
from torchmetrics.classification import MulticlassConfusionMatrix

from src.labels import IGNORE_INDEX


def _divide_or_zero(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """numerator / denominator, with 0 where the denominator is 0 (class never true nor predicted)."""
    return torch.where(denominator > 0, numerator / denominator.clamp(min=1), torch.zeros_like(numerator))


class SegmentationMetrics:
    def __init__(self, num_classes: int, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        # Rows are the true class, columns the predicted class. This one table is all we keep: every
        # score below is arithmetic on it, so each pixel is only looked at once, in `update`.
        self._confusion = MulticlassConfusionMatrix(num_classes=num_classes, ignore_index=ignore_index)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """preds and target: integer tensors of the same shape, e.g. (batch, height, width)."""
        self._confusion.update(preds, target)

    def reset(self) -> None:
        self._confusion.reset()

    def confusion_matrix(self) -> torch.Tensor:
        """Pixel counts, shape (num_classes, num_classes): row = true class, column = predicted class.

        The same table every score in compute() is derived from. Ignored pixels are not in it.
        """
        return self._confusion.compute()

    def compute(self) -> dict:
        confusion = self._confusion.compute()
        # True pixels per class (ignored pixels excluded). Also useful to report next to rare classes.
        support = confusion.sum(dim=1)

        # float64: a full val pass counts billions of pixels, and float32 stops being exact at 16.7 million.
        counts = confusion.double()
        true_positive = counts.diag()
        false_positive = counts.sum(dim=0) - true_positive  # predicted this class, truth was another
        false_negative = support.double() - true_positive  # truth was this class, predicted another

        iou = _divide_or_zero(true_positive, true_positive + false_positive + false_negative)
        # Dice over pixels is 2TP / (2TP + FP + FN), the same as the F1 score.
        dice = _divide_or_zero(2 * true_positive, 2 * true_positive + false_positive + false_negative)
        # Micro pixel accuracy: all correct pixels / all pixels. Deliberately NOT the best metric: big
        # classes dominate it, so "predict all background" scores high. We report it only to show
        # that trap; judge models by IoU and Dice.
        total_pixels = counts.sum()
        pixel_accuracy = (true_positive.sum() / total_pixels).item() if total_pixels > 0 else float("nan")

        # A class that never occurs in the ground truth has no meaningful score, so it is
        # left out of the means. If no class occurs at all (no labelled pixel), the means and the
        # pixel accuracy are NaN: "nothing to score", not 0.0 ("everything wrong").
        present = support > 0
        return {
            "iou": iou.float(),
            "dice": dice.float(),
            "support": support,
            "pixel_accuracy": pixel_accuracy,
            "mean_iou": iou[present].mean().item(),
            "mean_dice": dice[present].mean().item(),
        }
