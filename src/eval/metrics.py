"""IoU, Dice and pixel accuracy computed from one confusion matrix.

update() takes integer class ids (argmax already applied, at label resolution). Pixels whose target
equals ignore_index are excluded everywhere. Counts accumulate across calls, so compute() gives
dataset-level scores, not an average over images.
"""

import torch
from torchmetrics.classification import MulticlassConfusionMatrix

from src.labels import IGNORE_INDEX


def _divide_or_zero(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """numerator / denominator, 0 where the denominator is 0."""
    return torch.where(denominator > 0, numerator / denominator.clamp(min=1), torch.zeros_like(numerator))


class SegmentationMetrics:
    def __init__(self, num_classes: int, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        # Rows: true class, columns: predicted class. Every score is derived from this table.
        self._confusion = MulticlassConfusionMatrix(num_classes=num_classes, ignore_index=ignore_index)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """preds and target: integer tensors of the same shape, e.g. (batch, height, width)."""
        self._confusion.update(preds, target)

    def reset(self) -> None:
        self._confusion.reset()

    def confusion_matrix(self) -> torch.Tensor:
        """Pixel counts of shape (num_classes, num_classes): row = true class, column = predicted."""
        return self._confusion.compute()

    def compute(self) -> dict:
        confusion = self._confusion.compute()
        support = confusion.sum(dim=1)  # true pixels per class

        # float64: float32 is no longer exact beyond 16.7M, and a validation pass counts billions of pixels.
        counts = confusion.double()
        true_positive = counts.diag()
        false_positive = counts.sum(dim=0) - true_positive
        false_negative = support.double() - true_positive

        iou = _divide_or_zero(true_positive, true_positive + false_positive + false_negative)
        dice = _divide_or_zero(2 * true_positive, 2 * true_positive + false_positive + false_negative)
        # Dominated by the large classes; reported for reference, not for model selection.
        total_pixels = counts.sum()
        pixel_accuracy = (true_positive.sum() / total_pixels).item() if total_pixels > 0 else float("nan")

        # Classes absent from the ground truth are left out of the means. With no labelled pixels at
        # all the means and the pixel accuracy are NaN rather than 0.
        present = support > 0
        return {
            "iou": iou.float(),
            "dice": dice.float(),
            "support": support,
            "pixel_accuracy": pixel_accuracy,
            "mean_iou": iou[present].mean().item(),
            "mean_dice": dice[present].mean().item(),
        }
