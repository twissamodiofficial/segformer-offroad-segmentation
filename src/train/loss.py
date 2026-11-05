"""Training loss."""

import torch
import torch.nn.functional as F

from src.labels import IGNORE_INDEX


def segmentation_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Cross-entropy between logits (batch, classes, h, w) and masks (batch, H, W), int64.

    The model outputs logits at 1/4 size, so they are upsampled to the mask size first (the same
    way evaluate() does). Pixels labelled 255 contribute nothing to the loss.

    The average is taken by hand rather than with reduction="mean": a batch whose pixels are all
    255 would make "mean" divide 0 by 0 (NaN), and one NaN step ruins the weights for good. Here
    that batch gives a loss of 0 and no update.
    """
    upsampled = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
    total = F.cross_entropy(upsampled, masks, ignore_index=IGNORE_INDEX, reduction="sum")
    valid_pixels = (masks != IGNORE_INDEX).sum().clamp(min=1)
    return total / valid_pixels
