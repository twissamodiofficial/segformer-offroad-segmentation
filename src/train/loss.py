"""Training loss: cross-entropy, optionally plus a soft Dice term."""

import torch
import torch.nn.functional as F

from src.labels import IGNORE_INDEX


def dice_loss(upsampled_logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """1 - mean Dice over the classes that occur in `masks`. Inputs are already at mask size.

    Soft Dice: the model's probabilities stand in for 0/1 predictions, so the score is
    differentiable. For one class, Dice = 2 * overlap / (predicted mass + true mass), where
    overlap = sum of probability over the pixels that truly are that class.

    Sums run over the whole batch and all pixels at once, not per image: a frame where a class
    covers 5 pixels would give a wildly noisy ratio. Classes absent from the batch's ground truth
    are left out of the mean (their Dice is 0/0), the same convention as our mean IoU. Pixels
    labelled 255 are removed from every sum.
    """
    valid = masks != IGNORE_INDEX  # (batch, h, w)
    probabilities = upsampled_logits.softmax(dim=1)  # (batch, classes, h, w), each pixel sums to 1
    num_classes = probabilities.shape[1]

    # one_hot cannot take the index 255, so ignored pixels are parked on class 0 and zeroed below.
    true_one_hot = F.one_hot(torch.where(valid, masks, 0), num_classes).permute(0, 3, 1, 2).float()
    valid = valid.unsqueeze(1)  # (batch, 1, h, w): broadcasts over the class dimension
    probabilities, true_one_hot = probabilities * valid, true_one_hot * valid

    overlap = (probabilities * true_one_hot).sum(dim=(0, 2, 3))  # one number per class
    true_mass = true_one_hot.sum(dim=(0, 2, 3))
    predicted_mass = probabilities.sum(dim=(0, 2, 3))

    present = true_mass > 0
    if not present.any():
        # Nothing labelled in this batch: loss 0 and zero (not NaN) gradients, like the CE term.
        return upsampled_logits.sum() * 0.0
    dice = 2 * overlap[present] / (predicted_mass[present] + true_mass[present])
    return 1 - dice.mean()


def segmentation_loss(logits: torch.Tensor, masks: torch.Tensor, dice_weight: float = 0.0) -> torch.Tensor:
    """Cross-entropy (+ dice_weight * Dice loss) between logits (batch, classes, h, w) and masks (batch, H, W), int64.

    The model outputs logits at 1/4 size, so they are upsampled to the mask size first (the same
    way evaluate() does). Pixels labelled 255 contribute nothing to the loss.

    The average is taken by hand rather than with reduction="mean": a batch whose pixels are all
    255 would make "mean" divide 0 by 0 (NaN), and one NaN step ruins the weights for good. Here
    that batch gives a loss of 0 and no update.

    dice_weight=0 is plain cross-entropy. Cross-entropy sums per-pixel errors, so big classes
    dominate; the Dice term scores each class as a ratio, so a rare class counts as much as sky.
    """
    upsampled = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
    total = F.cross_entropy(upsampled, masks, ignore_index=IGNORE_INDEX, reduction="sum")
    valid_pixels = (masks != IGNORE_INDEX).sum().clamp(min=1)
    loss = total / valid_pixels
    if dice_weight > 0:
        loss = loss + dice_weight * dice_loss(upsampled, masks)
    return loss
