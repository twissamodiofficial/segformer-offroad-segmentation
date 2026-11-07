"""Training loss: cross-entropy, optionally plus a soft Dice term."""

import torch
import torch.nn.functional as F

from src.labels import IGNORE_INDEX


def dice_loss(upsampled_logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Soft Dice loss averaged over the classes present in masks. Inputs are at mask resolution.

    Per class, Dice = 2 * overlap / (predicted + true), with softmax probabilities standing in for
    hard predictions so the loss is differentiable. Sums run over the whole batch rather than per
    image, which keeps rare classes from producing very noisy ratios; classes absent from the batch
    are skipped. Pixels labelled 255 are excluded.
    """
    valid = masks != IGNORE_INDEX
    probabilities = upsampled_logits.softmax(dim=1)
    num_classes = probabilities.shape[1]

    # one_hot rejects the index 255: park ignored pixels on class 0 and zero them out below.
    true_one_hot = F.one_hot(torch.where(valid, masks, 0), num_classes).permute(0, 3, 1, 2).float()
    valid = valid.unsqueeze(1)  # broadcasts over the class dimension
    probabilities, true_one_hot = probabilities * valid, true_one_hot * valid

    overlap = (probabilities * true_one_hot).sum(dim=(0, 2, 3))
    true_mass = true_one_hot.sum(dim=(0, 2, 3))
    predicted_mass = probabilities.sum(dim=(0, 2, 3))

    present = true_mass > 0
    if not present.any():
        # Nothing labelled: loss 0 with zero (not NaN) gradients.
        return upsampled_logits.sum() * 0.0
    dice = 2 * overlap[present] / (predicted_mass[present] + true_mass[present])
    return 1 - dice.mean()


def segmentation_loss(logits: torch.Tensor, masks: torch.Tensor, dice_weight: float = 0.0) -> torch.Tensor:
    """Cross-entropy plus dice_weight * Dice loss.

    logits (batch, classes, h, w) are upsampled to the size of masks (batch, H, W), as in evaluate().
    Pixels labelled 255 are ignored. The average is computed by hand so that a batch with no labelled
    pixels gives loss 0; reduction="mean" would divide 0 by 0 and produce NaN.
    """
    upsampled = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
    total = F.cross_entropy(upsampled, masks, ignore_index=IGNORE_INDEX, reduction="sum")
    valid_pixels = (masks != IGNORE_INDEX).sum().clamp(min=1)
    loss = total / valid_pixels
    if dice_weight > 0:
        loss = loss + dice_weight * dice_loss(upsampled, masks)
    return loss
