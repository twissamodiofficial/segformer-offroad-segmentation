"""Scoring a model on the validation or test split against the full-size masks."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.eval.metrics import SegmentationMetrics
from src.labels import NUM_CLASSES


def logits_to_labels(logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Upsample logits (batch, classes, h, w) to size=(height, width), then take the argmax.

    Returns int64 labels (batch, height, width). Upsampling the scores before the argmax gives
    smoother boundaries than enlarging the labels.
    """
    if logits.ndim != 4:
        raise ValueError(f"expected logits of shape (batch, classes, h, w), got {tuple(logits.shape)}")
    upsampled = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
    return upsampled.argmax(dim=1)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataset: Dataset,
    device: str = "cpu",
    batch_size: int = 4,
    num_workers: int = 0,
    num_classes: int = NUM_CLASSES,
) -> dict:
    """Score `model` on a dataset built with return_full_mask=True.

    The model maps images (batch, 3, h, w) to logits (batch, num_classes, h', w'). Returns
    {"overall": scores, "per_scene": {scene: scores}}, each from SegmentationMetrics.compute().
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    overall = SegmentationMetrics(num_classes)
    per_scene: dict[str, SegmentationMetrics] = {}

    for images, full_masks, scenes in loader:
        logits = model(images.to(device))
        # Scored against the full-size masks, so upsample to their size.
        preds = logits_to_labels(logits, size=tuple(full_masks.shape[-2:])).cpu()

        overall.update(preds, full_masks)
        # A batch can mix scenes, so update each scene's metrics with its own samples.
        for index, scene in enumerate(scenes):
            if scene not in per_scene:
                per_scene[scene] = SegmentationMetrics(num_classes)
            per_scene[scene].update(preds[index : index + 1], full_masks[index : index + 1])

    return {
        "overall": overall.compute(),
        "per_scene": {scene: metrics.compute() for scene, metrics in per_scene.items()},
    }
