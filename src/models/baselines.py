"""Models that need no training. Any real model has to beat these."""

import torch


class ConstantClass(torch.nn.Module):
    """Predicts one fixed class for every pixel, whatever the image shows."""

    def __init__(self, class_index: int, num_classes: int = 8):
        super().__init__()
        self.class_index = class_index
        self.num_classes = num_classes

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # A 1x1 "score map" is enough: evaluate() upsamples it to the full mask size.
        logits = torch.zeros(images.shape[0], self.num_classes, 1, 1, device=images.device)
        logits[:, self.class_index] = 1.0
        return logits


class PositionPrior(torch.nn.Module):
    """Predicts, at each pixel position, the class that was most common there in the masks.

    Ignores the image completely. Fit it on the training split only.
    """

    def __init__(self, frequency: torch.Tensor):
        super().__init__()
        # (num_classes, height, width): how often each class appeared at each position.
        # A buffer moves with the model to the GPU but is not a learnable parameter.
        self.register_buffer("frequency", frequency)

    @classmethod
    def fit(cls, masks, num_classes: int = 8, size: tuple[int, int] = (500, 1024)):
        """`masks`: an iterable of int64 label masks of shape `size`; 255 pixels are skipped."""
        counts = torch.zeros(num_classes, *size)
        total = 0
        for mask in masks:
            for class_index in range(num_classes):
                counts[class_index] += mask == class_index
            total += 1
        return cls(counts / total)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Same table for every image in the batch. evaluate() upsamples it to the mask size.
        return self.frequency.unsqueeze(0).expand(images.shape[0], -1, -1, -1)
