"""SegFormer from Hugging Face, wrapped so it maps images to a plain logits tensor."""

import torch
from transformers import SegformerForSemanticSegmentation

from src.labels import CLASS_NAMES


class SegformerLogits(torch.nn.Module):
    def __init__(self, checkpoint: str = "nvidia/mit-b0"):
        super().__init__()
        # The checkpoint provides the pretrained encoder only; the decode head is new, with one
        # output per class. The class names replace the ImageNet labels in the saved config.
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            checkpoint,
            num_labels=len(CLASS_NAMES),
            id2label=dict(enumerate(CLASS_NAMES)),
            label2id={name: index for index, name in enumerate(CLASS_NAMES)},
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # .logits: (batch, num_classes, height / 4, width / 4)
        return self.model(pixel_values=images).logits
