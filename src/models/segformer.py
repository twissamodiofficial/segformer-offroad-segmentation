"""SegFormer from Hugging Face, wrapped so it maps images to a plain logits tensor."""

import torch
from transformers import SegformerForSemanticSegmentation

from src.labels import CLASS_NAMES


class SegformerLogits(torch.nn.Module):
    def __init__(self, checkpoint: str = "nvidia/mit-b0"):
        super().__init__()
        # `checkpoint` holds only the pretrained encoder (ImageNet). The decode head is created
        # fresh with one output per class, so it starts random and has to be trained. The names
        # replace the checkpoint's 1000 ImageNet names in the saved config.
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            checkpoint,
            num_labels=len(CLASS_NAMES),
            id2label=dict(enumerate(CLASS_NAMES)),
            label2id={name: index for index, name in enumerate(CLASS_NAMES)},
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # The HF model returns an object; .logits is (batch, num_classes, height/4, width/4).
        return self.model(pixel_values=images).logits
