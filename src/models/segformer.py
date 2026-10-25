"""SegFormer from Hugging Face, wrapped so it maps images to a plain logits tensor."""

import torch
from transformers import SegformerForSemanticSegmentation


class SegformerLogits(torch.nn.Module):
    def __init__(self, checkpoint: str = "nvidia/mit-b0", num_classes: int = 8):
        super().__init__()
        # `checkpoint` holds only the pretrained encoder (ImageNet). The decode head is created
        # fresh with `num_classes` outputs, so it starts random and has to be trained.
        self.model = SegformerForSemanticSegmentation.from_pretrained(checkpoint, num_labels=num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # The HF model returns an object; .logits is (batch, num_classes, height/4, width/4).
        return self.model(pixel_values=images).logits
