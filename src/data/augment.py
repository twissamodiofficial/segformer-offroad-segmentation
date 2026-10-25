"""Training augmentation (train split only). Val and test are never augmented.

Transforms take (image, mask) together. Scale, crop and flip hit both with the same random
numbers; colour jitter changes only the image. The tv_tensors.Image / tv_tensors.Mask wrappers
tell torchvision which is which.
"""

from torchvision import tv_tensors
from torchvision.transforms import v2

CROP_SIZE = 512
HALF_SIZE = (500, 1024)  # (height, width) of the stored images


def build_train_transform(ignore_index: int, crop_size: int = CROP_SIZE) -> v2.Compose:
    return v2.Compose(
        [
            v2.ScaleJitter(target_size=HALF_SIZE, scale_range=(0.5, 2.0)),
            # Fixed size so samples can be batched. Padding: image 0, mask ignored by the loss.
            v2.RandomCrop(
                crop_size,
                pad_if_needed=True,
                fill={tv_tensors.Image: 0, tv_tensors.Mask: ignore_index},
            ),
            v2.RandomHorizontalFlip(p=0.5),
            # Mild; test drives have different light and weather than train.
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        ]
    )
