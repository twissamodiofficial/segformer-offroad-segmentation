"""PyTorch Dataset for the processed GOOSE frames."""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors

from src.data.augment import build_train_transform
from src.labels import IGNORE_INDEX, NUM_CLASSES

# Pretrained SegFormer expects ImageNet-normalised input.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Shaped (3, 1, 1) to broadcast over (3, height, width).
_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)

# Saved category id -> training label; unfilled entries stay 255 (ignored).
_REMAP_TABLE = np.full(256, IGNORE_INDEX, dtype=np.uint8)
_REMAP_TABLE[1 : NUM_CLASSES + 1] = np.arange(NUM_CLASSES, dtype=np.uint8)  # ids 1..8 -> labels 0..7


def remap_categories(mask: np.ndarray) -> np.ndarray:
    """Saved category ids (0 = other, 1..NUM_CLASSES) -> training labels (255 = ignore, 0..NUM_CLASSES-1)."""
    # A larger id would silently map to "ignore".
    if mask.max() > NUM_CLASSES:
        raise ValueError(f"mask contains a category id above {NUM_CLASSES}: {mask.max()}")
    return _REMAP_TABLE[mask]


class GooseSegmentationDataset(Dataset):
    def __init__(
        self,
        split: str,
        manifest_path="data/manifest.csv",
        processed_root="data/processed/half",
        return_full_mask=False,
        full_mask_root="data/processed/labels_cat",
        augment=True,
    ):
        """Keep this split's manifest rows; images are loaded lazily in __getitem__.

        return_full_mask=False (training): items are (image, mask).
        return_full_mask=True (val/test scoring): items are (image, full-size mask, scene).
        augment: random scale/crop/flip/colour jitter, applied only to the train split.
        """
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val' or 'test', got {split!r}")

        with open(manifest_path) as handle:
            self.rows = [row for row in csv.DictReader(handle) if row["split"] == split]

        self.processed_root = Path(processed_root)
        self.return_full_mask = return_full_mask
        self.full_mask_root = Path(full_mask_root)
        # Only the train split is augmented.
        self.transform = build_train_transform(IGNORE_INDEX) if augment and split == "train" else None

    @staticmethod
    def _load_mask(path: Path) -> torch.Tensor:
        """Read a saved mask, remap to training labels, return int64 (height, width)."""
        with Image.open(path) as mask_file:
            mask = remap_categories(np.array(mask_file))
        return torch.from_numpy(mask).long()

    def __len__(self) -> int:
        return len(self.rows)

    def half_mask(self, index: int) -> torch.Tensor:
        """Just the half-size training mask (no image, no augmentation), int64 (500, 1024)."""
        row = self.rows[index]
        return self._load_mask(self.processed_root / "masks" / row["scene"] / Path(row["label_path"]).name)

    def __getitem__(self, index: int):
        """(image, mask), or (image, full_mask, scene) if return_full_mask.

        image: float32 (3, 500, 1024), normalised. mask: int64 (500, 1024), labels 0..7 and 255.
        With augmentation (train) both are (512, 512) random crops instead.
        full_mask: int64 (1000, 2048); the model's output is upsampled to this size for scoring.
        """
        row = self.rows[index]

        # Same naming as scripts/resize_data.py: images became .jpg, masks kept the label name.
        image_path = self.processed_root / "images" / row["scene"] / f"{Path(row['image_path']).stem}.jpg"
        label_name = Path(row["label_path"]).name

        with Image.open(image_path) as image_file:
            image = np.array(image_file.convert("RGB"))

        image = torch.from_numpy(image).permute(2, 0, 1)

        if self.return_full_mask:
            full_mask = self._load_mask(self.full_mask_root / row["scene"] / label_name)
            return self._normalise(image), full_mask, row["scene"]

        mask = self._load_mask(self.processed_root / "masks" / row["scene"] / label_name)
        if self.transform is not None:
            # The tv_tensors wrappers tell torchvision which transforms apply to the image and which to the mask.
            image, mask = self.transform(tv_tensors.Image(image), tv_tensors.Mask(mask))
            image, mask = image.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor)
        return self._normalise(image), mask

    @staticmethod
    def _normalise(image: torch.Tensor) -> torch.Tensor:
        """uint8 (3, height, width) -> float32 scaled to 0..1, then ImageNet mean/std."""
        return (image.float() / 255.0 - _MEAN) / _STD


def main():
    loader = DataLoader(GooseSegmentationDataset("train"), batch_size=4, shuffle=True, num_workers=2)
    images, masks = next(iter(loader))
    print(images.shape, images.dtype, masks.shape, masks.dtype)


if __name__ == "__main__":
    main()
