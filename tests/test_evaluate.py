import pytest
import torch

from src.eval.evaluate import logits_to_labels


def test_output_has_the_requested_size_and_is_int64():
    logits = torch.randn(2, 8, 125, 256)
    labels = logits_to_labels(logits, size=(1000, 2048))
    assert labels.shape == (2, 1000, 2048)
    assert labels.dtype == torch.long


def test_picks_the_class_with_the_highest_score():
    logits = torch.zeros(1, 3, 2, 2)
    logits[0, 2] = 5.0  # class 2 wins everywhere
    assert (logits_to_labels(logits, size=(6, 8)) == 2).all()


def test_height_comes_before_width():
    # Left half of the small grid is class 0, right half is class 1; a 1x4 grid -> 2x8.
    logits = torch.zeros(1, 2, 1, 4)
    logits[0, 0, :, :2] = 5.0
    logits[0, 1, :, 2:] = 5.0
    labels = logits_to_labels(logits, size=(2, 8))
    assert labels.shape == (1, 2, 8)
    assert labels[0, 0].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_rejects_logits_without_a_batch_dimension():
    with pytest.raises(ValueError):
        logits_to_labels(torch.zeros(8, 125, 256), size=(1000, 2048))


# ---- evaluate(): small fake data so the tests do not need the real dataset ----
from torch.utils.data import Dataset

from src.eval.evaluate import evaluate

IGNORE = 255


class FakeDataset(Dataset):
    """Items like the real full-mask dataset: (image, full_mask, scene).

    The image is 2x smaller than the mask and its first channel holds the class ids, so a
    model can "see" the answer. `scene_classes` gives each scene's class.
    """

    def __init__(self, scene_classes):
        self.items = []
        for scene, cls in scene_classes.items():
            small = torch.full((8, 16), cls, dtype=torch.long)
            small[:, :2] = IGNORE  # a strip of ignored pixels
            image = torch.zeros(3, 8, 16)
            image[0] = small.float()
            full = small.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
            self.items.append((image, full, scene))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class ReadsTheAnswer(torch.nn.Module):
    """A perfect model: reads class ids from image channel 0 and outputs matching logits."""

    def forward(self, images):
        labels = images[:, 0].long().clamp(max=2)  # 255 -> 2; those pixels are ignored anyway
        return torch.nn.functional.one_hot(labels, 3).permute(0, 3, 1, 2).float()


class AlwaysClassOne(torch.nn.Module):
    def forward(self, images):
        logits = torch.zeros(images.shape[0], 3, *images.shape[-2:])
        logits[:, 1] = 1.0
        return logits


def test_perfect_model_scores_one_everywhere():
    result = evaluate(ReadsTheAnswer(), FakeDataset({"a": 1, "b": 2}), num_classes=3)
    assert result["overall"]["mean_iou"] == pytest.approx(1.0)
    for scores in result["per_scene"].values():
        assert scores["mean_iou"] == pytest.approx(1.0)


def test_per_scene_scores_are_kept_apart():
    # Class-one-everywhere is right for scene a and wrong for scene b.
    result = evaluate(AlwaysClassOne(), FakeDataset({"a": 1, "b": 2}), num_classes=3, batch_size=2)
    assert result["per_scene"]["a"]["mean_iou"] == pytest.approx(1.0)
    assert result["per_scene"]["b"]["mean_iou"] == pytest.approx(0.0)
    # Overall: class 1 has IoU 0.5 (right on a, wrongly predicted on b), class 2 has 0.
    assert result["overall"]["mean_iou"] == pytest.approx(0.25)
