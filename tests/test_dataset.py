"""Tests for src/data/dataset.py."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.dataset import IGNORE_INDEX, GooseSegmentationDataset, remap_categories


def test_remap_categories_values():
    mask = np.array([[0, 1, 2], [3, 8, 0]], dtype=np.uint8)
    expected = np.array([[255, 0, 1], [2, 7, 255]], dtype=np.uint8)
    result = remap_categories(mask)
    assert result.dtype == np.uint8
    assert result.tolist() == expected.tolist()


def test_remap_categories_keeps_shape():
    mask = np.zeros((5, 7), dtype=np.uint8)
    assert remap_categories(mask).shape == (5, 7)


def test_remap_does_not_change_its_input():
    mask = np.array([[0, 1]], dtype=np.uint8)
    remap_categories(mask)
    assert mask.tolist() == [[0, 1]]


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        GooseSegmentationDataset("training")


needs_data = pytest.mark.skipif(
    not Path("data/processed/half/images").exists(), reason="processed data not present"
)


@needs_data
def test_dataset_lengths_match_the_manifest():
    # Frame counts per split from results/data_facts.md.
    assert len(GooseSegmentationDataset("train")) == 5471
    assert len(GooseSegmentationDataset("val")) == 1119
    assert len(GooseSegmentationDataset("test")) == 2217


@needs_data
def test_full_mask_option_returns_full_size_mask_and_scene():
    dataset = GooseSegmentationDataset("val", return_full_mask=True)
    image, full_mask, scene = dataset[0]
    assert image.shape == (3, 500, 1024)  # the model input stays half size
    assert full_mask.shape == (1000, 2048) and full_mask.dtype == torch.long
    assert set(full_mask.unique().tolist()) <= set(range(8)) | {IGNORE_INDEX}
    assert scene == dataset.rows[0]["scene"]


@needs_data
def test_full_mask_agrees_with_half_mask_when_stretched():
    # Only boundary pixels should differ after stretching the half mask back up.
    _, half_mask = GooseSegmentationDataset("val")[5]
    _, full_mask, _ = GooseSegmentationDataset("val", return_full_mask=True)[5]
    stretched = half_mask.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
    assert (stretched == full_mask).float().mean() > 0.98


@needs_data
def test_train_augmentation_gives_fixed_size_crops_with_valid_labels():
    for index in range(5):
        image, mask = GooseSegmentationDataset("train")[index]
        assert image.shape == (3, 512, 512) and image.dtype == torch.float32
        assert mask.shape == (512, 512) and mask.dtype == torch.long
        assert set(mask.unique().tolist()) <= set(range(8)) | {IGNORE_INDEX}


@needs_data
def test_augment_false_keeps_the_full_half_size_frame():
    image, mask = GooseSegmentationDataset("train", augment=False)[0]
    assert image.shape == (3, 500, 1024) and mask.shape == (500, 1024)


@needs_data
def test_val_is_never_augmented():
    dataset = GooseSegmentationDataset("val", augment=True)
    first, second = dataset[0], dataset[0]
    assert first[0].shape == (3, 500, 1024)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])


@needs_data
def test_sample_shapes_dtypes_and_values():
    image, mask = GooseSegmentationDataset("val")[0]
    assert image.shape == (3, 500, 1024) and image.dtype == torch.float32
    assert mask.shape == (500, 1024) and mask.dtype == torch.long
    assert set(mask.unique().tolist()) <= set(range(8)) | {IGNORE_INDEX}
    # Normalised, so not still in 0..255.
    assert image.abs().max() < 10
    assert -3 < image.mean() < 3
