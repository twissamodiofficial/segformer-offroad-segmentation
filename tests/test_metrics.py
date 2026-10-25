"""Check the metric wiring on tiny masks whose answers can be worked out on paper."""

import pytest
import torch

from src.eval.metrics import IGNORE_INDEX, SegmentationMetrics

# The 4x4 example from the lesson. For class 1: TP=4, FP=1, FN=1. For class 0: TP=10, FP=1, FN=1.
TRUTH = torch.tensor([[1, 1, 0, 0],
                      [1, 1, 0, 0],
                      [1, 0, 0, 0],
                      [0, 0, 0, 0]])
PRED = torch.tensor([[1, 1, 1, 0],
                     [1, 0, 0, 0],
                     [1, 0, 0, 0],
                     [0, 0, 0, 0]])


def scores(pred, target, num_classes=2):
    metrics = SegmentationMetrics(num_classes)
    metrics.update(pred, target)
    return metrics.compute()


def test_hand_computed_example():
    result = scores(PRED, TRUTH)
    assert result["iou"].tolist() == pytest.approx([10 / 12, 4 / 6])
    assert result["dice"].tolist() == pytest.approx([20 / 22, 8 / 10])
    assert result["pixel_accuracy"] == pytest.approx(14 / 16)
    assert result["mean_iou"] == pytest.approx(0.75)
    assert result["mean_dice"] == pytest.approx((20 / 22 + 8 / 10) / 2)
    assert result["support"].tolist() == [11, 5]


def test_perfect_prediction():
    result = scores(TRUTH, TRUTH)
    assert result["iou"].tolist() == pytest.approx([1.0, 1.0])
    assert result["pixel_accuracy"] == pytest.approx(1.0)


def test_no_overlap():
    result = scores(torch.zeros(4, 4, dtype=torch.long), torch.ones(4, 4, dtype=torch.long))
    assert result["iou"].tolist() == pytest.approx([0.0, 0.0])
    assert result["pixel_accuracy"] == pytest.approx(0.0)


def test_ignored_target_pixels_are_excluded():
    # Mark the pixel the model got wrong for class 1 as ignored: it must vanish from every count.
    target = TRUTH.clone()
    target[1, 1] = IGNORE_INDEX
    result = scores(PRED, target)
    assert result["iou"].tolist() == pytest.approx([10 / 11, 4 / 5])
    assert result["pixel_accuracy"] == pytest.approx(14 / 15)
    assert result["support"].tolist() == [11, 4]


def test_class_absent_from_ground_truth_is_left_out_of_the_mean():
    result = scores(PRED, TRUTH, num_classes=3)
    assert result["support"].tolist() == [11, 5, 0]
    assert result["mean_iou"] == pytest.approx(0.75)


def test_scores_accumulate_over_batches():
    # Two batches (top half, bottom half) must give the same answer as the whole image at once.
    metrics = SegmentationMetrics(2)
    metrics.update(PRED[:2].unsqueeze(0), TRUTH[:2].unsqueeze(0))
    metrics.update(PRED[2:].unsqueeze(0), TRUTH[2:].unsqueeze(0))
    result = metrics.compute()
    assert result["iou"].tolist() == pytest.approx([10 / 12, 4 / 6])
    assert result["pixel_accuracy"] == pytest.approx(14 / 16)


def test_reset_clears_the_counts():
    metrics = SegmentationMetrics(2)
    metrics.update(PRED, TRUTH)
    metrics.reset()
    metrics.update(TRUTH, TRUTH)
    assert metrics.compute()["mean_iou"] == pytest.approx(1.0)


def test_all_background_trap():
    # 5 object pixels in 100: predicting "all background" looks great on pixel accuracy
    # and scores zero on the object class.
    target = torch.zeros(10, 10, dtype=torch.long)
    target[0, :5] = 1
    result = scores(torch.zeros(10, 10, dtype=torch.long), target)
    assert result["pixel_accuracy"] == pytest.approx(0.95)
    assert result["iou"].tolist() == pytest.approx([0.95, 0.0])
    assert result["mean_iou"] == pytest.approx(0.475)
