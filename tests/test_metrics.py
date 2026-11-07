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


def test_matches_torchmetrics_on_random_masks_with_ignored_pixels_and_an_absent_class():
    from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassJaccardIndex

    generator = torch.Generator().manual_seed(0)
    target = torch.randint(0, 4, (3, 40, 50), generator=generator)  # class 4 never occurs
    target[torch.rand(target.shape, generator=generator) < 0.1] = IGNORE_INDEX
    pred = torch.randint(0, 5, target.shape, generator=generator)

    ours = scores(pred, target, num_classes=5)
    shared = dict(num_classes=5, ignore_index=IGNORE_INDEX)
    assert ours["iou"].tolist() == pytest.approx(MulticlassJaccardIndex(average="none", **shared)(pred, target).tolist())
    assert ours["dice"].tolist() == pytest.approx(MulticlassF1Score(average="none", **shared)(pred, target).tolist())
    assert ours["pixel_accuracy"] == pytest.approx(MulticlassAccuracy(average="micro", **shared)(pred, target).item())


def test_all_background_trap():
    # 5 object pixels in 100: predicting "all background" looks great on pixel accuracy
    # and scores zero on the object class.
    target = torch.zeros(10, 10, dtype=torch.long)
    target[0, :5] = 1
    result = scores(torch.zeros(10, 10, dtype=torch.long), target)
    assert result["pixel_accuracy"] == pytest.approx(0.95)
    assert result["iou"].tolist() == pytest.approx([0.95, 0.0])
    assert result["mean_iou"] == pytest.approx(0.475)


def test_no_labelled_pixels_gives_nan_not_zero():
    result = scores(PRED, torch.full((4, 4), IGNORE_INDEX))
    assert torch.isnan(torch.tensor(result["pixel_accuracy"]))
    assert torch.isnan(torch.tensor(result["mean_iou"]))


def test_confusion_matrix_rows_are_true_classes_and_columns_are_predictions():
    metrics = SegmentationMetrics(2)
    metrics.update(PRED, TRUTH)
    # class 0: 10 right, 1 pixel called class 1; class 1: 4 right, 1 pixel called class 0 (the lesson's example)
    assert metrics.confusion_matrix().tolist() == [[10, 1], [1, 4]]


def test_ignored_pixels_are_not_in_the_confusion_matrix_and_iou_follows_from_it():
    target = TRUTH.clone()
    target[1, 1] = IGNORE_INDEX
    metrics = SegmentationMetrics(2)
    metrics.update(PRED, target)
    confusion = metrics.confusion_matrix()
    assert confusion.sum().item() == 15  # 16 pixels, one ignored
    true_positive, false_positive = confusion.diag(), confusion.sum(dim=0) - confusion.diag()
    false_negative = confusion.sum(dim=1) - confusion.diag()
    iou = true_positive / (true_positive + false_positive + false_negative)
    assert iou.tolist() == pytest.approx(metrics.compute()["iou"].tolist())
