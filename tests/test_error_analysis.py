import numpy as np
import pytest

from src.eval.error_analysis import row_normalised, top_confusions

# The 3-class example from the explanation: rows = true class, columns = predicted class.
NAMES = ("sky", "ground", "obstacle")
CONFUSION = np.array([[95, 5, 0],
                      [2, 90, 8],
                      [0, 6, 4]])


def test_each_row_sums_to_one_and_the_diagonal_is_the_share_found():
    shares = row_normalised(CONFUSION)
    assert shares.sum(axis=1).tolist() == pytest.approx([1, 1, 1])
    assert shares[2].tolist() == pytest.approx([0.0, 0.6, 0.4])  # 60% of obstacle pixels called ground
    assert np.diag(shares).tolist() == pytest.approx([0.95, 0.90, 0.40])


def test_a_class_with_no_true_pixels_gets_a_zero_row_not_nan():
    shares = row_normalised(np.array([[5, 1], [0, 0]]))
    assert shares[1].tolist() == [0.0, 0.0]
    assert not np.isnan(shares).any()


def test_top_confusions_by_share_finds_the_rare_class_problem():
    first = top_confusions(CONFUSION, NAMES, k=1, by="share")[0]
    assert first[:2] == ("obstacle", "ground") and first[2] == pytest.approx(0.6) and first[3] == 6


def test_top_confusions_by_count_ranks_by_pixels():
    first = top_confusions(CONFUSION, NAMES, k=1, by="count")[0]
    assert first[:2] == ("ground", "obstacle") and first[3] == 8  # 8 pixels, though only 8% of ground


def test_diagonal_is_never_listed_as_a_mistake():
    assert all(true != predicted for true, predicted, _, _ in top_confusions(CONFUSION, NAMES, k=10))


def test_unknown_ranking_is_rejected():
    with pytest.raises(ValueError):
        top_confusions(CONFUSION, NAMES, by="size")


# --- per-frame tables and ranking -----------------------------------------------------------------

import torch  # noqa: E402

from src.eval.error_analysis import frame_confusion, rank_frames  # noqa: E402
from src.eval.metrics import SegmentationMetrics  # noqa: E402
from src.labels import IGNORE_INDEX  # noqa: E402

TRUTH = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
PRED = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])


def test_frame_confusion_matches_the_metrics_module():
    expected = SegmentationMetrics(2)
    expected.update(PRED, TRUTH)
    assert frame_confusion(PRED, TRUTH, 2).tolist() == expected.confusion_matrix().tolist() == [[10, 1], [1, 4]]


def test_frame_confusion_leaves_out_unlabelled_pixels():
    target = TRUTH.clone()
    target[0, 2] = IGNORE_INDEX  # the pixel the model got wrong for class 0
    table = frame_confusion(PRED, target, 2)
    assert table.sum() == 15 and table.tolist() == [[10, 0], [1, 4]]


def test_pixel_lands_in_cell_true_times_classes_plus_predicted():
    table = frame_confusion(torch.tensor([[5]]), torch.tensor([[3]]), 8)
    assert table[3, 5] == 1 and table.sum() == 1


def test_frame_tables_add_up_to_the_overall_table():
    second_pred, second_truth = torch.flip(PRED, [0]), TRUTH
    overall = SegmentationMetrics(2)
    for pred, truth in ((PRED, TRUTH), (second_pred, second_truth)):
        overall.update(pred, truth)
    frames = np.stack([frame_confusion(PRED, TRUTH, 2), frame_confusion(second_pred, second_truth, 2)])
    assert frames.sum(axis=0).tolist() == overall.confusion_matrix().tolist()


# three frames of 2 classes: error rates 0.0, 0.5 and 0.25; frame 2 has no class-1 pixels
FRAMES = np.array([[[8, 0], [0, 2]],
                   [[3, 2], [3, 2]],
                   [[6, 2], [0, 0]]])


def test_rank_frames_by_error_rate_puts_the_worst_first():
    ranked = rank_frames(FRAMES, by="error_rate")
    assert [index for index, _ in ranked] == [1, 2, 0]
    assert [score for _, score in ranked] == pytest.approx([0.5, 0.25, 0.0])


def test_rank_frames_by_missed_class_skips_frames_without_that_class():
    ranked = rank_frames(FRAMES, by="missed_class", class_index=1)
    assert ranked == [(1, 3.0), (0, 0.0)]  # frame 2 has no class-1 pixels, so it is not ranked at all


def test_rank_frames_ignores_frames_with_nothing_labelled_and_rejects_bad_options():
    assert rank_frames(np.array([[[0, 0], [0, 0]], [[1, 1], [0, 0]]]), by="error_rate") == [(1, 0.5)]
    with pytest.raises(ValueError):
        rank_frames(FRAMES, by="missed_class")  # no class_index
    with pytest.raises(ValueError):
        rank_frames(FRAMES, by="miou")
