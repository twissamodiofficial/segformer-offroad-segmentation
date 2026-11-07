"""Helpers for reading a confusion matrix (rows = true class, columns = predicted class)."""

import numpy as np
import torch

from src.labels import IGNORE_INDEX


def row_normalised(confusion: np.ndarray) -> np.ndarray:
    """Each row divided by its sum: row i is where the pixels of true class i went. The diagonal is recall.

    A class with no true pixels keeps a row of zeros instead of becoming NaN.
    """
    confusion = np.asarray(confusion, dtype=np.float64)
    totals = confusion.sum(axis=1, keepdims=True)
    return np.divide(confusion, totals, out=np.zeros_like(confusion), where=totals > 0)


def top_confusions(confusion: np.ndarray, names, k: int = 8, by: str = "share") -> list[tuple]:
    """The k biggest mistakes, as (true class, predicted class, share of the true class, pixels).

    by="share" ranks by the fraction of the true class's pixels (finds problems of rare classes);
    by="count" ranks by the number of pixels (finds the mistakes that are largest in absolute terms).
    """
    if by not in ("share", "count"):
        raise ValueError(f"by must be 'share' or 'count', got {by!r}")
    confusion = np.asarray(confusion)
    shares = row_normalised(confusion)
    pairs = [
        (names[i], names[j], float(shares[i, j]), int(confusion[i, j]))
        for i in range(len(names))
        for j in range(len(names))
        if i != j
    ]
    position = 2 if by == "share" else 3
    return sorted(pairs, key=lambda pair: -pair[position])[:k]


def frame_confusion(prediction: torch.Tensor, target: torch.Tensor, num_classes: int,
                    ignore_index: int = IGNORE_INDEX) -> np.ndarray:
    """One frame's confusion matrix, row = true class, column = predicted class.

    Each labelled pixel is mapped to the cell number true * num_classes + predicted; counting the cell
    numbers and reshaping gives the table. Pixels whose truth is ignore_index are left out.
    """
    labelled = target != ignore_index
    cell = target[labelled] * num_classes + prediction[labelled]
    counts = torch.bincount(cell, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes).numpy()


def rank_frames(frame_confusions: np.ndarray, by: str = "error_rate", class_index: int | None = None) -> list[tuple]:
    """Frames from worst to best, as (position of the frame, score). Higher score = worse.

    by="error_rate": share of the frame's labelled pixels that are wrong.
    by="missed_class": pixels of class `class_index` predicted as another class, among frames that
        contain the class.
    There is no per-frame mean IoU option: tiny classes make it too noisy.
    """
    tables = np.asarray(frame_confusions)
    if by == "error_rate":
        labelled = tables.sum(axis=(1, 2))
        wrong = labelled - np.trace(tables, axis1=1, axis2=2)
        eligible = labelled > 0  # a frame with nothing labelled has no error rate
        scores = np.divide(wrong, labelled, out=np.zeros(len(tables)), where=eligible)
    elif by == "missed_class":
        if class_index is None:
            raise ValueError("by='missed_class' needs class_index")
        present = tables[:, class_index, :].sum(axis=1)
        eligible = present > 0
        scores = (present - tables[:, class_index, class_index]).astype(np.float64)
    else:
        raise ValueError(f"by must be 'error_rate' or 'missed_class', got {by!r}")
    order = np.argsort(-scores, kind="stable")  # stable: equal scores keep their frame order
    return [(int(i), float(scores[i])) for i in order if eligible[i]]
