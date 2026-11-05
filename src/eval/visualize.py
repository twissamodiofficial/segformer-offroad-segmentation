"""Turn label masks into pictures: coloured overlays on the photo and an error map.

All functions take and return NumPy arrays: images are uint8 (height, width, 3), label masks are
integers (height, width) with classes 0..NUM_CLASSES-1 and IGNORE_INDEX for "not labelled".
"""

import numpy as np

from src.labels import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES

# One colour per class, in class order. Hues and order follow a palette that was checked for
# lightness, chroma and colour-blind separation of *neighbouring* entries. On a segmentation map any
# two classes can touch, and with 8 hues some pairs stay hard to tell apart (green/orange for
# red-green colour blindness, red/orange for everyone), so never rely on colour alone: the figure
# also has a legend and a separate error panel in black/white/grey.
CLASS_COLORS_HEX = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
assert len(CLASS_COLORS_HEX) == NUM_CLASSES == len(CLASS_NAMES)

_PALETTE = np.array([[int(color[i : i + 2], 16) for i in (1, 3, 5)] for color in CLASS_COLORS_HEX], dtype=np.uint8)

# Error map: grey = correct, white = wrong, black = not labelled (nothing to judge).
_CORRECT, _WRONG, _UNLABELLED = 85, 255, 0


def colorize(labels: np.ndarray) -> np.ndarray:
    """(height, width) class ids -> (height, width, 3) colours. Unlabelled pixels become black."""
    colours = np.zeros((*labels.shape, 3), dtype=np.uint8)
    labelled = labels != IGNORE_INDEX
    colours[labelled] = _PALETTE[labels[labelled]]  # fancy indexing: one palette row per pixel
    return colours


def overlay(image: np.ndarray, labels: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend class colours over the photo: alpha * colour + (1 - alpha) * photo.

    Unlabelled pixels keep the plain photo, so "not labelled" is not mistaken for a class.
    """
    blended = (1 - alpha) * image.astype(np.float32) + alpha * colorize(labels).astype(np.float32)
    unlabelled = labels == IGNORE_INDEX
    blended[unlabelled] = image[unlabelled]
    return blended.round().astype(np.uint8)


def error_map(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Grey where the prediction is right, white where it is wrong, black where truth is unlabelled."""
    out = np.full((*truth.shape, 3), _CORRECT, dtype=np.uint8)
    unlabelled = truth == IGNORE_INDEX
    out[(prediction != truth) & ~unlabelled] = _WRONG
    out[unlabelled] = _UNLABELLED
    return out
