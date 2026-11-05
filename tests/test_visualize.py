import numpy as np

from src.eval.visualize import CLASS_COLORS_HEX, colorize, error_map, overlay
from src.labels import IGNORE_INDEX

# A 2x2 mask: class 0, class 7, class 0, and one unlabelled pixel.
LABELS = np.array([[0, 7], [0, IGNORE_INDEX]])
PHOTO = np.full((2, 2, 3), 100, dtype=np.uint8)


def hex_to_rgb(color):
    return [int(color[i : i + 2], 16) for i in (1, 3, 5)]


def test_colorize_uses_the_class_colour_and_black_for_unlabelled():
    colours = colorize(LABELS)
    assert colours[0, 0].tolist() == hex_to_rgb(CLASS_COLORS_HEX[0])
    assert colours[0, 1].tolist() == hex_to_rgb(CLASS_COLORS_HEX[7])
    assert colours[1, 1].tolist() == [0, 0, 0]


def test_overlay_with_zero_alpha_is_the_photo_and_with_one_is_the_colours():
    assert (overlay(PHOTO, LABELS, alpha=0.0) == PHOTO).all()
    full = overlay(PHOTO, LABELS, alpha=1.0)
    assert full[0, 0].tolist() == hex_to_rgb(CLASS_COLORS_HEX[0])


def test_overlay_leaves_unlabelled_pixels_as_the_photo():
    assert overlay(PHOTO, LABELS, alpha=0.5)[1, 1].tolist() == [100, 100, 100]


def test_overlay_does_not_change_its_inputs():
    photo = PHOTO.copy()
    overlay(photo, LABELS)
    assert (photo == PHOTO).all()


def test_error_map_marks_wrong_right_and_unlabelled_pixels():
    prediction = np.array([[0, 3], [0, 5]])  # right, wrong, right, (unlabelled: no verdict)
    errors = error_map(prediction, LABELS)
    assert errors[0, 0, 0] == 85 and errors[1, 0, 0] == 85  # correct: grey
    assert errors[0, 1, 0] == 255  # wrong: white
    assert errors[1, 1, 0] == 0  # truth unlabelled: black, even though the prediction differs
