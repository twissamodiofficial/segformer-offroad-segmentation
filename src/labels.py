"""Label scheme shared by the dataset, the loss and the metrics, defined once."""

# Saved masks: 0 other, 1..8 categories. Training labels: 0..7, with "other" -> 255 (ignored).
IGNORE_INDEX = 255
# A tuple, not a list: this one object is shared by the model, dataset, metrics and reports, and a
# tuple cannot be modified in place by accident.
CLASS_NAMES = ("artificial_structures", "artificial_ground", "natural_ground", "obstacle",
               "vehicle", "vegetation", "human", "sky")  # training labels 0..7
NUM_CLASSES = len(CLASS_NAMES)
