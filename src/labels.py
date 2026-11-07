"""Label scheme shared by the dataset, the loss and the metrics."""

# Saved masks: 0 = other, 1..8 = categories. Training labels: 0..7, with "other" mapped to 255 (ignored).
IGNORE_INDEX = 255
# A tuple so the shared list cannot be modified by accident.
CLASS_NAMES = ("artificial_structures", "artificial_ground", "natural_ground", "obstacle",
               "vehicle", "vegetation", "human", "sky")  # labels 0..7
NUM_CLASSES = len(CLASS_NAMES)
