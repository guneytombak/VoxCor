"""Linear segmentation on frozen descriptors and its evaluation."""
from .evaluation import ClassMapping, foreground_dice, subject_scores, summarize
from .linear import LinearLayer, Training, predict, train_layer

__all__ = [
    "ClassMapping",
    "LinearLayer",
    "Training",
    "foreground_dice",
    "predict",
    "subject_scores",
    "summarize",
    "train_layer",
]
