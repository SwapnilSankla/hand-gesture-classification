"""Classify a hand crop using the same features as Track B training."""

from PIL import Image
from sklearn.pipeline import Pipeline

from .features import gesture_features


def predict_gesture(crop: Image.Image, model: Pipeline) -> str:
    """Return the fitted model's label for one hand crop."""
    return str(model.predict(gesture_features(crop)[None, :])[0])
