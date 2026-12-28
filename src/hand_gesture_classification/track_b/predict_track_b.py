"""Classify a hand crop using the same features as Track B training."""

from PIL import Image
from sklearn.pipeline import Pipeline

from ..shared.image_feature_extraction import pixel_hog64_features


def predict_gesture(crop: Image.Image, model: Pipeline) -> str:
    """Return the fitted model's label for one hand crop."""
    return str(model.predict(pixel_hog64_features(crop)[None, :])[0])
