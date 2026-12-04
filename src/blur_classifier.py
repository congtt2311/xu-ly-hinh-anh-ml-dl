"""Feature extraction and inference for the Random Forest blur classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np


FEATURE_NAMES = (
    "mean_luminance",
    "std_luminance",
    "log_laplacian_variance",
    "log_mean_gradient",
    "log_gradient_variance",
    "strong_gradient_fraction",
)
BLUR_LEVELS = ("Nhẹ", "Trung bình", "Nặng")


def extract_blur_features(image: np.ndarray) -> np.ndarray:
    """Extract fixed-size, handcrafted sharpness features from an RGB image."""
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.size == 0:
        raise ValueError("image must be a non-empty RGB image")
    if not np.issubdtype(pixels.dtype, np.number) or not np.isfinite(pixels).all():
        raise ValueError("image must contain finite numeric values")

    if pixels.dtype == np.uint8:
        rgb = pixels
    else:
        pixels = pixels.astype(np.float32, copy=False)
        if pixels.max() > 1:
            pixels = pixels / 255.0
        rgb = np.round(np.clip(pixels, 0, 1) * 255).astype(np.uint8)
    gray = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    ).astype(np.float32) / 255.0

    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gradient_x, gradient_y)
    features = np.array(
        [
            float(gray.mean()),
            float(gray.std()),
            float(np.log1p(np.var(laplacian))),
            float(np.log1p(gradient.mean())),
            float(np.log1p(np.var(gradient))),
            float(np.mean(gradient > 0.1)),
        ],
        dtype=np.float32,
    )
    return features


def degradation_score(blur: np.ndarray, sharp: np.ndarray) -> float:
    """Return paired-image MSE used to assign training severity labels."""
    blurred = np.asarray(blur, dtype=np.float32)
    target = np.asarray(sharp, dtype=np.float32)
    if blurred.shape != target.shape or blurred.ndim != 3 or blurred.shape[2] != 3:
        raise ValueError("blur and sharp must be aligned RGB images of equal size")
    if not np.isfinite(blurred).all() or not np.isfinite(target).all():
        raise ValueError("blur and sharp must contain finite values")
    return float(np.mean(np.square(blurred - target), dtype=np.float64))


def severity_labels(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Map paired-image degradation scores to mild, medium, and severe labels."""
    score_values = np.asarray(scores, dtype=np.float64)
    cutoff_values = np.asarray(thresholds, dtype=np.float64)
    if cutoff_values.shape != (2,) or not np.isfinite(cutoff_values).all():
        raise ValueError("thresholds must contain two finite values")
    if cutoff_values[0] >= cutoff_values[1]:
        raise ValueError("severity thresholds must be strictly increasing")
    if not np.isfinite(score_values).all():
        raise ValueError("scores must contain finite values")
    return np.searchsorted(cutoff_values, score_values, side="right")


def load_blur_classifier(path: str | Path) -> dict[str, Any]:
    """Load and validate a serialized Random Forest classifier bundle."""
    bundle = joblib.load(path)
    required = {"estimator", "thresholds", "feature_names", "blur_levels"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError(f"Unsupported Random Forest checkpoint: {path}")
    if tuple(bundle["feature_names"]) != FEATURE_NAMES:
        raise ValueError(f"Random Forest checkpoint uses incompatible features: {path}")
    severity_labels(np.array([0.0]), np.asarray(bundle["thresholds"]))
    if tuple(bundle["blur_levels"]) != BLUR_LEVELS:
        raise ValueError(f"Random Forest checkpoint uses incompatible labels: {path}")
    return bundle


def predict_blur_severity(
    image: np.ndarray, bundle: dict[str, Any]
) -> tuple[str, float]:
    """Predict blur severity and confidence for an RGB image."""
    features = extract_blur_features(image).reshape(1, -1)
    estimator = bundle["estimator"]
    probabilities = estimator.predict_proba(features)[0]
    class_index = int(np.argmax(probabilities))
    prediction = int(estimator.classes_[class_index])
    return BLUR_LEVELS[prediction], float(probabilities[class_index])
