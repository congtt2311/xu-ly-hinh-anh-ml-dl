import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from PIL import Image

from models.algorithms.Random_Forest import RandomForestBlurClassifier
from scripts.evaluate_deblurring import (
    image_metrics,
    predict_nafnet,
    ssim_nafnet3d,
    ssim_wang,
)
from src.blur_classifier import (
    BLUR_LEVELS,
    FEATURE_NAMES,
    extract_blur_features,
    predict_blur_severity,
    severity_labels,
)


class CaptureModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inputs: torch.Tensor | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.inputs = inputs.detach().clone()
        return inputs


class SimilarityMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        generator = np.random.default_rng(0)
        self.sharp = generator.random((24, 20, 3), dtype=np.float32)
        self.blurred = cv2.GaussianBlur(self.sharp, (5, 5), sigmaX=1)

    def test_identical_images_score_one(self) -> None:
        self.assertAlmostEqual(image_metrics(self.sharp, self.sharp)[1], 1.0, places=6)
        self.assertAlmostEqual(ssim_wang(self.sharp, self.sharp), 1.0, places=9)
        self.assertAlmostEqual(ssim_nafnet3d(self.sharp, self.sharp), 1.0, places=9)

    def test_nafnet3d_matches_the_official_3d_convolution(self) -> None:
        window = cv2.getGaussianKernel(11, 1.5)[:, 0]
        kernel = torch.tensor(np.einsum("i,j,k->ijk", window, window, window))[None, None]

        def smooth(values: torch.Tensor) -> torch.Tensor:
            padded = torch.nn.functional.pad(
                values[None, None], (5,) * 6, mode="replicate"
            )
            return torch.nn.functional.conv3d(padded, kernel)[0, 0]

        first = torch.tensor(self.blurred, dtype=torch.float64)
        second = torch.tensor(self.sharp, dtype=torch.float64)
        mean_1, mean_2 = smooth(first), smooth(second)
        variance_1 = smooth(first**2) - mean_1**2
        variance_2 = smooth(second**2) - mean_2**2
        covariance = smooth(first * second) - mean_1 * mean_2
        expected = (
            (2 * mean_1 * mean_2 + 0.01**2)
            * (2 * covariance + 0.03**2)
            / (
                (mean_1**2 + mean_2**2 + 0.01**2)
                * (variance_1 + variance_2 + 0.03**2)
            )
        ).mean()
        self.assertAlmostEqual(
            ssim_nafnet3d(self.blurred, self.sharp), float(expected), places=9
        )


class PredictionNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        values = np.linspace(0, 1, 9 * 11 * 3, dtype=np.float32)
        self.image = values.reshape(9, 11, 3)
        self.device = torch.device("cpu")

    def test_nafnet_receives_training_range(self) -> None:
        model = CaptureModel()

        restored = predict_nafnet(model, self.image, self.device)

        captured = model.inputs
        self.assertIsNotNone(captured)
        assert captured is not None
        self.assertEqual(tuple(captured.shape[-2:]), (16, 16))
        np.testing.assert_allclose(
            captured[0, :, : self.image.shape[0], : self.image.shape[1]]
            .permute(1, 2, 0)
            .numpy(),
            self.image,
        )
        self.assertEqual(restored.shape, self.image.shape)
        np.testing.assert_allclose(restored, self.image)

    def test_blur_features_have_fixed_shape_and_are_finite(self) -> None:
        features = extract_blur_features(self.image)

        self.assertEqual(features.shape, (6,))
        self.assertTrue(np.isfinite(features).all())

    def test_blur_features_match_for_uint8_and_float_inputs(self) -> None:
        pixels = np.round(self.image * 255).astype(np.uint8)
        original = pixels.copy()

        integer_features = extract_blur_features(pixels)
        float_features = extract_blur_features(pixels.astype(np.float32) / 255)

        np.testing.assert_array_equal(integer_features, float_features)
        np.testing.assert_array_equal(pixels, original)

    def test_blur_prediction_uses_probabilities_once(self) -> None:
        class ProbabilityOnlyClassifier:
            classes_ = np.array([0, 2])

            def predict_proba(self, features: np.ndarray) -> np.ndarray:
                self.features = features
                return np.array([[0.25, 0.75]])

            def predict(self, features: np.ndarray) -> np.ndarray:
                raise AssertionError("predict should not run a second inference")

        estimator = ProbabilityOnlyClassifier()
        level, confidence = predict_blur_severity(
            self.image, {"estimator": estimator}
        )

        self.assertEqual(level, BLUR_LEVELS[2])
        self.assertEqual(confidence, 0.75)
        self.assertEqual(estimator.features.shape, (1, len(FEATURE_NAMES)))

    def test_random_forest_severity_labels_follow_degradation_thresholds(self) -> None:
        labels = severity_labels(
            np.array([0.01, 0.02, 0.03, 0.04]),
            np.array([0.02, 0.03]),
        )

        np.testing.assert_array_equal(labels, np.array([0, 1, 2, 2]))

    def test_blurring_reduces_laplacian_variance_feature(self) -> None:
        rows, columns = np.indices((32, 32))
        checkerboard = ((rows // 4 + columns // 4) % 2)
        sharp = np.repeat(checkerboard[:, :, None], 3, axis=2).astype(np.float32)
        blurred = cv2.GaussianBlur(sharp, (5, 5), sigmaX=1)

        sharp_features = extract_blur_features(sharp)
        blur_features = extract_blur_features(blurred)

        self.assertLess(blur_features[2], sharp_features[2])

    def test_saved_random_forest_checkpoint_predicts_a_blur_level(self) -> None:
        features = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
                [0.4, 0.4, 0.4, 0.4, 0.4, 0.4],
            ],
            dtype=np.float32,
        )
        estimator = RandomForestClassifier(n_estimators=5, random_state=42).fit(
            features, np.arange(3)
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            checkpoint = directory / "classifier.joblib"
            image_path = directory / "blur.png"
            joblib.dump(
                {
                    "estimator": estimator,
                    "thresholds": np.array([0.01, 0.02]),
                    "feature_names": FEATURE_NAMES,
                    "blur_levels": BLUR_LEVELS,
                },
                checkpoint,
            )
            Image.fromarray(np.round(self.image * 255).astype(np.uint8)).save(image_path)
            classifier = RandomForestBlurClassifier(checkpoint)
            level, confidence = classifier.classify_image(image_path)

        self.assertIn(level, BLUR_LEVELS)
        self.assertGreaterEqual(confidence, 0)
        self.assertLessEqual(confidence, 1)


if __name__ == "__main__":
    unittest.main()
