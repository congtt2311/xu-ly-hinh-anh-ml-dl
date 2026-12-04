"""Random Forest inference for GoPro blur-severity classification."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "GOPRO_Large"
    / "test"
    / "GOPR0384_11_00"
    / "blur"
    / "000001.png"
)
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from config import RANDOM_FOREST_CHECKPOINT_PATH
from src.blur_classifier import load_blur_classifier, predict_blur_severity


class RandomForestBlurClassifier:
    def __init__(self, checkpoint_path: str | Path = RANDOM_FOREST_CHECKPOINT_PATH):
        self.bundle = load_blur_classifier(checkpoint_path)

    def classify_image(self, image_path: str | Path) -> tuple[str, float]:
        image_path = Path(image_path)
        try:
            with Image.open(image_path) as source:
                image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        except (OSError, ValueError) as error:
            raise OSError(f"Could not read RGB image: {image_path}") from error
        return predict_blur_severity(image, self.bundle)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Blurry image to classify (defaults to a GoPro test image).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=RANDOM_FOREST_CHECKPOINT_PATH,
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input image not found: {args.input}")

    classifier = RandomForestBlurClassifier(args.checkpoint)
    level, confidence = classifier.classify_image(args.input)
    print(f"Blur severity: {level}")
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
