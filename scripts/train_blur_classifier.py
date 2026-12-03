"""Train a Random Forest classifier for GoPro blur severity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.gopro_dataset import GoProDeblurDataset
from src.blur_classifier import (
    BLUR_LEVELS,
    FEATURE_NAMES,
    degradation_score,
    extract_blur_features,
    severity_labels,
)
def collect_features(dataset: GoProDeblurDataset) -> tuple[np.ndarray, np.ndarray]:
    features = []
    scores = []
    for sample in tqdm(dataset, desc=f"Extracting {dataset.split} features"):
        blur = sample["input"].permute(1, 2, 0).numpy()
        sharp = sample["target"].permute(1, 2, 0).numpy()
        features.append(extract_blur_features(blur))
        scores.append(degradation_score(blur, sharp))
    return np.asarray(features, dtype=np.float32), np.asarray(scores, dtype=np.float64)


def train(args: argparse.Namespace) -> None:
    train_dataset = GoProDeblurDataset("train", manifest_path=args.manifest)
    valid_dataset = GoProDeblurDataset("valid", manifest_path=args.manifest)
    train_features, train_scores = collect_features(train_dataset)
    thresholds = np.quantile(train_scores, [1 / 3, 2 / 3])
    if thresholds[0] >= thresholds[1]:
        raise ValueError(
            "Training degradation scores do not produce three distinct blur levels"
        )
    train_labels = severity_labels(train_scores, thresholds)
    if set(train_labels.tolist()) != set(range(len(BLUR_LEVELS))):
        raise ValueError("Training data does not contain all three blur severity levels")

    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=args.seed,
        n_jobs=-1,
    )
    classifier.fit(train_features, train_labels)

    valid_features, valid_scores = collect_features(valid_dataset)
    valid_labels = severity_labels(valid_scores, thresholds)
    predictions = classifier.predict(valid_features)
    accuracy = accuracy_score(valid_labels, predictions)
    macro_f1 = f1_score(
        valid_labels,
        predictions,
        labels=np.arange(len(BLUR_LEVELS)),
        average="macro",
        zero_division=0,
    )

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(
        {
            "estimator": classifier,
            "thresholds": thresholds,
            "feature_names": FEATURE_NAMES,
            "blur_levels": BLUR_LEVELS,
            "seed": args.seed,
        },
        output_path,
    )
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(valid_dataset)}")
    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Validation macro F1: {macro_f1:.4f}")
    print(f"Saved checkpoint: {output_path}")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "processed" / "gopro_manifest.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "checkpoints" / "random_forest_blur_classifier.joblib",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        train(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
