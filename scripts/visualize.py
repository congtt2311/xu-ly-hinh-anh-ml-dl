"""Create evaluation charts and regenerate the HTML report."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from config import IMAGE_OUTPUT_PATH, RESULTS_PATH
from src.report import generate_multipage_report
from src.blur_classifier import BLUR_LEVELS

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

summary_path = RESULTS_PATH / "gopro_test_metrics_summary.csv"
per_image_path = RESULTS_PATH / "gopro_test_metrics.csv"
if not summary_path.is_file():
    raise FileNotFoundError(
        f"Evaluation summary not found: {summary_path}. "
        "Run scripts/evaluate_deblurring.py first."
    )

results = pd.read_csv(summary_path)
nafnet_results = results.loc[results["model"] == "nafnet"]
IMAGE_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

if not nafnet_results.empty and nafnet_results["mean_psnr_db"].notna().any():
    row = nafnet_results.iloc[0]
    for column, title, ylabel, filename, limit in (
        ("mean_psnr_db", "NAFNet PSNR", "PSNR (dB)", "psnr_comparison.png", None),
        ("mean_ssim", "NAFNet SSIM", "SSIM", "ssim_comparison.png", (0, 1)),
    ):
        value = row[column]
        if pd.isna(value):
            continue
        plt.figure(figsize=(7, 4))
        plt.bar(["NAFNet"], [float(value)])
        plt.title(title)
        plt.ylabel(ylabel)
        if limit:
            plt.ylim(*limit)
        plt.tight_layout()
        plt.savefig(IMAGE_OUTPUT_PATH / filename, dpi=300)
        plt.close()
else:
    print("No NAFNet restoration metrics available; skipped PSNR/SSIM charts.")

if not per_image_path.is_file():
    raise FileNotFoundError(
        f"Per-image results not found: {per_image_path}. "
        "Run scripts/evaluate_deblurring.py first."
    )

per_image_results = pd.read_csv(per_image_path)
random_forest_results = per_image_results.loc[
    per_image_results["model"] == "random_forest"
].dropna(subset=["true_blur_level", "predicted_blur_level"])
if not random_forest_results.empty:
    true_levels = random_forest_results["true_blur_level"].astype(str)
    predicted_levels = random_forest_results["predicted_blur_level"].astype(str)
    matrix = confusion_matrix(true_levels, predicted_levels, labels=BLUR_LEVELS)
    matrix_path = RESULTS_PATH / "random_forest_confusion_matrix.csv"
    pd.DataFrame(
        matrix,
        index=BLUR_LEVELS,
        columns=BLUR_LEVELS,
    ).rename_axis("true_level").to_csv(matrix_path, encoding="utf-8-sig")

    precision, recall, f1, support = precision_recall_fscore_support(
        true_levels,
        predicted_levels,
        labels=BLUR_LEVELS,
        zero_division=0,
    )
    classification_path = RESULTS_PATH / "random_forest_classification_report.csv"
    pd.DataFrame(
        {
            "level": BLUR_LEVELS,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }
    ).to_csv(classification_path, index=False, encoding="utf-8-sig")

    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(BLUR_LEVELS)))
    axis.set_xticklabels(BLUR_LEVELS, rotation=20, ha="right")
    axis.set_yticks(range(len(BLUR_LEVELS)))
    axis.set_yticklabels(BLUR_LEVELS)
    axis.set_xlabel("Mức độ mờ dự đoán")
    axis.set_ylabel("Mức độ mờ tham chiếu")
    axis.set_title("Random Forest · confusion matrix")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )
    figure.colorbar(image, ax=axis, label="Số ảnh")
    figure.tight_layout()
    figure.savefig(IMAGE_OUTPUT_PATH / "random_forest_confusion_matrix.png", dpi=300)
    plt.close(figure)
else:
    print("No Random Forest test predictions available; skipped classification charts.")

report_path = generate_multipage_report(summary_path)
print(f"HTML report generated: {report_path}")
