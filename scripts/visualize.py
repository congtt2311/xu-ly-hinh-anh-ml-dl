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
from src.report import PREVIOUS_SUMMARY_NAME, generate_multipage_report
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

IMAGE_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def plot_restoration(bars, title, ylabel, decimals, filename):
    """Draw one bar per restoration result; the last bar is the current model."""
    figure, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    colours = ["#94a3b8"] * (len(bars) - 1) + ["#257de0"]
    drawn = axis.bar([name for name, _ in bars], [value for _, value in bars], 0.6, color=colours)
    axis.bar_label(
        drawn,
        [f"{value:.{decimals}f}".replace(".", ",") for _, value in bars],
        padding=4,
        fontsize=12,
        fontweight="bold",
    )
    axis.set_title(title, loc="left", fontweight="bold")
    axis.set_ylabel(ylabel)
    axis.margins(y=0.12)
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(IMAGE_OUTPUT_PATH / filename, dpi=300)
    plt.close(figure)


def restoration_bars(column):
    """Blurred input, earlier run and current model, for the files that exist."""
    bars = []
    for path, model, name in (
        (RESULTS_PATH / "gopro_test_input_baseline_summary.csv", "blur_input", "Ảnh mờ đầu vào"),
        (RESULTS_PATH / PREVIOUS_SUMMARY_NAME, "nafnet", "NAFNet lần trước"),
        (summary_path, "nafnet", "NAFNet hiện tại"),
    ):
        if not path.is_file():
            continue
        table = pd.read_csv(path)
        row = table.loc[table["model"] == model]
        if not row.empty and pd.notna(row.iloc[0][column]):
            bars.append((name, float(row.iloc[0][column]), int(row.iloc[0]["images"])))
    if not bars or bars[-1][0] != "NAFNet hiện tại":
        return [], 0
    images = bars[-1][2]  # compare only results measured on the same number of images
    return [(name, value) for name, value, count in bars if count == images], images


for column, metric, ylabel, decimals, filename in (
    ("mean_psnr_db", "PSNR", "PSNR (dB)", 2, "psnr_comparison.png"),
    ("mean_ssim", "SSIM", "SSIM", 3, "ssim_comparison.png"),
):
    bars, images = restoration_bars(column)
    if not bars:
        print(f"No NAFNet {metric} available; skipped {filename}.")
        continue
    count = f"{images:,}".replace(",", ".")
    plot_restoration(
        bars, f"{metric} trung bình trên {count} ảnh test GoPro", ylabel, decimals, filename
    )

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
