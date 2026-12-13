"""Exploratory data analysis (EDA) for the GoPro Large deblurring dataset.

Reads data/processed/gopro_manifest.csv and, for every blur/sharp pair,
computes the MSE and PSNR of the blurred input against its sharp target,
the variance of the Laplacian (sharpness) of both images and the mean
luminance of the blurred image. It applies the Random Forest labelling rule
(MSE terciles of the train split) to show the blur-severity distribution per
split, then writes summary CSVs, a text report and plots.

Usage (from the repository root):
    python data\\scripts\\eda_gopro.py             # all 3,214 pairs
    python data\\scripts\\eda_gopro.py --limit 20  # quick check: 20 pairs per split
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "processed" / "gopro_manifest.csv"
OUTPUT = ROOT / "data" / "processed" / "eda_gopro"
SPLITS = ("train", "valid", "test")
LEVELS = ("Nhẹ", "Trung bình", "Nặng")
COLORS = {"train": "#4C72B0", "valid": "#DD8452", "test": "#55A868"}
PAIR_FIELDS = (
    "split", "sequence", "frame", "height", "width", "mse",
    "psnr_blur_vs_sharp", "lapvar_blur", "lapvar_sharp", "mean_luminance_blur",
)


def safe_path(relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid path in manifest: {relative}")
    return ROOT / path


def read_rgb(path: Path) -> np.ndarray:
    """Read an image as uint8 RGB with Pillow (handles non-ASCII paths)."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def laplacian_variance(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return float(np.var(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)))


def pair_statistics(row: dict[str, str]) -> dict[str, object]:
    blur = read_rgb(safe_path(row["blur"]))
    sharp = read_rgb(safe_path(row["sharp"]))
    if blur.shape != sharp.shape:
        raise ValueError(f"Blur/sharp size differs: {row['blur']}")
    blur_f = blur.astype(np.float32) / 255.0
    sharp_f = sharp.astype(np.float32) / 255.0
    mse = float(np.mean(np.square(blur_f - sharp_f), dtype=np.float64))
    return {
        "split": row["split"],
        "sequence": row["sequence"],
        "frame": Path(row["blur"]).name,
        "height": blur.shape[0],
        "width": blur.shape[1],
        "mse": mse,
        "psnr_blur_vs_sharp": math.inf if mse == 0 else 10 * math.log10(1 / mse),
        "lapvar_blur": laplacian_variance(blur),
        "lapvar_sharp": laplacian_variance(sharp),
        "mean_luminance_blur": float(blur_f.mean()),
    }


def load_manifest(limit: int | None) -> list[dict[str, str]]:
    if not MANIFEST.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST.relative_to(ROOT)}. "
            "Run python data\\scripts\\prepare_gopro.py first."
        )
    with MANIFEST.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if limit is not None:
        taken: Counter[str] = Counter()
        kept = []
        for row in rows:
            if taken[row["split"]] < limit:
                kept.append(row)
                taken[row["split"]] += 1
        rows = kept
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fields) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def plot_pairs_by_split(stats, output: Path) -> None:
    pairs = Counter(s["split"] for s in stats)
    sequences = {split: len({s["sequence"] for s in stats if s["split"] == split}) for split in SPLITS}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, values, title in (
        (axes[0], [pairs[s] for s in SPLITS], "Số cặp ảnh theo split"),
        (axes[1], [sequences[s] for s in SPLITS], "Số sequence theo split"),
    ):
        bars = axis.bar(SPLITS, values, color=[COLORS[s] for s in SPLITS])
        axis.bar_label(bars)
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output / "pairs_by_split.png", dpi=150)
    plt.close(figure)


def plot_frames_per_sequence(stats, output: Path) -> None:
    counts: dict[tuple[str, str], int] = Counter((s["split"], s["sequence"]) for s in stats)
    keys = [k for split in SPLITS for k in sorted(counts) if k[0] == split]
    figure, axis = plt.subplots(figsize=(12, 4))
    axis.bar(range(len(keys)), [counts[k] for k in keys], color=[COLORS[k[0]] for k in keys])
    axis.set_xticks(range(len(keys)))
    axis.set_xticklabels([k[1] for k in keys], rotation=90, fontsize=7)
    axis.set_ylabel("Số frame")
    axis.set_title("Số frame trên mỗi sequence (màu theo split)")
    figure.tight_layout()
    figure.savefig(output / "frames_per_sequence.png", dpi=150)
    plt.close(figure)


def plot_psnr(stats, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4))
    for split in SPLITS:
        values = [s["psnr_blur_vs_sharp"] for s in stats if s["split"] == split]
        if values:
            axis.hist(values, bins=40, density=True, alpha=0.55, color=COLORS[split], label=split)
    axis.set_xlabel("PSNR ảnh blur so với sharp (dB)")
    axis.set_ylabel("Mật độ")
    axis.set_title("Mức suy giảm của ảnh đầu vào")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "psnr_blur_distribution.png", dpi=150)
    plt.close(figure)


def plot_laplacian(stats, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 6))
    for split in SPLITS:
        points = [(s["lapvar_sharp"], s["lapvar_blur"]) for s in stats if s["split"] == split]
        if points:
            x, y = zip(*points)
            axis.scatter(x, y, s=8, alpha=0.6, color=COLORS[split], label=split)
    top = max(max(s["lapvar_sharp"], s["lapvar_blur"]) for s in stats)
    axis.plot([0, top], [0, top], "k--", linewidth=1, label="y = x")
    axis.set_xlabel("Variance of Laplacian (sharp)")
    axis.set_ylabel("Variance of Laplacian (blur)")
    axis.set_title("Độ sắc nét: blur thấp hơn sharp")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "laplacian_blur_vs_sharp.png", dpi=150)
    plt.close(figure)


def plot_mse_thresholds(stats, thresholds, output: Path) -> None:
    train_mse = [s["mse"] for s in stats if s["split"] == "train"]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.hist(train_mse, bins=50, color=COLORS["train"], alpha=0.8)
    for value, label in zip(thresholds, ("Nhẹ | Trung bình", "Trung bình | Nặng")):
        axis.axvline(value, color="crimson", linestyle="--")
        axis.text(value, axis.get_ylim()[1] * 0.9, f"{label}\n{value:.4f}", color="crimson", fontsize=8)
    axis.set_xlabel("MSE (blur, sharp)")
    axis.set_ylabel("Số cặp (train)")
    axis.set_title("Phân bố MSE và ngưỡng nhãn mức độ mờ (tính trên train)")
    figure.tight_layout()
    figure.savefig(output / "mse_severity_thresholds.png", dpi=150)
    plt.close(figure)


def plot_samples(stats, labels, output: Path) -> None:
    """One train pair per level: the one whose MSE is closest to that level's median."""
    chosen = []
    for level in range(len(LEVELS)):
        members = [s for s, l in zip(stats, labels) if l == level and s["split"] == "train"]
        if not members:
            continue
        median = float(np.median([s["mse"] for s in members]))
        chosen.append((level, min(members, key=lambda s: abs(s["mse"] - median))))
    if not chosen:
        return
    by_key = {(r["sequence"], Path(r["blur"]).name): r for r in load_manifest(None)}
    figure, axes = plt.subplots(len(chosen), 2, figsize=(10, 3 * len(chosen)), squeeze=False)
    for row_axes, (level, stat) in zip(axes, chosen):
        row = by_key[(stat["sequence"], stat["frame"])]
        row_axes[0].imshow(read_rgb(safe_path(row["blur"])))
        row_axes[0].set_title(f"Blur – {LEVELS[level]} ({stat['sequence']})", fontsize=9)
        row_axes[1].imshow(read_rgb(safe_path(row["sharp"])))
        row_axes[1].set_title("Sharp", fontsize=9)
        for axis in row_axes:
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(output / "sample_pairs_by_severity.png", dpi=100)
    plt.close(figure)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="EDA for the GoPro Large manifest.")
    parser.add_argument("--limit", type=int, help="Analyse only the first N pairs of each split.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Folder for CSVs, report and plots.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    rows = load_manifest(args.limit)
    stats = []
    for index, row in enumerate(rows, start=1):
        stats.append(pair_statistics(row))
        if index % 200 == 0 or index == len(rows):
            print(f"Analysed {index}/{len(rows)} pairs")

    train_mse = np.array([s["mse"] for s in stats if s["split"] == "train"])
    if train_mse.size < 3:
        raise ValueError("Need at least 3 train pairs to compute severity thresholds")
    thresholds = np.quantile(train_mse, [1 / 3, 2 / 3])
    labels = np.searchsorted(thresholds, [s["mse"] for s in stats], side="right")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "pair_statistics.csv", stats, PAIR_FIELDS)

    summary = []
    report = [
        "GoPro Large – EDA",
        f"Manifest: {MANIFEST.relative_to(ROOT)} ({len(load_manifest(None))} cặp)",
        f"Số cặp đã phân tích: {len(stats)}",
        "Kích thước ảnh: " + ", ".join(
            f"{w}x{h}: {n}" for (w, h), n in Counter((s["width"], s["height"]) for s in stats).items()
        ),
        f"Ngưỡng MSE (train, phân vị 1/3 và 2/3): {thresholds[0]:.6f}, {thresholds[1]:.6f}",
        "",
    ]
    for split in SPLITS:
        part = [s for s in stats if s["split"] == split]
        if not part:
            continue
        split_labels = Counter(int(l) for s, l in zip(stats, labels) if s["split"] == split)
        psnr = np.array([s["psnr_blur_vs_sharp"] for s in part])
        lap_blur = float(np.mean([s["lapvar_blur"] for s in part]))
        lap_sharp = float(np.mean([s["lapvar_sharp"] for s in part]))
        sequences = len({s["sequence"] for s in part})
        summary.append({
            "split": split, "pairs": len(part), "sequences": sequences,
            "psnr_mean": round(float(psnr.mean()), 3), "psnr_std": round(float(psnr.std()), 3),
            "psnr_min": round(float(psnr.min()), 3), "psnr_max": round(float(psnr.max()), 3),
            "lapvar_blur_mean": round(lap_blur, 6), "lapvar_sharp_mean": round(lap_sharp, 6),
            **{f"severity_{LEVELS[i]}": split_labels.get(i, 0) for i in range(len(LEVELS))},
        })
        report.append(
            f"[{split}] {len(part)} cặp, {sequences} sequence | "
            f"PSNR blur/sharp {psnr.mean():.2f} ± {psnr.std():.2f} dB "
            f"(min {psnr.min():.2f}, max {psnr.max():.2f}) | "
            f"LapVar blur {lap_blur:.5f} vs sharp {lap_sharp:.5f} | "
            + ", ".join(f"{LEVELS[i]}: {split_labels.get(i, 0)}" for i in range(len(LEVELS)))
        )
    write_csv(output / "dataset_summary.csv", summary, summary[0].keys())
    report += ["", f"Kết quả: {output}"]
    (output / "eda_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    plot_pairs_by_split(stats, output)
    plot_frames_per_sequence(stats, output)
    plot_psnr(stats, output)
    plot_laplacian(stats, output)
    plot_mse_thresholds(stats, thresholds, output)
    plot_samples(stats, labels, output)
    print("\n".join(report))


if __name__ == "__main__":
    main()
