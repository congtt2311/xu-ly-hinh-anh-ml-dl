"""Evaluate NAFNet restoration and Random Forest blur classification on GoPro."""

from __future__ import annotations

import argparse
import csv
import html
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from config import (
    NAFNET_ARCHS,
    NAFNET_CHECKPOINT_ARCH,
    NAFNET_CHECKPOINT_PATH,
    RESULTS_PATH,
)
from scripts.gopro_dataset import GoProDeblurDataset
from src.blur_classifier import (
    BLUR_LEVELS,
    degradation_score,
    load_blur_classifier,
    predict_blur_severity,
    severity_labels,
)


DEFAULT_NAFNET_CHECKPOINT = NAFNET_CHECKPOINT_PATH
DEFAULT_RF_CHECKPOINT = (
    ROOT / "checkpoints" / "random_forest_blur_classifier.joblib"
)
DEFAULT_OUTPUT = RESULTS_PATH / "gopro_test_metrics.csv"
DEFAULT_DEMO_OUTPUT = RESULTS_PATH / "demo"
RESULT_FIELDS = (
    "model",
    "sequence",
    "filename",
    "psnr_db",
    "ssim",
    "ssim_nafnet3d",
    "ssim_wang",
    "inference_ms",
    "true_blur_level",
    "predicted_blur_level",
    "confidence",
)
SUMMARY_FIELDS = (
    "model",
    "images",
    "mean_psnr_db",
    "mean_ssim",
    "mean_ssim_nafnet3d",
    "mean_ssim_wang",
    "mean_inference_ms",
    "accuracy",
    "macro_f1",
)


def image_metrics(prediction: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Return PSNR and scikit-image's default SSIM (7x7 uniform window).

    This SSIM is kept so new results stay comparable with the older CSV files.
    Use ssim_nafnet3d when comparing with the numbers published for NAFNet.
    """
    from skimage.metrics import structural_similarity

    prediction = np.clip(prediction, 0, 1).astype(np.float32)
    target = np.clip(target, 0, 1).astype(np.float32)
    mse = float(np.mean((prediction - target) ** 2))
    psnr = math.inf if mse == 0 else 10 * math.log10(1 / mse)
    ssim = float(
        structural_similarity(target, prediction, channel_axis=-1, data_range=1.0)
    )
    return psnr, ssim


def ssim_wang(prediction: np.ndarray, target: np.ndarray) -> float:
    """SSIM of Wang et al. (2004): 11x11 Gaussian window, averaged over channels."""
    from skimage.metrics import structural_similarity

    return float(
        structural_similarity(
            np.clip(target, 0, 1).astype(np.float64),
            np.clip(prediction, 0, 1).astype(np.float64),
            channel_axis=-1,
            data_range=1.0,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


def ssim_nafnet3d(prediction: np.ndarray, target: np.ndarray) -> float:
    """SSIM as computed by the official NAFNet code (basicsr calculate_ssim).

    The 11x11x11 Gaussian window also slides across the colour channels, with
    replicated borders, so the score is higher than the per-channel SSIM.
    """
    from scipy.ndimage import correlate1d

    offsets = np.arange(11) - 5
    kernel = np.exp(-(offsets**2) / (2 * 1.5**2))
    kernel /= kernel.sum()

    def smooth(values: np.ndarray) -> np.ndarray:
        for axis in range(3):
            values = correlate1d(values, kernel, axis=axis, mode="nearest")
        return values

    first = np.clip(prediction, 0, 1).astype(np.float64)
    second = np.clip(target, 0, 1).astype(np.float64)
    mean_1, mean_2 = smooth(first), smooth(second)
    variance_1 = smooth(first**2) - mean_1**2
    variance_2 = smooth(second**2) - mean_2**2
    covariance = smooth(first * second) - mean_1 * mean_2
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mean_1 * mean_2 + c1) * (2 * covariance + c2)) / (
        (mean_1**2 + mean_2**2 + c1) * (variance_1 + variance_2 + c2)
    )
    return float(ssim_map.mean())


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_uri()


def save_demo_image(image: np.ndarray, output_path: Path) -> None:
    pixels = np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(output_path)


def write_demo_gallery(
    samples: list[dict[str, Any]], output_dir: Path
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    sections = []
    for sample in samples:
        cards = []
        for card in sample["cards"]:
            metrics = ""
            if "psnr_db" in card:
                metrics = (
                    f"<p>PSNR: {card['psnr_db']:.3f} dB · "
                    f"SSIM: {card['ssim']:.4f}</p>"
                )
            cards.append(
                "<article>"
                f"<h3>{html.escape(card['label'])}</h3>"
                f"<img src=\"images/{html.escape(card['image'], quote=True)}\" "
                f"alt=\"{html.escape(card['label'], quote=True)}\" loading=\"lazy\">"
                f"{metrics}</article>"
            )
        severity = sample.get("blur_severity")
        severity_text = (
            f"<p>Mức độ mờ (Random Forest): {html.escape(severity)}</p>"
            if severity
            else ""
        )
        title = html.escape(f"{sample['sequence']} · {sample['filename']}")
        sections.append(
            f"<section><h2>{title}</h2>{severity_text}<div class=\"grid\">"
            f"{''.join(cards)}</div></section>"
        )

    page = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Demo khử mờ ảnh GoPro</title>
<style>
body{{margin:0;background:#f3f6fb;color:#172033;font:16px/1.5 Arial,sans-serif}}
main{{max-width:1180px;margin:auto;padding:32px 20px}}
header,section{{background:#fff;border:1px solid #dfe6f0;border-radius:16px;
padding:22px;margin-bottom:20px}}
h1{{margin:0 0 8px;color:#12366b}} h2{{font-size:18px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}}
article{{min-width:0}} h3{{font-size:15px;margin:0 0 8px}}
img{{display:block;width:100%;height:auto;border-radius:9px;background:#e8edf5}}
p{{color:#53627a;font-size:14px;margin:7px 0 0}}
.note{{color:#53627a}}
</style>
</head>
<body><main>
<header><h1>Demo khử mờ ảnh GoPro</h1>
<p class="note">NAFNet khôi phục ảnh; Random Forest phân loại mức độ mờ.
Chỉ số PSNR/SSIM được tính cho ảnh khôi phục so với ảnh rõ tham chiếu.</p></header>
{''.join(sections)}
</main></body></html>
"""
    page_path = output_dir / "index.html"
    page_path.write_text(page, encoding="utf-8")
    return page_path


def load_nafnet(
    checkpoint_path: Path,
    device: torch.device,
    arch: str = NAFNET_CHECKPOINT_ARCH,
) -> torch.nn.Module:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"NAFNet checkpoint not found: {checkpoint_path}. "
            "Train it first with scripts/train_nafnet.py."
        )
    from scripts.train_nafnet import make_model

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        state = checkpoint.get("params", checkpoint.get("state_dict", checkpoint))
    else:
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
    model = make_model(device, arch)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(
            f"{checkpoint_path} does not match the {arch!r} layout; "
            f"choose another --arch from {sorted(NAFNET_ARCHS)}"
        ) from error
    model.eval()
    return model


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work so inference timings are accurate."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu":
        torch.xpu.synchronize(device)


def resolve_device(requested: str, need_accelerator: bool = True) -> torch.device:
    xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
    if need_accelerator and requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if need_accelerator and requested == "xpu" and not xpu_available:
        raise RuntimeError(
            "Intel GPU (xpu) was requested but is not available; install the "
            "PyTorch XPU build and the latest Intel graphics driver"
        )
    if requested == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "xpu" if xpu_available else "cpu"
        )
    return torch.device(requested)


def predict_nafnet(
    model: torch.nn.Module, image: np.ndarray, device: torch.device
) -> np.ndarray:
    from scripts.train_nafnet import predict

    tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
    with torch.inference_mode():
        output = predict(model, tensor).clamp(0, 1)
    synchronize(device)
    return output[0].permute(1, 2, 0).cpu().numpy()


def evaluate(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    run_nafnet = args.method in {"both", "nafnet"}
    run_random_forest = args.method in {"both", "random_forest"}
    device = resolve_device(args.device, need_accelerator=run_nafnet)
    print(f"Device: {device}")
    dataset = GoProDeblurDataset("test", manifest_path=args.manifest)
    if args.limit is not None:
        dataset.rows = dataset.rows[: args.limit]

    nafnet = (
        load_nafnet(args.nafnet_checkpoint, device, args.arch) if run_nafnet else None
    )
    classifier = (
        load_blur_classifier(args.random_forest_checkpoint)
        if run_random_forest
        else None
    )

    demo_samples: list[dict[str, Any]] = []
    demo_images_dir = args.demo_output / "images"
    if args.demo:
        demo_images_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    inference_times: dict[str, list[float]] = {"nafnet": [], "random_forest": []}

    for index in range(len(dataset)):
        sample = dataset[index]
        blurred = sample["input"].permute(1, 2, 0).numpy()
        sharp = sample["target"].permute(1, 2, 0).numpy()
        demo_sample: dict[str, Any] | None = None
        if args.demo:
            stem = f"sample_{index + 1:03d}"
            save_demo_image(blurred, demo_images_dir / f"{stem}_blur.png")
            save_demo_image(sharp, demo_images_dir / f"{stem}_sharp.png")
            demo_sample = {
                "sequence": sample["sequence"],
                "filename": sample["filename"],
                "cards": [
                    {"label": "Ảnh mờ đầu vào", "image": f"{stem}_blur.png"}
                ],
            }

        if nafnet is not None:
            synchronize(device)
            start = time.perf_counter()
            restored = predict_nafnet(nafnet, blurred, device)
            elapsed = time.perf_counter() - start
            psnr, ssim = image_metrics(restored, sharp)
            inference_times["nafnet"].append(elapsed * 1000)
            results.append(
                {
                    "model": "nafnet",
                    "sequence": sample["sequence"],
                    "filename": sample["filename"],
                    "psnr_db": psnr,
                    "ssim": ssim,
                    "ssim_nafnet3d": ssim_nafnet3d(restored, sharp),
                    "ssim_wang": ssim_wang(restored, sharp),
                    "inference_ms": elapsed * 1000,
                    "true_blur_level": "",
                    "predicted_blur_level": "",
                    "confidence": "",
                }
            )
            if demo_sample is not None:
                save_demo_image(restored, demo_images_dir / f"{stem}_nafnet.png")
                demo_sample["cards"].append(
                    {
                        "label": "NAFNet · ảnh khôi phục",
                        "image": f"{stem}_nafnet.png",
                        "psnr_db": psnr,
                        "ssim": ssim,
                    }
                )

        if classifier is not None:
            start = time.perf_counter()
            predicted_level, confidence = predict_blur_severity(blurred, classifier)
            elapsed = time.perf_counter() - start
            true_index = int(
                severity_labels(
                    np.array([degradation_score(blurred, sharp)]),
                    np.asarray(classifier["thresholds"]),
                )[0]
            )
            predicted_index = BLUR_LEVELS.index(predicted_level)
            true_labels.append(true_index)
            predicted_labels.append(predicted_index)
            inference_times["random_forest"].append(elapsed * 1000)
            results.append(
                {
                    "model": "random_forest",
                    "sequence": sample["sequence"],
                    "filename": sample["filename"],
                    "psnr_db": "",
                    "ssim": "",
                    "inference_ms": elapsed * 1000,
                    "true_blur_level": BLUR_LEVELS[true_index],
                    "predicted_blur_level": predicted_level,
                    "confidence": confidence,
                }
            )
            if demo_sample is not None:
                demo_sample["blur_severity"] = (
                    f"{predicted_level} (độ tin cậy {confidence:.1%})"
                )

        if demo_sample is not None:
            demo_sample["cards"].append(
                {"label": "Ảnh rõ tham chiếu", "image": f"{stem}_sharp.png"}
            )
            demo_samples.append(demo_sample)
        if (index + 1) % args.log_every == 0 or index + 1 == len(dataset):
            print(f"Evaluated {index + 1}/{len(dataset)} test images")

    summaries: list[dict[str, Any]] = []
    if classifier is not None:
        from sklearn.metrics import accuracy_score, f1_score

    if nafnet is not None:
        nafnet_rows = [row for row in results if row["model"] == "nafnet"]
        summaries.append(
            {
                "model": "nafnet",
                "images": len(nafnet_rows),
                "mean_psnr_db": float(np.mean([row["psnr_db"] for row in nafnet_rows])),
                "mean_ssim": float(np.mean([row["ssim"] for row in nafnet_rows])),
                "mean_ssim_nafnet3d": float(
                    np.mean([row["ssim_nafnet3d"] for row in nafnet_rows])
                ),
                "mean_ssim_wang": float(
                    np.mean([row["ssim_wang"] for row in nafnet_rows])
                ),
                "mean_inference_ms": float(np.mean(inference_times["nafnet"])),
                "accuracy": "",
                "macro_f1": "",
            }
        )
    if classifier is not None:
        summaries.append(
            {
                "model": "random_forest",
                "images": len(true_labels),
                "mean_psnr_db": "",
                "mean_ssim": "",
                "mean_inference_ms": float(np.mean(inference_times["random_forest"])),
                "accuracy": float(accuracy_score(true_labels, predicted_labels)),
                "macro_f1": float(
                    f1_score(
                        true_labels,
                        predicted_labels,
                        labels=np.arange(len(BLUR_LEVELS)),
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        )
    if args.demo:
        page_path = write_demo_gallery(demo_samples, args.demo_output)
        print(f"Demo gallery: {display_path(page_path)}")
    return results, summaries


def write_results(
    results: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_path.with_name(f"{output_path.stem}_summary.csv")
    for path, rows, fields in (
        (output_path, results, RESULT_FIELDS),
        (summary_path, summaries, SUMMARY_FIELDS),
    ):
        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"Per-image results: {display_path(output_path)}")
    print(f"Summary: {display_path(summary_path)}")
    for row in summaries:
        if row["model"] == "nafnet":
            print(
                f"NAFNet: PSNR={row['mean_psnr_db']:.3f} dB, "
                f"SSIM={row['mean_ssim']:.4f} (scikit-image default), "
                f"{row['mean_ssim_nafnet3d']:.4f} (NAFNet 3D), "
                f"{row['mean_ssim_wang']:.4f} (Wang), "
                f"time={row['mean_inference_ms']:.2f} ms/image"
            )
        else:
            print(
                f"Random Forest: accuracy={row['accuracy']:.4f}, "
                f"macro-F1={row['macro_f1']:.4f}, "
                f"time={row['mean_inference_ms']:.2f} ms/image"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("both", "nafnet", "random_forest"),
        default="both",
        help="Methods to run; NAFNet restores images and Random Forest classifies blur.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Save a visual gallery for the selected test images.",
    )
    parser.add_argument(
        "--demo-output",
        type=Path,
        default=DEFAULT_DEMO_OUTPUT,
        help="Directory for demo images and the generated HTML gallery.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "processed" / "gopro_manifest.csv",
    )
    parser.add_argument(
        "--nafnet-checkpoint",
        "--checkpoint",
        dest="nafnet_checkpoint",
        type=Path,
        default=DEFAULT_NAFNET_CHECKPOINT,
    )
    parser.add_argument(
        "--arch",
        choices=sorted(NAFNET_ARCHS),
        default=NAFNET_CHECKPOINT_ARCH,
        help="Block layout of the NAFNet checkpoint (see NAFNET_ARCHS in config.py).",
    )
    parser.add_argument(
        "--random-forest-checkpoint",
        type=Path,
        default=DEFAULT_RF_CHECKPOINT,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "xpu"), default="auto"
    )
    parser.add_argument(
        "--limit", type=int, help="Evaluate only the first N test images."
    )
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.log_every < 1:
        parser.error("--log-every must be at least 1")
    try:
        results, summaries = evaluate(args)
        write_results(results, summaries, args.output)
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
