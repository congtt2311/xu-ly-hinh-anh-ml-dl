"""Train a NAFNet deblurrer on the GoPro dataset."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
functional = torch.nn.functional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __package__:
    from .gopro_dataset import build_gopro_dataloader
else:
    from gopro_dataset import build_gopro_dataloader


def make_model(device: torch.device) -> torch.nn.Module:
    from models.algorithms.nafnet_arch import NAFNet

    return NAFNet(
        img_channel=3,
        width=32,
        middle_blk_num=12,
        enc_blk_nums=[2, 2, 4, 8],
        dec_blk_nums=[2, 2, 2, 2],
    ).to(device)


def predict(model: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    height, width = inputs.shape[-2:]
    pad_height = (-height) % 8
    pad_width = (-width) % 8
    if pad_height or pad_width:
        inputs = functional.pad(inputs, (0, pad_width, 0, pad_height), mode="reflect")
    return model(inputs)[..., :height, :width]


def evaluate(
    model: torch.nn.Module, loader: torch.utils.data.DataLoader, device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    with torch.inference_mode():
        for batch in loader:
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)
            outputs = predict(model, inputs).clamp(0, 1)
            total_loss += functional.l1_loss(outputs, targets).item()
            mse = functional.mse_loss(outputs, targets).item()
            total_psnr += math.inf if mse == 0 else 10 * math.log10(1 / mse)
    count = len(loader)
    return total_loss / count, total_psnr / count


HISTORY_FIELDS = (
    "run_started",
    "epoch",
    "train_l1",
    "valid_l1",
    "valid_psnr",
    "learning_rate",
    "skipped_steps",
    "elapsed_s",
    "saved",
)


def append_history(path: Path, row: dict[str, object]) -> None:
    """Append one epoch to the training-history CSV, writing a header if new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=HISTORY_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def plot_history(
    history_path: Path,
    plot_path: Path,
    run_started: str,
    epoch_offset: int = 0,
    first_run_number: int = 1,
) -> None:
    """Draw every run in the history CSV as one continuous training lineage.

    Each run continues from the best checkpoint of the run before it, so a run
    starts at the cumulative epoch of that checkpoint. A run that never saved a
    checkpoint is an abandoned branch: it is drawn in grey and the next run
    starts from the same point. ``run_started`` marks the run in progress.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    with history_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        return
    runs: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        runs.setdefault(row["run_started"], []).append(row)

    line_colour, loss_colour, branch_colour = "#257de0", "#f47230", "#b0b0b0"
    figure, (loss_axis, psnr_axis) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, constrained_layout=True
    )
    offset = epoch_offset
    run_number = first_run_number
    best: tuple[float, float] | None = None
    for index, (started, run_rows) in enumerate(runs.items()):
        run_rows.sort(key=lambda row: int(row["epoch"]))
        saved_epochs = [int(row["epoch"]) for row in run_rows if row["saved"] == "1"]
        kept = bool(saved_epochs) or started == run_started
        x = [offset + int(row["epoch"]) for row in run_rows]
        psnr = [float(row["valid_psnr"]) for row in run_rows]
        loss = [float(row["train_l1"]) for row in run_rows]
        style = {} if kept else {"linestyle": "--", "alpha": 0.8}
        psnr_axis.plot(x, psnr, color=line_colour if kept else branch_colour, lw=1.8, **style)
        loss_axis.plot(x, loss, color=loss_colour if kept else branch_colour, lw=1.8, **style)
        saved_x = [xi for xi, row in zip(x, run_rows) if row["saved"] == "1"]
        saved_y = [yi for yi, row in zip(psnr, run_rows) if row["saved"] == "1"]
        psnr_axis.scatter(saved_x, saved_y, s=22, color=line_colour, zorder=3)
        for xi, yi in zip(saved_x, saved_y):
            if best is None or yi > best[1]:
                best = (xi, yi)
        start_lr = float(run_rows[0]["learning_rate"])
        label = f"Lần {run_number}" if kept else "Thử (bỏ)"
        for axis in (loss_axis, psnr_axis):
            axis.axvline(offset + 0.5, color="#cccccc", lw=1, ls=":")
        psnr_axis.annotate(
            f"{label}\nlr {start_lr:.1e}",
            (offset + 0.8, 1.0 if kept else 0.86),
            xycoords=("data", "axes fraction"),
            va="top",
            fontsize=8,
            color="#555555",
        )
        if kept and started != run_started:
            offset += max(saved_epochs)
            run_number += 1
        elif kept:
            run_number += 1

    if best is not None:
        psnr_axis.annotate(
            f"tốt nhất {best[1]:.2f} dB",
            best,
            textcoords="offset points",
            xytext=(-30, 22),
            ha="right",
            fontsize=9,
            color="#191919",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.8},
        )
    loss_axis.set_ylabel("Train L1")
    loss_axis.set_title(
        "Lịch sử huấn luyện NAFNet: gộp các lần chạy, epoch tích lũy theo chuỗi checkpoint",
        loc="left",
        fontweight="bold",
    )
    psnr_axis.set_ylabel("Validation PSNR (dB)")
    psnr_axis.set_xlabel(
        "Epoch tích lũy" + (f" ({epoch_offset} epoch đầu không có trong file lịch sử)" if epoch_offset else "")
    )
    for axis in (loss_axis, psnr_axis):
        axis.grid(color="#e6e6e6")
        axis.spines[["top", "right"]].set_visible(False)
        axis.xaxis.get_major_locator().set_params(integer=True)
    psnr_axis.set_ylim(top=psnr_axis.get_ylim()[1] + 0.12)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)


def train(args: argparse.Namespace) -> None:
    if args.crop_size % 8:
        raise ValueError("--crop-size must be divisible by 8 for NAFNet")
    xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.device == "xpu" and not xpu_available:
        raise RuntimeError(
            "Intel GPU (xpu) was requested but is not available; install the "
            "PyTorch XPU build and the latest Intel graphics driver"
        )
    if args.device == "auto":
        device_name = (
            "cuda" if torch.cuda.is_available() else "xpu" if xpu_available else "cpu"
        )
    else:
        device_name = args.device
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(args.num_threads)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_loader = build_gopro_dataloader(
        "train",
        batch_size=args.batch_size,
        crop_size=args.crop_size,
        num_workers=args.num_workers,
        manifest_path=args.manifest,
    )
    valid_loader = build_gopro_dataloader(
        "valid",
        batch_size=1,
        crop_size=None,
        num_workers=args.num_workers,
        manifest_path=args.manifest,
    )
    model = make_model(device)
    best_psnr = -math.inf
    if args.init_weights is not None:
        if not args.init_weights.is_file():
            raise FileNotFoundError(f"Initial weights not found: {args.init_weights}")
        checkpoint = torch.load(args.init_weights, map_location=device, weights_only=True)
        state = checkpoint.get("params", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state, strict=True)
        if isinstance(checkpoint, dict) and "valid_psnr" in checkpoint:
            best_psnr = float(checkpoint["valid_psnr"])
        print(
            f"Initialised from {args.init_weights}"
            + (f" (valid_psnr={best_psnr:.2f} dB)" if best_psnr > -math.inf else "")
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(train_loader), eta_min=args.min_learning_rate
    )
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_started = datetime.now().isoformat(timespec="seconds")
    epochs_without_gain = 0

    print(f"Device: {device}")
    print(f"Training pairs: {len(train_loader.dataset)}")
    print(f"Validation pairs: {len(valid_loader.dataset)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        skipped_steps = 0
        epoch_started = time.perf_counter()
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = functional.l1_loss(model(inputs), targets)
            if not torch.isfinite(loss):
                skipped_steps += 1
                scheduler.step()
                continue
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        validation_loss, validation_psnr = evaluate(model, valid_loader, device)
        training_loss = total_loss / max(1, len(train_loader) - skipped_steps)
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_l1={training_loss:.6f} "
            f"valid_l1={validation_loss:.6f} "
            f"valid_psnr={validation_psnr:.2f} dB "
            f"lr={scheduler.get_last_lr()[0]:.2e} "
            f"skipped={skipped_steps} "
            f"elapsed={time.perf_counter() - epoch_started:.1f}s"
        )
        saved = validation_psnr > best_psnr
        if validation_psnr > best_psnr + args.min_delta:
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1
        if saved:
            best_psnr = validation_psnr
            torch.save(
                {
                    "params": model.state_dict(),
                    "epoch": epoch,
                    "valid_l1": validation_loss,
                    "valid_psnr": validation_psnr,
                },
                output_path,
            )
            print(f"Saved best checkpoint: {output_path}")
        append_history(
            args.history,
            {
                "run_started": run_started,
                "epoch": epoch,
                "train_l1": f"{training_loss:.6f}",
                "valid_l1": f"{validation_loss:.6f}",
                "valid_psnr": f"{validation_psnr:.4f}",
                "learning_rate": f"{scheduler.get_last_lr()[0]:.3e}",
                "skipped_steps": skipped_steps,
                "elapsed_s": f"{time.perf_counter() - epoch_started:.1f}",
                "saved": int(saved),
            },
        )
        plot_history(
            args.history,
            args.history.with_suffix(".png"),
            run_started,
            epoch_offset=args.history_epoch_offset,
            first_run_number=args.history_first_run,
        )
        if args.patience > 0 and epochs_without_gain >= args.patience:
            print(
                f"Early stopping: valid_psnr has not improved by more than "
                f"{args.min_delta} dB for {args.patience} epochs "
                f"(best {best_psnr:.2f} dB)."
            )
            break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "processed" / "gopro_manifest.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "weights" / "NAFNet-GoPro-width32.pth",
    )
    parser.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        help="Checkpoint to start from; its valid_psnr becomes the score to beat.",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=ROOT / "results" / "nafnet_training_history.csv",
        help="CSV that receives one row per epoch; a .png curve is drawn beside it.",
    )
    parser.add_argument(
        "--history-epoch-offset",
        type=int,
        default=0,
        help="Epochs trained before the first run in --history, for the cumulative plot.",
    )
    parser.add_argument(
        "--history-first-run",
        type=int,
        default=1,
        help="Number shown for the first run in --history on the plot.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Stop after this many epochs without a valid_psnr gain; 0 disables.",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.05,
        help="Smallest valid_psnr gain in dB that resets the patience counter.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument(
        "--min-learning-rate",
        type=float,
        default=1e-7,
        help="Final learning rate of the per-step cosine schedule.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=0.01,
        help="Max gradient norm; 0 disables clipping.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=min(4, torch.get_num_threads()),
        help="CPU worker threads (default: up to 4).",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "xpu"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    if args.num_threads < 1:
        parser.error("--num-threads must be at least 1")
    if args.patience < 0:
        parser.error("--patience cannot be negative")
    if args.min_delta < 0:
        parser.error("--min-delta cannot be negative")
    if args.grad_clip < 0:
        parser.error("--grad-clip cannot be negative")
    if args.min_learning_rate < 0:
        parser.error("--min-learning-rate cannot be negative")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    try:
        train(args)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
