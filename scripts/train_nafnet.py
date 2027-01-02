"""Train a NAFNet deblurrer on the GoPro dataset."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import torch
from tqdm import tqdm
functional = torch.nn.functional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import NAFNET_ARCHS, NAFNET_TRAIN_ARCH, NAFNET_TRAIN_OUTPUT

if __package__:
    from .gopro_dataset import build_gopro_dataloader
else:
    from gopro_dataset import build_gopro_dataloader


def make_model(
    device: torch.device, arch: str = NAFNET_TRAIN_ARCH
) -> torch.nn.Module:
    """Build a randomly initialised NAFNet with one of the layouts in config.py."""
    from models.algorithms.NAFNetarch import NAFNet

    if arch not in NAFNET_ARCHS:
        raise ValueError(f"Unknown NAFNet arch {arch!r}; use one of {sorted(NAFNET_ARCHS)}")
    return NAFNet(img_channel=3, **NAFNET_ARCHS[arch]).to(device)


def predict(model: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Run the model on any image size and return an output of the same size.

    The image is padded by reflection to the multiple the network needs (16 for
    four encoder levels), so NAFNet's own zero padding never adds a dark border.
    """
    multiple = getattr(model, "padder_size", 16)
    height, width = inputs.shape[-2:]
    pad_height = (-height) % multiple
    pad_width = (-width) % multiple
    if pad_height or pad_width:
        # Reflection needs the padding to be smaller than the image itself.
        fits = pad_height < height and pad_width < width
        inputs = functional.pad(
            inputs,
            (0, pad_width, 0, pad_height),
            mode="reflect" if fits else "replicate",
        )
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


def psnr_loss(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Negative PSNR averaged over the batch: PSNRLoss of the official NAFNet."""
    mse = (outputs - targets).square().mean(dim=(1, 2, 3))
    return 10 / math.log(10) * torch.log(mse + 1e-8).mean()


# Settings that define a run. They are stored in the "latest" checkpoint and
# restored by --resume, so a resumed run always continues the same schedule.
RUN_SETTINGS = (
    "arch",
    "epochs",
    "batch_size",
    "crop_size",
    "learning_rate",
    "min_learning_rate",
    "weight_decay",
    "grad_clip",
    "valid_every",
    "seed",
)
ADAMW_BETAS = (0.9, 0.9)

HISTORY_FIELDS = (
    "epoch",
    "step",
    "learning_rate",
    "train_psnr",
    "valid_l1",
    "valid_psnr",
    "skipped_steps",
    "elapsed_s",
    "finished_at",
    "saved_best",
)


def latest_path(best_path: Path) -> Path:
    return best_path.with_name(f"{best_path.stem}-latest{best_path.suffix}")


def save_checkpoint(state: dict[str, object], path: Path) -> None:
    """Write next to the target, then swap, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    for attempt in range(10):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:  # briefly locked by an antivirus scan on Windows
            if attempt == 9:
                raise
            time.sleep(1)


def write_history(
    path: Path, rows: list[dict[str, object]], blurred_psnr: float
) -> None:
    """Write the CSV and redraw the curve; a locked file must not stop training."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        plot_history(rows, path.with_suffix(".png"), blurred_psnr)
    except OSError as exc:
        print(f"Warning: could not update {path.name} ({exc}); retrying next epoch")


def plot_history(
    rows: list[dict[str, object]], plot_path: Path, blurred_psnr: float
) -> None:
    """Draw PSNR (with the blurred input as reference) and learning rate."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    validated = [row for row in rows if row["valid_psnr"] != ""]
    if not validated:
        return
    figure, (psnr_axis, rate_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    psnr_axis.plot(
        [row["epoch"] for row in rows],
        [float(row["train_psnr"]) for row in rows],
        color="#f47230",
        lw=1.4,
        label="Train (mảnh cắt ngẫu nhiên)",
    )
    psnr_axis.plot(
        [row["epoch"] for row in validated],
        [float(row["valid_psnr"]) for row in validated],
        color="#257de0",
        lw=2,
        marker="o",
        ms=4,
        label="Validation (ảnh đầy đủ)",
    )
    psnr_axis.axhline(
        blurred_psnr,
        color="#191919",
        ls="--",
        lw=1.2,
        label=f"Ảnh mờ validation, chưa khử mờ: {blurred_psnr:.2f} dB",
    )
    best = max(validated, key=lambda row: float(row["valid_psnr"]))
    psnr_axis.set_title(
        f"NAFNet: validation tốt nhất {float(best['valid_psnr']):.2f} dB "
        f"ở epoch {best['epoch']}",
        loc="left",
        fontweight="bold",
    )
    psnr_axis.set_ylabel("PSNR (dB)")
    rate_axis.plot(
        [row["epoch"] for row in rows],
        [float(row["learning_rate"]) for row in rows],
        color="#191919",
        lw=1.8,
    )
    rate_axis.set_yscale("log")
    rate_axis.set_ylabel("Learning rate")
    rate_axis.set_xlabel("Epoch")
    for axis in (psnr_axis, rate_axis):
        axis.grid(color="#e6e6e6")
        axis.spines[["top", "right"]].set_visible(False)
        axis.xaxis.get_major_locator().set_params(integer=True)
    # Below the plots, where it cannot cover the blurred-input line.
    figure.legend(frameon=False, loc="outside lower center", ncols=3)
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)


def select_device(name: str) -> torch.device:
    xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if name == "xpu" and not xpu_available:
        raise RuntimeError(
            "Intel GPU (xpu) was requested but is not available; install the "
            "PyTorch XPU build and the latest Intel graphics driver"
        )
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "xpu" if xpu_available else "cpu"
    return torch.device(name)


def train(args: argparse.Namespace) -> None:
    resumed: dict[str, object] | None = None
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Checkpoint to resume not found: {args.resume}")
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        if "optimizer" not in resumed:
            raise ValueError(
                f"{args.resume} has no optimizer state; --resume needs the "
                "'-latest.pth' file written during training"
            )
        for name in RUN_SETTINGS:
            setattr(args, name, resumed["settings"][name])
        args.output = args.resume.with_name(
            args.resume.name.replace("-latest", "", 1)
        )
    if args.crop_size % 16:
        raise ValueError("--crop-size must be divisible by 16 for NAFNet")
    best_path = args.output
    last_path = latest_path(best_path)
    history_path = args.history_dir / f"{best_path.stem}_history.csv"
    if resumed is None:
        for path in (best_path, last_path, history_path):
            if path.exists():
                raise ValueError(
                    f"Refusing to overwrite existing file: {path}. Choose another "
                    "name with --output, or continue that run with --resume."
                )

    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)

    train_loader = build_gopro_dataloader(
        "train",
        batch_size=args.batch_size,
        crop_size=args.crop_size,
        num_workers=args.num_workers,
        manifest_path=args.manifest,
        augment=True,
    )
    valid_loader = build_gopro_dataloader(
        "valid",
        batch_size=1,
        crop_size=None,
        num_workers=args.num_workers,
        manifest_path=args.manifest,
    )
    steps_per_epoch = len(train_loader)
    model = make_model(device, args.arch)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=ADAMW_BETAS,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * steps_per_epoch, eta_min=args.min_learning_rate
    )
    first_epoch = 1
    best_psnr = -math.inf
    history: list[dict[str, object]] = []
    if resumed is None:
        # The blurred input itself, scored exactly like the model.
        _, blurred_psnr = evaluate(torch.nn.Identity(), valid_loader, device)
    else:
        if resumed["steps_per_epoch"] != steps_per_epoch:
            raise ValueError(
                "The training split changed since this run started "
                f"({resumed['steps_per_epoch']} steps per epoch, now {steps_per_epoch})"
            )
        model.load_state_dict(resumed["params"], strict=True)
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        first_epoch = resumed["epoch"] + 1
        best_psnr = resumed["best_psnr"]
        blurred_psnr = resumed["blurred_psnr"]
        history = resumed["history"]
        resumed = None  # free the second copy of the weights

    settings = {name: getattr(args, name) for name in RUN_SETTINGS}
    last_epoch = args.epochs
    if args.stop_after_epochs > 0:
        last_epoch = min(last_epoch, first_epoch + args.stop_after_epochs - 1)
    print(f"Device: {device} | torch {torch.__version__}")
    print(f"Settings: {settings}, betas={ADAMW_BETAS}, loss=PSNRLoss")
    print(
        f"Training pairs: {len(train_loader.dataset)} | "
        f"validation pairs: {len(valid_loader.dataset)} | "
        f"total steps: {args.epochs * steps_per_epoch}"
    )
    print(f"Blurred validation input: {blurred_psnr:.2f} dB")
    print(f"Running epochs {first_epoch} to {last_epoch} of {args.epochs}")

    for epoch in range(first_epoch, last_epoch + 1):
        # One seed per epoch: a resumed run sees the same order, crops and flips.
        torch.manual_seed(args.seed + epoch)
        model.train()
        total_loss = 0.0
        skipped_steps = 0
        epoch_started = time.perf_counter()
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = psnr_loss(model(inputs), targets)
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
        if skipped_steps == steps_per_epoch:
            raise RuntimeError(
                f"Every step of epoch {epoch} gave a non-finite loss; training "
                f"stopped, {last_path.name} still holds the previous epoch"
            )

        train_psnr = -total_loss / (steps_per_epoch - skipped_steps)
        row: dict[str, object] = {
            "epoch": epoch,
            "step": epoch * steps_per_epoch,
            "learning_rate": f"{scheduler.get_last_lr()[0]:.3e}",
            "train_psnr": f"{train_psnr:.4f}",
            "valid_l1": "",
            "valid_psnr": "",
            "skipped_steps": skipped_steps,
            "saved_best": 0,
        }
        validate = epoch % args.valid_every == 0 or epoch in (last_epoch, args.epochs)
        message = f"Epoch {epoch}/{args.epochs} train_psnr={train_psnr:.2f} dB"
        if validate:
            valid_l1, valid_psnr = evaluate(model, valid_loader, device)
            row["valid_l1"] = f"{valid_l1:.6f}"
            row["valid_psnr"] = f"{valid_psnr:.4f}"
            message += (
                f" valid_psnr={valid_psnr:.2f} dB "
                f"({valid_psnr - blurred_psnr:+.2f} vs blurred)"
            )
            if valid_psnr > best_psnr:
                best_psnr = valid_psnr
                row["saved_best"] = 1
                save_checkpoint(
                    {
                        "params": model.state_dict(),
                        "arch": args.arch,
                        "epoch": epoch,
                        "valid_l1": valid_l1,
                        "valid_psnr": valid_psnr,
                    },
                    best_path,
                )
                message += " [best]"
        elapsed = time.perf_counter() - epoch_started
        row["elapsed_s"] = f"{elapsed:.1f}"
        row["finished_at"] = datetime.now().isoformat(timespec="seconds")
        history.append(row)
        save_checkpoint(
            {
                "params": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "steps_per_epoch": steps_per_epoch,
                "best_psnr": best_psnr,
                "blurred_psnr": blurred_psnr,
                "history": history,
                "settings": settings,
            },
            last_path,
        )
        write_history(history_path, history, blurred_psnr)
        average = sum(float(item["elapsed_s"]) for item in history) / len(history)
        remaining = timedelta(seconds=round(average * (args.epochs - epoch)))
        print(
            f"{message} lr={row['learning_rate']} skipped={skipped_steps} "
            f"elapsed={elapsed:.0f}s, full run needs about {remaining} more"
        )

    if last_epoch < args.epochs:
        print(
            "Stopped as requested. Continue with: "
            f"python scripts/train_nafnet.py --resume {last_path}"
        )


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
        default=NAFNET_TRAIN_OUTPUT,
        help="Best checkpoint of a new run; '<name>-latest.pth' is written beside it.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Continue an interrupted run from its '-latest.pth' file. The run "
        "settings are read from that file and the matching options are ignored.",
    )
    parser.add_argument(
        "--history-dir",
        type=Path,
        default=ROOT / "results",
        help="Folder for '<output name>_history.csv' and its curve.",
    )
    parser.add_argument(
        "--stop-after-epochs",
        type=int,
        default=0,
        help="Stop this session after N epochs without changing the learning-rate "
        "schedule; continue later with --resume. 0 runs to the end.",
    )
    parser.add_argument(
        "--arch",
        choices=sorted(NAFNET_ARCHS),
        default=NAFNET_TRAIN_ARCH,
        help="NAFNet block layout (see NAFNET_ARCHS in config.py).",
    )
    parser.add_argument("--epochs", type=int, default=208)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--min-learning-rate",
        type=float,
        default=1e-7,
        help="Final learning rate of the single per-step cosine schedule.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=0.01,
        help="Max gradient norm; 0 disables clipping.",
    )
    parser.add_argument(
        "--valid-every",
        type=int,
        default=4,
        help="Validate on the full-size validation images every N epochs.",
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
    for name in ("epochs", "batch_size", "crop_size", "valid_every", "num_threads"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    for name in (
        "num_workers", "stop_after_epochs", "grad_clip", "weight_decay", "min_learning_rate"
    ):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} cannot be negative")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    try:
        train(args)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
