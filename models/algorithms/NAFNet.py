import argparse
import sys
from pathlib import Path

import numpy as np
import torch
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
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import NAFNET_ARCHS, NAFNET_CHECKPOINT_ARCH, NAFNET_CHECKPOINT_PATH
from scripts.train_nafnet import make_model, predict


class NAFNetDeblurrer:
    def __init__(
        self,
        weights_path: str,
        use_gpu: bool = True,
        arch: str = NAFNET_CHECKPOINT_ARCH,
    ) -> None:
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file trọng số tại: {weights_path}")

        self.device = torch.device(
            "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        )
        print(f"[INFO] Khởi tạo NAFNet trên thiết bị: {self.device.type.upper()}")

        self.model = make_model(self.device, arch)

        print(f"[INFO] Đang tải trọng số từ: {weights_path}")
        try:
            checkpoint = torch.load(
                weights_path, map_location=self.device, weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(weights_path, map_location=self.device)

        if "params" in checkpoint:
            self.model.load_state_dict(checkpoint["params"], strict=True)
        else:
            self.model.load_state_dict(checkpoint, strict=True)

        self.model.eval()
        print("[INFO] Tải mô hình NAFNet thành công!")

    def deblur_image(self, image_path: str, output_path: str) -> np.ndarray:
        try:
            with Image.open(image_path) as source:
                img = np.asarray(source.convert("RGB"), dtype=np.uint8)
        except (OSError, ValueError) as error:
            raise ValueError(f"Không thể đọc ảnh tại: {image_path}") from error

        img_tensor = (
            torch.from_numpy(img.transpose(2, 0, 1).copy())
            .float()
            .div_(255.0)
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.inference_mode():
            output_tensor = predict(self.model, img_tensor)

        restored = (
            output_tensor[0]
            .permute(1, 2, 0)
            .cpu()
            .numpy()
            .clip(0, 1)
        )
        output_pixels = np.round(restored * 255).astype(np.uint8)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            Image.fromarray(output_pixels).save(output_path)
        except OSError as error:
            raise OSError(f"Không thể lưu ảnh khử mờ tại: {output_path}") from error

        print(f"[INFO] Đã lưu ảnh khử mờ tại: {output_path}")
        return output_pixels


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run NAFNet on one blurry image.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=NAFNET_CHECKPOINT_PATH,
    )
    parser.add_argument(
        "--arch",
        choices=sorted(NAFNET_ARCHS),
        default=NAFNET_CHECKPOINT_ARCH,
        help="Block layout of the checkpoint (see NAFNET_ARCHS in config.py).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Blurry image to restore (defaults to a GoPro test image).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "nafnet_output" / "restored.png",
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input image not found: {args.input}")
    deblurrer = NAFNetDeblurrer(
        str(args.weights), use_gpu=not args.cpu, arch=args.arch
    )
    deblurrer.deblur_image(str(args.input), str(args.output))
