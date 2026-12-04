import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__:
    from .nafnet_arch import NAFNet
else:
    sys.path.insert(0, str(PROJECT_ROOT))
    from models.algorithms.nafnet_arch import NAFNet


class NAFNetDeblurrer:
    def __init__(self, weights_path: str, use_gpu: bool = True) -> None:
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Không tìm thấy file trọng số tại: {weights_path}")

        self.device = torch.device(
            "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        )
        print(f"[INFO] Khởi tạo NAFNet trên thiết bị: {self.device.type.upper()}")

        self.model = NAFNet(
            img_channel=3,
            width=32,
            middle_blk_num=12,
            enc_blk_nums=[2, 2, 4, 8],
            dec_blk_nums=[2, 2, 2, 2],
        ).to(self.device)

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
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Không thể đọc ảnh tại: {image_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = (
            torch.from_numpy(img.transpose(2, 0, 1).copy())
            .float()
            .div_(255.0)
            .unsqueeze(0)
            .to(self.device)
        )
        height, width = img_tensor.shape[-2:]
        pad_height = (-height) % 8
        pad_width = (-width) % 8
        if pad_height or pad_width:
            img_tensor = torch.nn.functional.pad(
                img_tensor, (0, pad_width, 0, pad_height), mode="reflect"
            )

        with torch.inference_mode():
            output_tensor = self.model(img_tensor)[..., :height, :width]

        restored = (
            output_tensor[0]
            .permute(1, 2, 0)
            .cpu()
            .numpy()
            .clip(0, 1)
        )
        output_img = cv2.cvtColor(
            np.round(restored * 255).astype(np.uint8), cv2.COLOR_RGB2BGR
        )
        output_directory = os.path.dirname(output_path)
        if output_directory:
            os.makedirs(output_directory, exist_ok=True)
        if not cv2.imwrite(output_path, output_img):
            raise OSError(f"Không thể lưu ảnh khử mờ tại: {output_path}")

        print(f"[INFO] Đã lưu ảnh khử mờ tại: {output_path}")
        return cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run NAFNet on one blurry image.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "weights" / "NAFNet-GoPro-width32.pth",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "nafnet_output" / "restored.png",
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input image not found: {args.input}")
    deblurrer = NAFNetDeblurrer(str(args.weights), use_gpu=not args.cpu)
    deblurrer.deblur_image(str(args.input), str(args.output))
