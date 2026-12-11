"""Streamlit interface for NAFNet restoration and Random Forest blur analysis."""

from __future__ import annotations

import io
import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st
import torch
from PIL import Image

from config import NAFNET_CHECKPOINT_PATH, RANDOM_FOREST_CHECKPOINT_PATH
from scripts.evaluate_deblurring import image_metrics, load_nafnet, predict_nafnet
from src.blur_classifier import load_blur_classifier, predict_blur_severity


st.set_page_config(page_title="GoPro Image Deblurring", page_icon="🖼️", layout="wide")
st.title("Khử mờ ảnh GoPro")
st.write(
    "NAFNet khôi phục ảnh bị mờ; Random Forest ước lượng mức độ mờ nhẹ, "
    "trung bình hoặc nặng."
)


@st.cache_resource
def get_nafnet(checkpoint_path: str, checkpoint_mtime: float, device_name: str):
    return load_nafnet(
        Path(checkpoint_path),
        torch.device(device_name),
    )


@st.cache_resource
def get_random_forest(checkpoint_path: str, checkpoint_mtime: float):
    return load_blur_classifier(checkpoint_path)


if not NAFNET_CHECKPOINT_PATH.is_file():
    st.warning(
        "Chưa có checkpoint NAFNet. Huấn luyện bằng "
        "`python scripts\\train_nafnet.py` trước khi khử mờ."
    )
if not RANDOM_FOREST_CHECKPOINT_PATH.is_file():
    st.info(
        "Chưa có checkpoint Random Forest. Có thể huấn luyện bằng "
        "`python scripts\\train_blur_classifier.py`; app vẫn chạy NAFNet."
    )

uploaded_blur = st.file_uploader(
    "Chọn ảnh RGB bị mờ", type=("png", "jpg", "jpeg")
)
uploaded_sharp = st.file_uploader(
    "Ảnh rõ tham chiếu để tính PSNR/SSIM (không bắt buộc)",
    type=("png", "jpg", "jpeg"),
)

if st.button(
    "Khử mờ bằng NAFNet",
    type="primary",
    disabled=uploaded_blur is None or not NAFNET_CHECKPOINT_PATH.is_file(),
):
    with Image.open(uploaded_blur) as source:
        blur_image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_nafnet(
        str(NAFNET_CHECKPOINT_PATH),
        NAFNET_CHECKPOINT_PATH.stat().st_mtime,
        device.type,
    )

    start = time.perf_counter()
    restored = predict_nafnet(model, blur_image, device)
    elapsed = time.perf_counter() - start

    blur_column, restored_column = st.columns(2)
    blur_column.image(blur_image, caption="Ảnh mờ đầu vào", use_container_width=True)
    restored_column.image(
        restored, caption="Ảnh khôi phục NAFNet", use_container_width=True
    )
    st.write(f"**Thiết bị:** {device} · **Thời gian:** {elapsed:.3f} giây")

    if RANDOM_FOREST_CHECKPOINT_PATH.is_file():
        classifier = get_random_forest(
            str(RANDOM_FOREST_CHECKPOINT_PATH),
            RANDOM_FOREST_CHECKPOINT_PATH.stat().st_mtime,
        )
        level, confidence = predict_blur_severity(blur_image, classifier)
        st.metric("Mức độ mờ (Random Forest)", level)
        st.caption(f"Độ tin cậy dự đoán: {confidence:.1%}")

    if uploaded_sharp is not None:
        with Image.open(uploaded_sharp) as source:
            sharp_image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        if sharp_image.shape != restored.shape:
            st.error("Ảnh tham chiếu và ảnh khôi phục phải có cùng kích thước.")
        else:
            psnr, ssim = image_metrics(restored, sharp_image)
            metric_columns = st.columns(2)
            metric_columns[0].metric("PSNR", f"{psnr:.3f} dB")
            metric_columns[1].metric("SSIM", f"{ssim:.4f}")
            st.image(sharp_image, caption="Ảnh rõ tham chiếu", use_container_width=True)

    buffer = io.BytesIO()
    Image.fromarray(np.round(np.clip(restored, 0, 1) * 255).astype(np.uint8)).save(
        buffer, format="PNG"
    )
    st.download_button(
        "Tải ảnh đã khử mờ",
        data=buffer.getvalue(),
        file_name="nafnet_restored.png",
        mime="image/png",
    )
