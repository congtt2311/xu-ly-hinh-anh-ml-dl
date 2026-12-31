"""Shared utilities for the GoPro deblurring project.

Submodules:
    dataset          -- GoPro blur/sharp pair discovery and the PyTorch Dataset.
    metrics          -- PSNR / SSIM evaluation helpers.
    blur_classifier  -- Blur features and Random Forest severity inference.
    report           -- Multi-page HTML report generation.

Names are imported lazily so that importing one submodule (for example
``src.report``) does not pull in heavy dependencies such as torch or cv2.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "GoProDataset": "dataset",
    "find_image_pairs": "dataset",
    "read_image": "dataset",
    "calculate_psnr": "metrics",
    "calculate_ssim": "metrics",
    "evaluate_metrics": "metrics",
    "BLUR_LEVELS": "blur_classifier",
    "FEATURE_NAMES": "blur_classifier",
    "extract_blur_features": "blur_classifier",
    "degradation_score": "blur_classifier",
    "severity_labels": "blur_classifier",
    "load_blur_classifier": "blur_classifier",
    "predict_blur_severity": "blur_classifier",
    "generate_multipage_report": "report",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
