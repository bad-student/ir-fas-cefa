"""Shared lightweight IR preprocessing utilities (PyTorch- and ONNX-free)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def apply_foreground_clahe(
    ir_gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    fg_thresh: int = 5,
) -> np.ndarray:
    """Apply CLAHE safely on IR face crops that may have pure-black cutout borders.

    On datasets like CASIA-SURF where faces are tightly masked with black (0)
    backgrounds, filling background pixels with the foreground median before
    CLAHE prevents harsh border halos, then restores the black background.
    """
    if ir_gray.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {ir_gray.shape}")
    img_u8 = ir_gray if ir_gray.dtype == np.uint8 else np.clip(ir_gray, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    fg_mask = img_u8 > fg_thresh
    if fg_mask.any() and not fg_mask.all():
        fg_fill = int(round(float(np.median(img_u8[fg_mask]))))
        filled = np.where(fg_mask, img_u8, np.uint8(fg_fill))
        enhanced = clahe.apply(filled)
        return np.where(fg_mask, enhanced, np.uint8(0))
    return clahe.apply(img_u8)
