"""Produces the same face crop for every model from LFW deep-funneled images.

The deep-funneled set already centers and aligns faces (Huang et al., 2012), so
no extra landmark alignment is required. For fairness, all three models
are evaluated on the **same center crop**:

    - Full image is 250×250
    - The central face region is about 125×125 pixels (center crop)
    - We rescale that to the size the model expects

The point of this module is to keep differences in preprocessing from
showing up in the scores; every comparison is made on the same visual content.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class CropConfig:
    """Center-crop ratio; 0.5 is reasonable for LFW deep-funneled (125×125 → ~face)."""

    crop_ratio: float = 0.5


def load_bgr(path: str | Path) -> np.ndarray:
    """Load an image in BGR (the cv2 standard)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Image could not be read: {path}")
    return img


def center_crop(img: np.ndarray, ratio: float = 0.5) -> np.ndarray:
    """Return the center square crop of the image."""
    h, w = img.shape[:2]
    side = int(min(h, w) * ratio)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return img[y0:y0 + side, x0:x0 + side]


def aligned_face(
    path: str | Path,
    out_size: int = 160,
    config: CropConfig = CropConfig(),
) -> np.ndarray:
    """Return an aligned, BGR, square face crop from an LFW image.

    Args:
        path: image path
        out_size: model input size (FaceNet=160, ArcFace=112, VGG-Face=224)
        config: crop-ratio parameters
    """
    img = load_bgr(path)
    crop = center_crop(img, config.crop_ratio)
    if out_size > 0 and (crop.shape[0] != out_size or crop.shape[1] != out_size):
        crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return crop
