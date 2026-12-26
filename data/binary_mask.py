"""Strict binary masks and Unicode-safe lossless image decoding."""
from pathlib import Path

import cv2
import numpy as np


def read_png(path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = np.fromfile(path, np.uint8)
    image = cv2.imdecode(data, flags) if data.size else None
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def binary(mask: np.ndarray) -> np.ndarray:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or not mask.size or mask.dtype.kind not in "buif":
        raise ValueError("Expected a nonempty numeric 2D mask")
    peak = mask.max()
    if peak not in (0, 1, 255) or not ((mask == 0) | (mask == peak)).all():
        raise ValueError("Expected finite bool, 0/1 or 0/255 mask")
    return mask != 0


def read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    mask = binary(read_png(path))
    if mask.shape != shape:
        raise ValueError(f"{path}: mask {mask.shape} vs image {shape}")
    return mask.astype(np.uint8)

