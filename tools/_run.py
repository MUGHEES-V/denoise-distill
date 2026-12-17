"""Shared helpers for the tuning and evaluation scripts."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import _data
from denoisedistill.tiling import denoise_float, to_uint8


def tune_crops(frames: Path, per_frame: int = 8, size: int = 256, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Random crops of the tuning frames: (noisy, clean), each (n, size, size, 3) uint8."""
    rng = np.random.default_rng(seed)
    noisy, clean = [], []
    for _, n_path, c_path in _data.frames(frames, "tune"):
        n, c = _data.read_rgb(n_path), _data.read_rgb(c_path)
        for _ in range(per_frame):
            y, x = rng.integers(n.shape[0] - size + 1), rng.integers(n.shape[1] - size + 1)
            noisy.append(n[y:y + size, x:x + size]); clean.append(c[y:y + size, x:x + size])
    return np.stack(noisy), np.stack(clean)


def nlm(img: np.ndarray, h: float) -> np.ndarray:
    """OpenCV fast non-local means for colour pictures; the strength is the same for luminance and colour."""
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def run_float(net, batch: np.ndarray, tile: int = 512, overlap: int = 64) -> np.ndarray:
    return np.stack([denoise_float(b.astype(np.float32) / 255.0, net, tile, overlap) for b in batch])


def quantise(batch: np.ndarray, dither: bool = False) -> np.ndarray:
    return np.stack([to_uint8(b, dither) for b in batch])
