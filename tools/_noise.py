"""Realistic camera noise for clean photos, used for the demonstration pictures and the seam and banding tests.

Poisson (shot) plus Gaussian (read) noise in linear light, then the sRGB curve, 8 bits and one JPEG pass.
`peak` is the number of photons that fill the sensor at white: smaller means noisier.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image


def to_linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def add_noise(rgb: np.ndarray, peak: float = 200.0, read: float = 2.0, jpeg: int = 92, seed: int = 0) -> np.ndarray:
    """uint8 (h, w, 3) in and out."""
    rng = np.random.default_rng(seed)
    lin = to_linear(rgb.astype(np.float32) / 255.0)
    electrons = rng.poisson(lin * peak).astype(np.float32) + rng.normal(0.0, read, lin.shape).astype(np.float32)
    out = np.rint(to_srgb(electrons / peak) * 255.0).astype(np.uint8)
    if jpeg:
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, "JPEG", quality=jpeg)
        out = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    return out
