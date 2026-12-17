"""PSNR and SSIM on 8-bit pictures."""
from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def score(pairs) -> dict:
    """Mean PSNR and SSIM over (a, b) pairs of uint8 pictures. PSNR is the mean of per-picture values."""
    p, s = zip(*[(psnr(a, b), ssim(a, b)) for a, b in pairs])
    return {"psnr": float(np.mean(p)), "ssim": float(np.mean(s)), "n": len(p)}
