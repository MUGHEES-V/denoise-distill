"""Drawn pictures and a stand-in network for the tests."""
from __future__ import annotations

import numpy as np


def picture(h: int, w: int, seed: int = 0) -> np.ndarray:
    """A smooth colour ramp with a bright square and some texture, uint8."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([40 + 160 * x / max(w - 1, 1), 40 + 160 * y / max(h - 1, 1), np.full((h, w), 90, np.float32)], axis=2)
    img[h // 3:h // 2 + 1, w // 3:w // 2 + 1] = 230
    img += np.random.default_rng(seed).normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def invert(tile: np.ndarray) -> np.ndarray:
    """A network that acts on each pixel alone: tiling cannot change what it does."""
    return 1.0 - tile


def identity(tile: np.ndarray) -> np.ndarray:
    return tile.copy()
