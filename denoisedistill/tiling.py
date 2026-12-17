"""Run a network over a photo of any size in overlapping tiles, blend them with feathered edges, and quantise with dither.

Only NumPy is needed. The network is any function from a float32 picture (h, w, 3), 0 to 1, to one of the same shape,
where h and w are multiples of 8.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

DIVISOR = 8
DEFAULT_TILE = 512
DEFAULT_OVERLAP = 64
Network = Callable[[np.ndarray], np.ndarray]


def pad_to_multiple(img: np.ndarray, multiple: int = DIVISOR) -> np.ndarray:
    """Pad bottom and right by mirroring, so that height and width are multiples of `multiple`."""
    h, w = img.shape[:2]
    ph, pw = -h % multiple, -w % multiple
    if ph == 0 and pw == 0:
        return img
    return np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="symmetric")


def starts(n: int, tile: int, overlap: int) -> list[int]:
    """Where the tiles begin along one side of length n. The last tile is moved back to end exactly at n."""
    if n <= tile:
        return [0]
    out = list(range(0, n - tile, tile - overlap))
    return out + [n - tile]


def tile_boxes(h: int, w: int, tile: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """(y0, y1, x0, x1) for every tile of an h x w picture."""
    th, tw = min(tile, h), min(tile, w)
    return [(y, y + th, x, x + tw) for y in starts(h, tile, overlap) for x in starts(w, tile, overlap)]


def ramp(length: int, n: int, begin: int, overlap: int) -> np.ndarray:
    """Weights along one side of a tile: they rise over `overlap` samples where another tile is underneath."""
    weight = np.ones(length, dtype=np.float32)
    ramp_up = (np.arange(overlap, dtype=np.float32) + 1.0) / (overlap + 1.0)
    k = min(overlap, length)
    if begin > 0:
        weight[:k] = ramp_up[:k]
    if begin + length < n:
        weight[length - k:] = np.minimum(weight[length - k:], ramp_up[::-1][overlap - k:])
    return weight


def check(tile: int, overlap: int) -> None:
    if tile % DIVISOR or tile <= 0:
        raise ValueError(f"tile must be a positive multiple of {DIVISOR}, got {tile}")
    if overlap % DIVISOR or not 0 <= overlap < tile:
        raise ValueError(f"overlap must be a multiple of {DIVISOR} and smaller than the tile, got {overlap}")


def denoise_float(img: np.ndarray, net: Network, tile: int = DEFAULT_TILE, overlap: int = DEFAULT_OVERLAP) -> np.ndarray:
    """Float32 result, 0 to 1 (not clipped), the same height and width as `img` (h, w, 3, float32, 0 to 1)."""
    check(tile, overlap)
    if img.ndim != 3 or img.shape[2] != 3 or img.shape[0] < 1 or img.shape[1] < 1:
        raise ValueError(f"expected a picture of shape (h, w, 3), got {img.shape}")
    h, w = img.shape[:2]
    big = pad_to_multiple(img.astype(np.float32, copy=False))
    H, W = big.shape[:2]
    total = np.zeros((H, W, 3), np.float32)
    weights = np.zeros((H, W, 1), np.float32)
    for y0, y1, x0, x1 in tile_boxes(H, W, tile, overlap):
        out = net(np.ascontiguousarray(big[y0:y1, x0:x1]))
        if out.shape != (y1 - y0, x1 - x0, 3):
            raise ValueError(f"the network returned {out.shape} for a tile of {(y1 - y0, x1 - x0, 3)}")
        win = ramp(y1 - y0, H, y0, overlap)[:, None, None] * ramp(x1 - x0, W, x0, overlap)[None, :, None]
        total[y0:y1, x0:x1] += out * win
        weights[y0:y1, x0:x1] += win
    return (total / weights)[:h, :w]


def to_uint8(x: np.ndarray, dither: bool = True, seed: int = 0) -> np.ndarray:
    """Quantise 0 to 1 floats to 8 bits. With dither, triangular noise of one level is added first, so smooth gradients
    do not break into steps. The noise is fixed by `seed`."""
    v = np.clip(np.nan_to_num(x, nan=0.0), 0.0, 1.0) * 255.0
    if dither:
        rng = np.random.default_rng(seed)
        v = v + (rng.random(v.shape, dtype=np.float32) - rng.random(v.shape, dtype=np.float32))
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)


def denoise_image(img: np.ndarray, net: Network, tile: int = DEFAULT_TILE, overlap: int = DEFAULT_OVERLAP, dither: bool = True, seed: int = 0) -> np.ndarray:
    """uint8 (h, w, 3) in, uint8 (h, w, 3) out, always the same size."""
    if img.dtype != np.uint8:
        raise ValueError("expected a uint8 picture")
    return to_uint8(denoise_float(img.astype(np.float32) / 255.0, net, tile, overlap), dither, seed)
