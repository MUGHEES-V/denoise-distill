"""Reading the SIDD pictures that tools/fetch_data.py put in a folder."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def frames(folder: Path, part: str) -> list[tuple[str, Path, Path | None]]:
    """(number, noisy path, clean path or None) for every frame of `train` or `tune`."""
    out = []
    for noisy in sorted((folder / part).glob("*_noisy.png")):
        clean = noisy.with_name(noisy.name.replace("_noisy", "_clean"))
        out.append((noisy.name.split("_")[0], noisy, clean if clean.exists() else None))
    return out


def cached(folder: Path, cache: Path, part: str) -> list[np.ndarray]:
    """The noisy frames as memory-mapped arrays, decoded once into `cache`."""
    cache.mkdir(parents=True, exist_ok=True)
    arrays = []
    for number, noisy, _ in frames(folder, part):
        npy = cache / f"{part}_{number}.npy"
        if not npy.exists():
            np.save(npy, read_rgb(noisy))
        arrays.append(np.load(npy, mmap_mode="r"))
    return arrays


def validation_blocks(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """The 1280 official SIDD validation blocks (256 x 256 x 3, uint8): (noisy, clean), in the official order."""
    import cv2
    import lmdb

    def read(sub: str) -> np.ndarray:
        root = folder / "val" / sub
        names = [line.split()[0][:-4] for line in (root / "meta_info.txt").read_text().splitlines() if line.strip()]
        names.sort(key=lambda s: int(s.rsplit("_", 1)[1]))
        env = lmdb.open(str(root), readonly=True, lock=False, readahead=False)
        out = np.zeros((len(names), 256, 256, 3), np.uint8)
        with env.begin() as txn:
            for i, name in enumerate(names):
                img = cv2.imdecode(np.frombuffer(txn.get(name.encode()), np.uint8), cv2.IMREAD_COLOR)
                out[i] = img[..., ::-1]
        return out

    return read("input_crops.lmdb"), read("gt_crops.lmdb")
