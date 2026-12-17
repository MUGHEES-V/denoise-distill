"""denoise-distill photo.jpg --model student.onnx --out clean.png"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .tiling import DEFAULT_OVERLAP, DEFAULT_TILE, denoise_image


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="denoise-distill", description="Denoise a photo of any size with the ONNX student, on a processor.")
    ap.add_argument("photo")
    ap.add_argument("--model", required=True, help="the student, as an .onnx file")
    ap.add_argument("--out", required=True, help="where to write the result (.png, or .jpg for quality 95)")
    ap.add_argument("--tile", type=int, default=DEFAULT_TILE, help=f"tile side in pixels, a multiple of 8 (default {DEFAULT_TILE})")
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help=f"overlap between tiles, a multiple of 8 (default {DEFAULT_OVERLAP})")
    ap.add_argument("--threads", type=int, default=0, help="processor threads (default: let ONNX Runtime choose)")
    ap.add_argument("--no-dither", action="store_true", help="round to 8 bits without dither")
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code not in (0, None) else 0
    if not Path(args.photo).is_file() or not Path(args.model).is_file():
        print("the photo or the model file does not exist", file=sys.stderr)
        return 2
    try:
        from .infer import OnnxDenoiser
        from .tiling import check
        check(args.tile, args.overlap)
        with Image.open(args.photo) as im:
            icc = im.info.get("icc_profile")
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        out = denoise_image(rgb, OnnxDenoiser(args.model, args.threads), args.tile, args.overlap, dither=not args.no_dither)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    assert out.shape == rgb.shape
    save = {"quality": 95} if Path(args.out).suffix.lower() in (".jpg", ".jpeg") else {}
    Image.fromarray(out).save(args.out, icc_profile=icc, **save)
    print(f"{args.photo}: {rgb.shape[1]} x {rgb.shape[0]} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
