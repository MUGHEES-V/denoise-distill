"""After the held-out run: how the student does on noise that is not the training noise.

    python tools/shift.py --photos <folder of the credited photos> --weights weights --run runs/main

The eight credited photos (1280 x 1280 pieces) get synthetic noise (`tools/_noise.py`: independent Poisson and Gaussian noise
per colour channel in linear light, then JPEG 92) at three strengths, and also with no noise at all. The photos are the "clean" reference, so their own
small noise is in the reference. Writes results/shift.json. This is not part of the pre-registered run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _metrics
import _noise
import _run
from denoisedistill.infer import OnnxDenoiser
from denoisedistill.teacher import Teacher
from denoisedistill.tiling import denoise_float, to_uint8
from evaluate import SEAM_PHOTOS, photo_piece

ROOT = Path(__file__).resolve().parent.parent
PEAKS = (None, 100, 400, 1600)          # None: the photo itself, with no noise added


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for n in ("photos", "weights", "run"):
        ap.add_argument(f"--{n}", required=True)
    args = ap.parse_args()
    student, teacher = OnnxDenoiser(Path(args.run) / "student.onnx", 8), Teacher(args.weights)
    rows = []
    for peak in PEAKS:
        for i, name in enumerate(SEAM_PHOTOS):
            clean = photo_piece(Path(args.photos) / f"{name}.jpg")
            noisy = clean if peak is None else _noise.add_noise(clean, peak=peak, read=2.0, jpeg=92, seed=200 + i)
            out = {"noisy": noisy, "nlm": _run.nlm(noisy, 15),
                   "teacher": to_uint8(teacher.denoise_float(noisy.astype(np.float32) / 255.0), False),
                   "student": to_uint8(denoise_float(noisy.astype(np.float32) / 255.0, student), False)}
            rows.append({"peak": peak, "photo": name, **{k: {"psnr": _metrics.psnr(v, clean), "ssim": _metrics.ssim(v, clean)} for k, v in out.items()}})
            print(peak, name, {k: round(v["psnr"], 2) for k, v in rows[-1].items() if isinstance(v, dict)}, flush=True)
    (ROOT / "results" / "shift.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
