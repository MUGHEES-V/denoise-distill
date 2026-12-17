"""Make the pictures in media/ from the finished run.

    python tools/demo.py --photos <folder of the credited photos> --frames data --weights weights --run runs/main --out media

media/denoise.jpg   credited interiors with added noise: noisy, teacher, student, at full size
media/sidd.jpg      real SIDD validation blocks: the block at the median student PSNR among blocks whose clean picture has a
                    mean level of 80 or more (the median of all blocks is nearly black), and the block where the student falls
                    furthest behind the teacher (chosen by these rules, not by eye), against the clean block
media/texture.jpg   the failure: fine texture in a credited photo, before noise, noisy, teacher, student
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import _data
import _metrics
import _noise
import _run
from denoisedistill.infer import OnnxDenoiser
from denoisedistill.teacher import Teacher
from denoisedistill.tiling import denoise_float, denoise_image, to_uint8
from evaluate import photo_piece

ROOT = Path(__file__).resolve().parent.parent
LABEL = 22


def sheet(rows: list[list[tuple[np.ndarray, str]]]) -> Image.Image:
    w = max(sum(p.shape[1] for p, _ in r) for r in rows)
    h = sum(max(p.shape[0] for p, _ in r) + LABEL for r in rows)
    out = Image.new("RGB", (w, h), (255, 255, 255))
    draw, y = ImageDraw.Draw(out), 0
    for r in rows:
        x = 0
        for pic, text in r:
            draw.text((x + 4, y + 4), text, fill=(0, 0, 0))
            out.paste(Image.fromarray(pic), (x, y + LABEL))
            x += pic.shape[1]
        y += max(p.shape[0] for p, _ in r) + LABEL
    return out


def save(img: Image.Image, path: Path) -> None:
    for q in (90, 85, 80, 75, 70, 65, 60):
        img.save(path, "JPEG", quality=q, optimize=True)
        if path.stat().st_size < 480_000:
            break
    print(path, img.size, path.stat().st_size // 1000, "kB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for n in ("photos", "frames", "weights", "run", "out"):
        ap.add_argument(f"--{n}", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    student, teacher = OnnxDenoiser(Path(args.run) / "student.onnx", 8), Teacher(args.weights)

    def three(clean: np.ndarray, seed: int, box: tuple[int, int, int, int], peak: float = 100.0):
        noisy = _noise.add_noise(clean, peak=peak, read=2.0, jpeg=92, seed=seed)
        x0, y0, x1, y1 = box
        tea = to_uint8(teacher.denoise_float(noisy.astype(np.float32) / 255.0), dither=False)
        stu = denoise_image(noisy, student)
        return [a[y0:y1, x0:x1] for a in (clean, noisy, tea, stu)]

    # 1. two interiors
    rows = []
    for name, seed, box in (("room-d", 11, (300, 200, 660, 470)), ("frame-a", 12, (500, 300, 860, 570))):
        clean, noisy, tea, stu = three(photo_piece(Path(args.photos) / f"{name}.jpg", 1280), seed, box)
        rows.append([(noisy, f"{name}: noisy"), (tea, "teacher"), (stu, "student")])
    save(sheet(rows), out / "denoise.jpg")

    # 2. real SIDD blocks
    result = json.loads((ROOT / "results" / "heldout.json").read_text(encoding="utf-8"))["blocks"]
    s = np.array(result["student"]["against_clean"]["psnr_per_block"])
    t = np.array(result["teacher"]["against_clean"]["psnr_per_block"])
    noisy_b, clean_b = _data.validation_blocks(Path(args.frames))
    bright = np.flatnonzero(clean_b.reshape(len(clean_b), -1).mean(axis=1) >= 80)
    median_block, worst_block = int(bright[np.argsort(s[bright])[len(bright) // 2]]), int(np.argmax(t - s))
    rows = []
    for label, i in ((f"median of the {len(bright)} brighter blocks", median_block), ("largest loss against the teacher", worst_block)):
        n, c = noisy_b[i], clean_b[i]
        tea = to_uint8(teacher.denoise_float(n.astype(np.float32) / 255.0), dither=False)
        stu = denoise_image(n, student, dither=False)
        rows.append([(n, f"block {i}: noisy {_metrics.psnr(n, c):.1f} dB"), (tea, f"teacher {_metrics.psnr(tea, c):.1f}"),
                     (stu, f"student {_metrics.psnr(stu, c):.1f}"), (c, "clean")])
    save(sheet(rows), out / "sidd.jpg")

    # 3. the failure: fine texture (the grain of rough-sawn wood, and the speckle of glazed tiles)
    rows = []
    for name, seed, box in (("frame-a", 13, (400, 800, 680, 1000)), ("room-f", 14, (480, 230, 760, 430))):
        clean, noisy, tea, stu = three(photo_piece(Path(args.photos) / f"{name}.jpg", 1280), seed, box)
        rows.append([(clean, f"{name} before noise"), (noisy, "noisy"), (tea, "teacher"), (stu, "student")])
    save(sheet(rows), out / "texture.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
