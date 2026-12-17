"""The held-out run: the 1280 SIDD validation blocks, eight credited photos with added noise, a dark ramp, odd sizes.

    python tools/evaluate.py --frames data --weights weights --runs runs/main runs/nogradient --photos <folder of the credited photos>

Run once, after tools/tune.py wrote results/tuning.json and tools/frozen.json was committed. Writes results/heldout.json
and refuses to run when that file exists. `--rehearsal` runs the same code on the 72 tuning crops and the sky photos
(other photos than the held-out ones) and writes results/rehearsal.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image

import _data
import _metrics
import _noise
import _run
from denoisedistill import cli
from denoisedistill.export import load_student
from denoisedistill.infer import OnnxDenoiser
from denoisedistill.student import count_parameters
from denoisedistill.teacher import Teacher
from denoisedistill.tiling import DEFAULT_OVERLAP, DEFAULT_TILE, denoise_float, denoise_image, to_uint8

ROOT = Path(__file__).resolve().parent.parent
SEAM_PHOTOS = ("room-a", "room-b", "room-c", "room-d", "room-e", "room-f", "frame-a", "house-a")
REHEARSAL_PHOTOS = ("grey-a", "grey-b", "house-c", "plate-a", "plate-b", "car-c")
SIZES = [(1, 1), (1, 7), (8, 8), (7, 13), (17, 9), (63, 65), (100, 37), (255, 257), (513, 255), (640, 481), (333, 1000), (1031, 777)]


def photo_piece(path: Path, side: int = 1280, short: int = 1600) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        scale = short / min(im.size)
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        left, top = (im.width - side) // 2, (im.height - side) // 2
        return np.asarray(im.crop((left, top, left + side, top + side)))


def blocks(noisy, clean, teacher_out, nlm_h, nets) -> dict:
    """Scores of every method on the validation blocks, with per-block PSNR kept."""
    ref = list(zip(noisy, clean))
    out = {}

    def add(name, batch, against_teacher=True):
        per = [_metrics.psnr(a, b) for a, b in zip(batch, clean)]
        entry = {"against_clean": {**_metrics.score(list(zip(batch, clean))), "psnr_per_block": per}}
        if against_teacher:
            entry["against_teacher"] = _metrics.score(list(zip(batch, teacher_out)))
        out[name] = entry

    out["noisy"] = {"against_clean": _metrics.score(ref)}
    add("nlm", np.stack([_run.nlm(n, nlm_h) for n in noisy]))
    add("teacher", teacher_out, against_teacher=False)
    for name, net in nets.items():
        add(name, _run.quantise(_run.run_float(net, noisy)))
        add(name + "_dither", _run.quantise(_run.run_float(net, noisy), dither=True))
    return out


def median_seconds(fn, repeats: int = 3, warm_up: bool = True) -> float:
    if warm_up:
        fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter(); fn(); times.append(time.perf_counter() - t)
    return statistics.median(times)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--runs", nargs=2, required=True, help="the main run, then the run without the gradient term")
    ap.add_argument("--photos", required=True)
    ap.add_argument("--teacher-onnx", required=True, help="the teacher at 512 x 512, made by tools/export_teacher.py")
    ap.add_argument("--rehearsal", action="store_true")
    args = ap.parse_args()
    out_path = ROOT / "results" / ("rehearsal.json" if args.rehearsal else "heldout.json")
    if out_path.exists() and not args.rehearsal:
        print(f"{out_path} exists: the held-out run has been made")
        return 1
    frozen = json.loads((Path(__file__).with_name("frozen.json")).read_text(encoding="utf-8"))
    assert (frozen["tile"], frozen["overlap"]) == (DEFAULT_TILE, DEFAULT_OVERLAP), "the defaults in the code are not the frozen ones"
    main_run, plain_run = (Path(r) for r in args.runs)
    nets = {"student": OnnxDenoiser(main_run / "student.onnx", 8), "student_no_gradient": OnnxDenoiser(plain_run / "student.onnx", 8)}
    result: dict = {"frozen": frozen, "processor": platform.processor(), "onnxruntime": onnxruntime.__version__}

    # 1 and 2: validation blocks
    noisy, clean = _run.tune_crops(Path(args.frames)) if args.rehearsal else _data.validation_blocks(Path(args.frames))
    names = REHEARSAL_PHOTOS if args.rehearsal else SEAM_PHOTOS
    first, second = ("grey-a", "plate-a") if args.rehearsal else ("room-a", "room-b")
    teacher = Teacher(args.weights)
    teacher_out = _run.quantise(_run.run_float(teacher.denoise_float, noisy))
    result["blocks"] = {"count": len(noisy), **blocks(noisy, clean, teacher_out, frozen["nlm_h"], nets)}
    print("blocks done", flush=True)

    # 3: files, parameters, CPU time
    size = {"student_onnx_bytes": (main_run / "student.onnx").stat().st_size,
            "student_parameters": count_parameters(load_student(main_run / "student.pt")),
            "teacher_pth_bytes": (Path(args.weights) / "scunet_color_real_psnr.pth").stat().st_size,
            "teacher_onnx_512_bytes": Path(args.teacher_onnx).stat().st_size,
            "teacher_parameters": sum(p.numel() for p in teacher.net.parameters())}
    photo = photo_piece(Path(args.photos) / f"{first}.jpg", 1280)
    big = np.asarray(Image.fromarray(photo).resize((1920, 1080), Image.LANCZOS))
    big = _noise.add_noise(big, peak=100, seed=5)
    timing = {"photo": "1920 x 1080", "tile": DEFAULT_TILE, "overlap": DEFAULT_OVERLAP}
    for threads in (8, 1):
        s_net, t_net = OnnxDenoiser(main_run / "student.onnx", threads), OnnxDenoiser(args.teacher_onnx, threads)
        timing[f"student_{threads}_threads"] = median_seconds(lambda: denoise_image(big, s_net))
        timing[f"teacher_{threads}_threads"] = median_seconds(lambda: denoise_image(big, t_net), repeats=3 if threads == 8 else 1, warm_up=threads == 8)
        print("timing", threads, timing, flush=True)
    result["size"], result["timing"] = size, timing

    # 4: seams
    seams = []
    s_net = OnnxDenoiser(main_run / "student.onnx", 8)
    for i, name in enumerate(names):
        img = _noise.add_noise(photo_piece(Path(args.photos) / f"{name}.jpg"), peak=100, read=2.0, jpeg=92, seed=100 + i).astype(np.float32) / 255.0
        d = np.abs(denoise_float(img, s_net) - s_net(img)) * 255
        seams.append({"photo": name, "mean_levels": float(d.mean()), "p999_levels": float(np.percentile(d, 99.9)), "max_levels": float(d.max())})
    result["seams"] = seams

    # 5: banding on a dark ramp, at several noise levels (None = no noise at all)
    ramp = np.tile(np.linspace(40, 52, 1536, dtype=np.float32)[None, :, None], (512, 1, 3))
    banding = []
    for peak in (None, 6400, 1600, 400, 100):
        x = ramp / 255.0 if peak is None else _noise.add_noise(ramp, peak=peak, read=2.0, jpeg=0, seed=9).astype(np.float32) / 255.0
        flt = denoise_float(x, s_net)
        row = {"peak": peak, "residual_std_levels": float((flt * 255 - ramp).std())}
        for name, dith in (("without_dither", False), ("with_dither", True)):
            q = to_uint8(flt, dither=dith).astype(np.float64)
            row[name] = float(np.sqrt(np.mean((q - np.clip(flt, 0, 1) * 255).mean(axis=0) ** 2)))
        banding.append(row)
    result["banding"] = banding

    # 6: sizes
    rng = np.random.default_rng(1)
    sizes = []
    for h, w in SIZES:
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        sizes.append({"input": [h, w], "output": list(denoise_image(img, s_net).shape[:2])})
    cli_runs = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base = photo_piece(Path(args.photos) / f"{second}.jpg", 640)[:481, :333]
        Image.fromarray(base).save(tmp / "a.png")
        Image.fromarray(base).save(tmp / "b.jpg")
        side = Image.fromarray(base); exif = side.getexif(); exif[0x0112] = 6; side.save(tmp / "c.jpg", exif=exif)
        for src, want in (("a.png", (481, 333)), ("b.jpg", (481, 333)), ("c.jpg", (333, 481))):
            code = cli.main([str(tmp / src), "--model", str(main_run / "student.onnx"), "--out", str(tmp / ("o_" + src))])
            got = Image.open(tmp / ("o_" + src)).size[::-1]
            cli_runs.append({"file": src, "exit_code": code, "expected": list(want), "output": list(got)})
    result["sizes"], result["cli"] = sizes, cli_runs

    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("written", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
