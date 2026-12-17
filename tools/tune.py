"""Everything that is chosen or checked on the tuning side (9 frames of physical scenes 009 and 010, 72 crops of 256 x 256).

    python tools/tune.py --frames data --weights weights --runs runs/main runs/nogradient

Writes results/tuning.json. It reads no validation block.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import _data
import _metrics
import _run
from denoisedistill.export import export_onnx, load_student
from denoisedistill.infer import OnnxDenoiser
from denoisedistill.student import count_parameters
from denoisedistill.teacher import Teacher
from denoisedistill.tiling import denoise_float

ROOT = Path(__file__).resolve().parent.parent
STRENGTHS = (3, 5, 7, 9, 12, 15, 20)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    noisy, clean = _run.tune_crops(Path(args.frames))
    out: dict = {"crops": int(len(noisy)), "frames": len(_data.frames(Path(args.frames), "tune"))}
    pairs = lambda batch: list(zip(batch, clean))
    out["noisy"] = _metrics.score(pairs(noisy))

    out["nlm"] = {str(h): _metrics.score(pairs(np.stack([_run.nlm(n, h) for n in noisy]))) for h in STRENGTHS}
    out["nlm_best"] = max(STRENGTHS, key=lambda h: out["nlm"][str(h)]["psnr"])

    teacher = Teacher(args.weights)
    t_half = _run.quantise(_run.run_float(teacher.denoise_float, noisy))
    out["teacher"] = _metrics.score(pairs(t_half))
    full = Teacher(args.weights, half=False)
    t_full = _run.run_float(full.denoise_float, noisy)
    out["teacher_half_against_full"] = {"mean_abs_levels": float(np.abs(_run.run_float(teacher.denoise_float, noisy) - t_full).mean() * 255),
                                        "max_abs_levels": float(np.abs(_run.run_float(teacher.denoise_float, noisy) - t_full).max() * 255)}
    out["students"] = {}
    for run in args.runs:
        run = Path(run)
        model = load_student(run / "student.pt")
        onnx = run / "student.onnx"
        export_onnx(model, onnx)
        net = OnnxDenoiser(onnx, threads=8)
        s = _run.quantise(_run.run_float(net, noisy))
        out["students"][run.name] = {"parameters": count_parameters(model), "onnx_bytes": onnx.stat().st_size,
                                     "against_clean": _metrics.score(pairs(s)), "against_teacher": _metrics.score(list(zip(s, t_half)))}

    # seams: a real noisy tuning frame, 1536 x 1536, in one pass against tiles
    first = out["students"][Path(args.runs[0]).name]
    net = OnnxDenoiser(Path(args.runs[0]) / "student.onnx", threads=8)
    frame = _data.read_rgb(_data.frames(Path(args.frames), "tune")[0][1])[:1536, :1536].astype(np.float32) / 255.0
    whole = net(frame)
    out["seams"] = {}
    for tile, overlap in ((256, 16), (256, 32), (256, 64), (512, 16), (512, 32), (512, 64)):
        d = np.abs(denoise_float(frame, net, tile, overlap) - whole) * 255
        out["seams"][f"{tile}/{overlap}"] = {"mean_abs_levels": float(d.mean()), "max_abs_levels": float(d.max())}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "tuning.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in out.items() if k != "nlm"}, indent=1))
    print("nlm", {h: round(v["psnr"], 2) for h, v in out["nlm"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
