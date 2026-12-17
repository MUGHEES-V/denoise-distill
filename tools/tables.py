"""Print the README's tables and the pass marks from results/heldout.json and results/tuning.json, so that no figure is typed by hand.

    python tools/tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROWS = [("noisy", "Noisy input"), ("nlm", "Non-local means, strength {h}"), ("teacher", "Teacher (SCUNet)"),
        ("student", "Student"), ("student_dither", "Student, with dither"), ("student_no_gradient", "Student, no gradient term"),
        ("student_no_gradient_dither", "Student, no gradient term, with dither")]


def marks(r: dict) -> list[tuple[str, bool, str]]:
    b, t, s = r["blocks"], r["timing"], r["seams"]
    stairs = [x for x in r["banding"] if x["without_dither"] >= 0.1]
    gap = b["teacher"]["against_clean"]["psnr"] - b["student"]["against_clean"]["psnr"]
    out = [("0 the teacher beats the noisy input by 1.0 dB", b["teacher"]["against_clean"]["psnr"] - b["noisy"]["against_clean"]["psnr"] >= 1.0,
            f"{b['teacher']['against_clean']['psnr'] - b['noisy']['against_clean']['psnr']:.2f} dB"),
           ("1 student at most 1.0 dB below the teacher", gap <= 1.0, f"{gap:.2f} dB"),
           ("2 student 0.5 dB above non-local means, SSIM higher",
            b["student"]["against_clean"]["psnr"] - b["nlm"]["against_clean"]["psnr"] >= 0.5 and b["student"]["against_clean"]["ssim"] > b["nlm"]["against_clean"]["ssim"],
            f"{b['student']['against_clean']['psnr'] - b['nlm']['against_clean']['psnr']:.2f} dB, SSIM {b['student']['against_clean']['ssim'] - b['nlm']['against_clean']['ssim']:+.4f}"),
           ("3 at least 10 times faster, 8 threads", t["teacher_8_threads"] / t["student_8_threads"] >= 10,
            f"{t['teacher_8_threads'] / t['student_8_threads']:.0f} times"),
           ("4 seams: 99.9th percentile difference at most 2.0 levels, mean at most 0.05, on every photo",
            all(x["p999_levels"] <= 2.0 and x["mean_levels"] <= 0.05 for x in s),
            f"99.9th percentile up to {max(x['p999_levels'] for x in s):.2f}, mean up to {max(x['mean_levels'] for x in s):.3f}, largest single value {max(x['max_levels'] for x in s):.2f}"),
           ("5 on every ramp with a visible staircase (score 0.1 or more), dither lowers the score at least 3 times, and there is such a ramp",
            bool(stairs) and all(x["without_dither"] >= 3 * x["with_dither"] for x in stairs),
            f"{len(stairs)} such ramps, " + ", ".join(f"{x['without_dither'] / x['with_dither']:.1f} times" for x in stairs)),
           ("6 output size equals input size in 12 of 12 sizes and 3 of 3 command line runs",
            all(x["input"] == x["output"] for x in r["sizes"]) and all(c["exit_code"] == 0 and c["expected"] == c["output"] for c in r["cli"]),
            f"{sum(x['input'] == x['output'] for x in r['sizes'])} of {len(r['sizes'])}, {sum(c['expected'] == c['output'] for c in r['cli'])} of {len(r['cli'])}")]
    return out


def first_written(r: dict) -> list[tuple[str, bool, str]]:
    """Marks 4 and 5 as they were written before the rehearsal (the others did not change)."""
    s = r["seams"]
    over = sum(x["max_levels"] > 2.0 for x in s)
    hundred = next(x for x in r["banding"] if x["peak"] == 100)
    return [("4 as first written: largest difference at most 2.0 levels and mean at most 0.05, on every photo",
             all(x["max_levels"] <= 2.0 and x["mean_levels"] <= 0.05 for x in s),
             f"largest {max(x['max_levels'] for x in s):.2f}, over 2.0 on {over} of {len(s)} photos"),
            ("5 as first written: on the 100-photon ramp, the score without dither is at least 3 times the score with it",
             hundred["without_dither"] >= 3 * hundred["with_dither"],
             f"{hundred['without_dither']:.3f} without, {hundred['with_dither']:.3f} with")]


def main() -> int:
    import sys
    which = "rehearsal.json" if "--rehearsal" in sys.argv else "heldout.json"
    r = json.loads((ROOT / "results" / which).read_text(encoding="utf-8"))
    tune = json.loads((ROOT / "results" / "tuning.json").read_text(encoding="utf-8"))
    b = r["blocks"]
    print(f"{b['count']} validation blocks of 256 x 256\n")
    print("| Method | PSNR against clean | SSIM against clean | PSNR against teacher | SSIM against teacher |\n|---|---|---|---|---|")
    for key, name in ROWS:
        v = b[key]
        c, t = v["against_clean"], v.get("against_teacher")
        print(f"| {name.format(h=r['frozen']['nlm_h'])} | {c['psnr']:.2f} | {c['ssim']:.4f} | " + (f"{t['psnr']:.2f} | {t['ssim']:.4f} |" if t else "- | - |"))
    d = np.array(b["teacher"]["against_clean"]["psnr_per_block"]) - np.array(b["student"]["against_clean"]["psnr_per_block"])
    print(f"\nTeacher minus student, PSNR against clean, per block: mean {d.mean():.2f} dB, standard error {d.std(ddof=1) / np.sqrt(len(d)):.2f}, "
          f"student ahead on {(d < 0).sum()} of {len(d)} blocks")
    d2 = np.array(b["student"]["against_clean"]["psnr_per_block"]) - np.array(b["nlm"]["against_clean"]["psnr_per_block"])
    print(f"Student minus non-local means: mean {d2.mean():.2f} dB, student ahead on {(d2 > 0).sum()} of {len(d2)} blocks")
    g = np.array(b["student"]["against_clean"]["psnr_per_block"]) - np.array(b["student_no_gradient"]["against_clean"]["psnr_per_block"])
    print(f"Gradient term on minus off: mean {g.mean():+.3f} dB, standard error {g.std(ddof=1) / np.sqrt(len(g)):.3f}, on is ahead on {(g > 0).sum()} of {len(g)} blocks")

    t, s = r["timing"], r["size"]
    print(f"\nCPU, {t['photo']} photo, tiles of {t['tile']} with overlap {t['overlap']}, ONNX Runtime {r['onnxruntime']}, processor {r['processor']}")
    print("| | Student | Teacher | Ratio |\n|---|---|---|---|")
    for n in (8, 1):
        print(f"| {n} thread{'s' if n > 1 else ''} | {t[f'student_{n}_threads']:.2f} s | {t[f'teacher_{n}_threads']:.1f} s | {t[f'teacher_{n}_threads'] / t[f'student_{n}_threads']:.0f} times |")
    print(f"| Parameters | {s['student_parameters']:,} | {s['teacher_parameters']:,} | {s['teacher_parameters'] / s['student_parameters']:.1f} times |")
    print(f"| File | {s['student_onnx_bytes'] / 1e6:.1f} MB (ONNX) | {s['teacher_pth_bytes'] / 1e6:.1f} MB (weights) | {s['teacher_pth_bytes'] / s['student_onnx_bytes']:.1f} times |")

    print("\n| Photo | Mean difference, tiled against one pass (levels) | 99.9th percentile | Largest single value |\n|---|---|---|---|")
    for x in r["seams"]:
        print(f"| `{x['photo']}` | {x['mean_levels']:.4f} | {x['p999_levels']:.2f} | {x['max_levels']:.2f} |")
    print("\n| Noise on the ramp (photons at white) | Noise left after the student (levels) | Banding score without dither | With dither |\n|---|---|---|---|")
    for x in r["banding"]:
        print(f"| {'none' if x['peak'] is None else x['peak']} | {x['residual_std_levels']:.2f} | {x['without_dither']:.3f} | {x['with_dither']:.3f} |")
    print(f"Tuning side: non-local means strength {tune['nlm_best']}; teacher {tune['teacher']['psnr']:.2f} dB, noisy {tune['noisy']['psnr']:.2f} dB on {tune['crops']} crops of {tune['frames']} frames")
    shift = ROOT / "results" / "shift.json"
    if shift.exists() and which == "heldout.json":
        rows = json.loads(shift.read_text(encoding="utf-8"))
        print("\nAfter the run, on noise that is not the training noise: mean over 8 credited photos, PSNR against the photo itself (SSIM in brackets)")
        print("| Noise added to the photo (photons at white) | Input | Non-local means | Teacher | Student | Photos where the student beats the input |\n|---|---|---|---|---|---|")
        for peak in dict.fromkeys(x["peak"] for x in rows):
            sel = [x for x in rows if x["peak"] == peak]
            cell = lambda k: "the photo" if (k == "noisy" and peak is None) else f"{np.mean([x[k]['psnr'] for x in sel]):.2f} ({np.mean([x[k]['ssim'] for x in sel]):.3f})"
            print(f"| {'none (the photo itself)' if peak is None else peak} | {cell('noisy')} | {cell('nlm')} | {cell('teacher')} | {cell('student')} | {sum(x['student']['psnr'] > x['noisy']['psnr'] for x in sel)} of {len(sel)} |")
    print()
    for mark_name, ok, value in marks(r):
        print(f"mark {mark_name}: {'met' if ok else 'MISSED'} ({value})")
    if which == "heldout.json":
        print()
        for mark_name, ok, value in first_written(r):
            print(f"mark {mark_name}: {'met' if ok else 'MISSED'} ({value})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
