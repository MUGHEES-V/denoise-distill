"""Run the frozen teacher once over random noisy crops and keep its answers, so that both students are taught from the same pairs.

    python D:/github_work/gpu_run.py --name denoise-distill-targets -- python tools/make_targets.py --frames data --weights weights --out data/pairs --count 10000

Only noisy training frames are read. The teacher's answers are stored as half-precision floats (0 to 1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import _data
from denoisedistill.teacher import Teacher


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=10000)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = _data.cached(Path(args.frames), Path(args.frames) / "cache", "train")
    teacher, rng = Teacher(args.weights), np.random.default_rng(args.seed)
    noisy = np.lib.format.open_memmap(out / "noisy.npy", "w+", np.uint8, (args.count, args.crop, args.crop, 3))
    target = np.lib.format.open_memmap(out / "teacher.npy", "w+", np.float16, (args.count, args.crop, args.crop, 3))
    step = 16
    for i in range(0, args.count, step):
        n = min(step, args.count - i)
        for j in range(n):
            f = frames[rng.integers(len(frames))]
            y, x = rng.integers(f.shape[0] - args.crop + 1), rng.integers(f.shape[1] - args.crop + 1)
            noisy[i + j] = f[y:y + args.crop, x:x + args.crop]
        x = torch.from_numpy(np.asarray(noisy[i:i + n])).permute(0, 3, 1, 2).float().div(255.0)
        target[i:i + n] = teacher(x).permute(0, 2, 3, 1).cpu().numpy().astype(np.float16)
        if (i // step) % 50 == 0:
            print(i, flush=True)
    noisy.flush(); target.flush()
    print("done", args.count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
