"""Teach the student to copy the teacher on noisy crops. No clean picture is read.

    python D:/github_work/gpu_run.py --name denoise-distill-main -- python tools/train.py --frames data --weights weights --out runs/main

Each step: a batch of random 256 x 256 crops of the noisy frames, with flips and quarter turns; the frozen teacher
denoises them; the student is trained on Charbonnier + 0.1 * Charbonnier on gradients against the teacher's answer.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import _data
from denoisedistill.losses import distillation_loss
from denoisedistill.student import Student, count_parameters
from denoisedistill.teacher import Teacher


def batch(frames: list[np.ndarray], rng: np.random.Generator, size: int, crop: int) -> torch.Tensor:
    out = np.empty((size, crop, crop, 3), np.uint8)
    for i in range(size):
        f = frames[rng.integers(len(frames))]
        y, x = rng.integers(f.shape[0] - crop + 1), rng.integers(f.shape[1] - crop + 1)
        c = np.rot90(np.asarray(f[y:y + crop, x:x + crop]), int(rng.integers(4)))
        out[i] = c[:, ::-1] if rng.integers(2) else c
    return torch.from_numpy(out).permute(0, 3, 1, 2).float().div(255.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", required=True, help="folder made by fetch_data.py")
    ap.add_argument("--weights", required=True, help="folder made by fetch_teacher.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iterations", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--gradient-weight", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=0, help="stop early (and say so) after this long; 0 = no limit")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    frames = _data.cached(Path(args.frames), Path(args.frames) / "cache", "train")
    teacher, student = Teacher(args.weights), Student(args.width).cuda()
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iterations, eta_min=args.lr / 20)
    scaler = torch.amp.GradScaler()
    ckpt = out / "last.pt"
    start = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cuda")
        student.load_state_dict(state["student"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"]); start = state["step"]; rng = np.random.default_rng(args.seed + start)
        print("resumed at", start, flush=True)
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    print(f"{len(frames)} noisy frames, student {count_parameters(student):,} parameters", flush=True)
    t0, running, stopped = time.time(), [], None
    for step in range(start, args.iterations):
        noisy = batch(frames, rng, args.batch, args.crop).cuda(non_blocking=True)
        target = teacher(noisy)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = student(noisy)
        loss = distillation_loss(pred.float(), target, args.gradient_weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()
        running.append(loss.item())
        if (step + 1) % 100 == 0:
            rec = {"step": step + 1, "loss": float(np.mean(running)), "seconds": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush(); running = []
            if (step + 1) % 500 == 0:
                print(rec, flush=True)
        if (step + 1) % 2000 == 0 or step + 1 == args.iterations:
            torch.save({"student": student.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "step": step + 1, "args": vars(args)}, ckpt)
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            stopped = step + 1
            torch.save({"student": student.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "step": step + 1, "args": vars(args)}, ckpt)
            break
    torch.save({"student": student.state_dict(), "width": args.width, "steps": stopped or args.iterations, "args": vars(args)}, out / "student.pt")
    print("finished", stopped or args.iterations, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
