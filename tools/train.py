"""Teach the student to copy the teacher on noisy crops. No clean picture is read.

    python D:/github_work/gpu_run.py --name denoise-distill-main -- python tools/train.py --pairs data/pairs --out runs/main

The teacher's answers for 10,000 random 256 x 256 noisy crops were made once by tools/make_targets.py. Each step takes a
batch of those pairs, applies the same flip and quarter turn to both, and trains the student on Charbonnier + 0.1 *
Charbonnier on gradients against the teacher's answer. No clean picture is read.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from denoisedistill.losses import distillation_loss
from denoisedistill.student import Student, count_parameters


def batch(noisy: np.ndarray, teacher: np.ndarray, rng: np.random.Generator, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    idx = np.sort(rng.choice(len(noisy), size, replace=False))
    x, y = noisy[idx].astype(np.float32) / 255.0, teacher[idx].astype(np.float32)
    k, flip = int(rng.integers(4)), bool(rng.integers(2))
    x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k, axes=(1, 2))
    if flip:
        x, y = x[:, :, ::-1], y[:, :, ::-1]
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2)
    return to(x), to(y)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", required=True, help="folder made by make_targets.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--gradient-weight", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-seconds", type=float, default=0, help="time 40 steps first and lower --iterations so that training fits this long")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop early (and say so) after this long; 0 = no limit")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    noisy, teacher = np.load(Path(args.pairs) / "noisy.npy", mmap_mode="r"), np.load(Path(args.pairs) / "teacher.npy", mmap_mode="r")
    noisy, teacher = np.ascontiguousarray(noisy), np.ascontiguousarray(teacher)            # about 6 GB in memory
    student = Student(args.width).cuda()
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    if args.budget_seconds and not (out / "last.pt").exists():
        timing_rng = np.random.default_rng(1234)
        for k in range(45):                                 # the first 5 steps are warm-up; the weights are not updated
            if k == 5:
                torch.cuda.synchronize(); t_start = time.time()
            x, target = (a.cuda() for a in batch(noisy, teacher, timing_rng, args.batch))
            with torch.autocast("cuda", dtype=torch.float16):
                distillation_loss(student(x).float(), target, args.gradient_weight).backward()
        torch.cuda.synchronize()
        per_step = (time.time() - t_start) / 40
        args.iterations = min(args.iterations, int(args.budget_seconds / (per_step * 1.1)))
        student.zero_grad(set_to_none=True)
        print(f"{per_step * 1000:.0f} ms a step, {args.iterations} steps fit the budget", flush=True)
    (out / "steps.txt").write_text(str(args.iterations))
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
    print(f"{len(noisy)} pairs, student {count_parameters(student):,} parameters", flush=True)
    t0, running, stopped = time.time(), [], None
    for step in range(start, args.iterations):
        x, target = (a.cuda(non_blocking=True) for a in batch(noisy, teacher, rng, args.batch))
        with torch.autocast("cuda", dtype=torch.float16):
            pred = student(x)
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
