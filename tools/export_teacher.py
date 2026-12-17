"""Export the teacher to ONNX at a fixed 512 x 512 input, so that it can be timed with ONNX Runtime on a processor.

    python tools/export_teacher.py --weights weights --out weights/teacher512.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from denoisedistill.teacher import Teacher


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    net = Teacher(args.weights, device="cpu").net
    torch.onnx.export(net, torch.rand(1, 3, 512, 512), args.out, input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
    print(Path(args.out).stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
