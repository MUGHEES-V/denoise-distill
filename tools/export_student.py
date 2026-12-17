"""Turn a trained student checkpoint into an ONNX file.

    python tools/export_student.py --run runs/main --out student.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

from denoisedistill.export import export_onnx, load_student


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="a folder with student.pt, made by tools/train.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    export_onnx(load_student(Path(args.run) / "student.pt"), args.out)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
