"""Export the student to ONNX, with any height and width that are multiples of 8. Needs PyTorch and onnx."""
from __future__ import annotations

from pathlib import Path

import torch

from .student import DIVISOR, Student


def export_onnx(model: Student, path: str | Path, size: int = 64) -> None:
    model = model.eval().cpu()
    torch.onnx.export(model, torch.rand(1, 3, size, size), str(path), input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}}, opset_version=17, dynamo=False)


def load_student(checkpoint: str | Path) -> Student:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Student(state["width"])
    model.load_state_dict(state["student"])
    return model.eval()


__all__ = ["export_onnx", "load_student", "DIVISOR"]
