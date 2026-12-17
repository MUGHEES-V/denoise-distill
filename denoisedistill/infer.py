"""The student as an ONNX Runtime session on a processor."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort


class OnnxDenoiser:
    def __init__(self, path: str | Path, threads: int = 0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads       # 0 lets the runtime choose
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """(h, w, 3) float32, 0 to 1, in; the same shape out."""
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        y = self.session.run(None, {self.input: x})[0]
        return np.ascontiguousarray(y[0].transpose(1, 2, 0))
