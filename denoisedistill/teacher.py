"""The frozen teacher: SCUNet, real-image colour model (Zhang et al., Apache 2.0). Needs PyTorch, timm and einops.

The network code and the weights are fetched by tools/fetch_teacher.py and are not part of this repo. The authors'
file has two imports that this wrapper replaces at load time: `thop` (a profiler it never uses) and the old timm path.
"""
from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import torch

CONFIG = dict(in_nc=3, config=[4, 4, 4, 4, 4, 4, 4], dim=64)


def patch_source(text: str) -> str:
    text = text.replace("from thop import profile", "")
    return text.replace("from timm.models.layers import", "from timm.layers import")


def load_module(source: Path) -> types.ModuleType:
    text = patch_source(source.read_text(encoding="utf-8"))
    module = types.ModuleType("network_scunet")
    exec(compile(text, str(source), "exec"), module.__dict__)
    return module


class Teacher:
    """Wraps the frozen network. `__call__` takes a batch (b, 3, h, w), 0 to 1, and returns one of the same shape."""

    def __init__(self, folder: str | Path, device: str = "cuda", half: bool = True):
        folder = Path(folder)
        self.device, self.half = torch.device(device), half and device != "cpu"
        net = load_module(folder / "network_scunet.py").SCUNet(**CONFIG)
        net.load_state_dict(torch.load(folder / "scunet_color_real_psnr.pth", map_location="cpu", weights_only=True), strict=True)
        self.net = net.eval().requires_grad_(False).to(self.device)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half):
            y = self.net(x.to(self.device))
        return y.float()

    def denoise_float(self, rgb: np.ndarray) -> np.ndarray:
        """(h, w, 3) float32, 0 to 1, in and out. The network pads to a multiple of 64 itself."""
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]))
        return self(x)[0].cpu().numpy().transpose(1, 2, 0)
