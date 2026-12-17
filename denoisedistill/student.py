"""The student: a convolution-only UNet with a global residual. Needs PyTorch (training and export only)."""
from __future__ import annotations

import torch
from torch import nn

DIVISOR = 8      # three halvings: height and width must be multiples of 8


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(0.1, inplace=True))


class Student(nn.Module):
    """Predicts the noise and subtracts it: out = x - net(x). Input and output are RGB in 0 to 1."""

    def __init__(self, width: int = 32):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        self.enc = nn.ModuleList([block(3, w[0]), block(w[0], w[1]), block(w[1], w[2]), block(w[2], w[3])])
        self.down = nn.ModuleList([nn.Conv2d(w[i], w[i], 2, stride=2) for i in range(3)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2) for i in range(3)])
        self.dec = nn.ModuleList([block(2 * w[i], w[i]) for i in range(3)])
        self.out = nn.Conv2d(w[0], 3, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips, h = [], x
        for i in range(3):
            h = self.enc[i](h)
            skips.append(h)
            h = self.down[i](h)
        h = self.enc[3](h)
        for i in (2, 1, 0):
            h = self.dec[i](torch.cat([self.up[i](h), skips[i]], dim=1))
        return x - self.out(h)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
