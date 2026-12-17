"""Charbonnier on pixels, plus a weighted Charbonnier on image gradients. Needs PyTorch."""
from __future__ import annotations

import torch

EPS = 1e-3
GRADIENT_WEIGHT = 0.1


def charbonnier(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((a - b) ** 2 + EPS ** 2).mean()


def gradients(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def distillation_loss(student: torch.Tensor, teacher: torch.Tensor, gradient_weight: float = GRADIENT_WEIGHT) -> torch.Tensor:
    loss = charbonnier(student, teacher)
    if gradient_weight > 0:
        (sx, sy), (tx, ty) = gradients(student), gradients(teacher)
        loss = loss + gradient_weight * (charbonnier(sx, tx) + charbonnier(sy, ty)) / 2
    return loss
