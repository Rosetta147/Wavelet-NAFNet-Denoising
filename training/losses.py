from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from data.schemas import DenoiseOutput


@dataclass
class LossOutput:
    """Stores loss terms used during training."""
    total: torch.Tensor
    noise: torch.Tensor
    grad: torch.Tensor


class CharbonnierLoss(nn.Module):
    """Charbonnier loss, a smooth robust variant of L1."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        diff = x - y
        return torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))


def gradient_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    criterion: nn.Module,
) -> torch.Tensor:
    """Compare horizontal and vertical image gradients."""
    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]

    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]

    return criterion(pred_dx, target_dx) + criterion(pred_dy, target_dy)


class DenoiseLoss(nn.Module):
    """
    Wavelet-NAFNet training objective:

        total = noise_weight * Charbonnier(pred_noise, target_noise)
              + grad_weight  * Charbonnier(grad(pred_clean), grad(target_clean))
    """

    def __init__(
        self,
        noise_weight: float = 0.8,
        grad_weight: float = 0.2,
        charbonnier_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.noise_weight = noise_weight
        self.grad_weight = grad_weight
        self.charbonnier = CharbonnierLoss(eps=charbonnier_eps)

    def forward(
        self,
        prediction: DenoiseOutput,
        target_clean: torch.Tensor,
        target_noise: torch.Tensor,
    ) -> LossOutput:
        loss_noise = self.charbonnier(prediction.noise, target_noise)

        loss_grad = gradient_loss(
            prediction.clean,
            target_clean,
            self.charbonnier,
        )

        loss_total = self.noise_weight * loss_noise + self.grad_weight * loss_grad

        return LossOutput(
            total=loss_total,
            noise=loss_noise,
            grad=loss_grad,
        )