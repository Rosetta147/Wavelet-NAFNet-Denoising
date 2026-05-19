from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from data.schemas import DenoiseOutput


class BaseDenoiser(nn.Module, ABC):
    """
    Common interface for all denoising models.
    Each model receives a noisy image and returns clean/noise predictions.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> DenoiseOutput:
        """
        Args:
            x: noisy input tensor [B, 1, H, W]

        Returns:
            DenoiseOutput:
                clean: predicted clean image
                noise: predicted noise map
        """
        raise NotImplementedError