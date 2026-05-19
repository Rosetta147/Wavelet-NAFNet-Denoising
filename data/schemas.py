from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class DenoiseMeta:
    fd_path: str
    qd_path: str
    patient_id: Optional[str] = None
    instance_number: Optional[int] = None


@dataclass
class DenoiseSample:
    noisy: torch.Tensor
    clean: torch.Tensor
    noise: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    meta: DenoiseMeta


@dataclass
class DenoiseBatch:
    noisy: torch.Tensor
    clean: torch.Tensor
    noise: torch.Tensor
    means: torch.Tensor
    stds: torch.Tensor
    meta: list[DenoiseMeta]


@dataclass
class DenoiseOutput:
    clean: torch.Tensor
    noise: torch.Tensor

    @property
    def pred_clean(self) -> torch.Tensor:
        return self.clean

    @property
    def pred_noise(self) -> torch.Tensor:
        return self.noise