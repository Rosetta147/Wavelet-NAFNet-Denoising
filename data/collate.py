from __future__ import annotations

import torch

from data.schemas import DenoiseBatch, DenoiseSample


def collate_denoise_samples(samples: list[DenoiseSample]) -> DenoiseBatch:
    noisy = torch.stack([sample.noisy for sample in samples], dim=0)
    clean = torch.stack([sample.clean for sample in samples], dim=0)
    noise = torch.stack([sample.noise for sample in samples], dim=0)

    means = torch.stack([sample.mean for sample in samples], dim=0)
    stds = torch.stack([sample.std for sample in samples], dim=0)

    meta = [sample.meta for sample in samples]

    return DenoiseBatch(
        noisy=noisy,
        clean=clean,
        noise=noise,
        means=means,
        stds=stds,
        meta=meta,
    )