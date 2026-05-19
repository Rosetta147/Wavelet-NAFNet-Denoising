from __future__ import annotations

import torch
import torch.nn.functional as F


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean absolute error."""
    return torch.mean(torch.abs(pred - target))


def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error."""
    return torch.mean((pred - target) ** 2)


def psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Peak signal-to-noise ratio in dB."""
    err = mse(pred, target)
    err = torch.clamp(err, min=1e-12)

    data_range_tensor = torch.tensor(
        data_range,
        dtype=pred.dtype,
        device=pred.device,
    )

    return 20.0 * torch.log10(data_range_tensor) - 10.0 * torch.log10(err)


def _gaussian_kernel(
    kernel_size: int,
    sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - kernel_size // 2
    kernel = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return kernel


def _create_ssim_window(
    kernel_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    kernel_1d = _gaussian_kernel(kernel_size, sigma, device, dtype)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)

    kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)
    window = kernel_2d.expand(channels, 1, kernel_size, kernel_size).contiguous()

    return window


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    kernel_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
) -> torch.Tensor:
    """Structural similarity index measure."""
    if pred.shape != target.shape:
        raise ValueError("pred and target must have the same shape for SSIM.")

    if pred.ndim != 4:
        raise ValueError("pred and target must have shape [B, C, H, W].")

    channels = pred.shape[1]

    window = _create_ssim_window(
        kernel_size=kernel_size,
        sigma=sigma,
        channels=channels,
        device=pred.device,
        dtype=pred.dtype,
    )

    padding = kernel_size // 2

    mu_x = F.conv2d(pred, window, padding=padding, groups=channels)
    mu_y = F.conv2d(target, window, padding=padding, groups=channels)

    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(pred * pred, window, padding=padding, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(target * target, window, padding=padding, groups=channels) - mu_y2
    sigma_xy = F.conv2d(pred * target, window, padding=padding, groups=channels) - mu_xy

    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )

    return ssim_map.mean()