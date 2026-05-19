from __future__ import annotations

import torch


def get_device() -> torch.device:
    """
    Return the best available computation device.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> None:
    """
    Print basic information about the selected device.
    """
    print(f"Using device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")