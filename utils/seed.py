from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """
    Seed Python, NumPy, and PyTorch for reproducible experiments.

    Args:
        seed: Random seed value.
        deterministic: If True, enable deterministic PyTorch behavior
            when possible.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def seed_worker(worker_id: int) -> None:
    """
    Seed each DataLoader worker independently.

    This helps keep data loading reproducible when using multiple workers.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_generator(seed: int) -> torch.Generator:
    """
    Create a torch Generator seeded for reproducible DataLoader shuffling.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator