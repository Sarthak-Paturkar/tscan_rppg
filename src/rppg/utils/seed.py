"""Reproducibility: one call fixes every random number generator we use."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs).

    deterministic=True also asks cuDNN for deterministic kernels. That makes GPU runs repeatable
    (same seed -> same numbers) at a small speed cost. Some GPU operations are still not bit-exact,
    so tiny differences between runs on different GPUs are possible.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_seed(worker_id: int) -> None:
    """DataLoader worker_init_fn: give each worker its own reproducible seed."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)
