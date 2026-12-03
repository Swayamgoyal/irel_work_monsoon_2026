"""
Reproducibility helper — seeds Python, NumPy, and PyTorch (CPU + CUDA) RNGs.
=============================================================================
Usage:
    from common.utils.seed import set_seed
    set_seed(42)
"""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    Seed every RNG this project touches so a run is reproducible.

    Args:
        seed: Integer seed applied to Python's `random`, NumPy, and
            PyTorch's CPU and CUDA generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
