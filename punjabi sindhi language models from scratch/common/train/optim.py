"""
AdamW optimizer construction with the standard GPT-2-style parameter
grouping: weight decay applied to matrix (ndim >= 2) parameters — Linear
and Embedding weights — but NOT to biases or LayerNorm affine parameters
(ndim < 2), since regularizing those doesn't help and is an easy detail to
miss.
"""

import torch

from common.model.gpt import GPTLanguageModel


def build_optimizer(
    model: GPTLanguageModel,
    weight_decay: float = 0.1,
    peak_lr: float = 3e-4,
    betas: tuple = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """
    Build an AdamW optimizer with decay/no-decay parameter groups.

    Args:
        model: The model whose parameters will be optimized.
        weight_decay: Applied only to ndim>=2 parameters (weight matrices).
        peak_lr: Initial LR passed to the optimizer (overwritten every step
            by the schedule in schedule.py; this value is never actually
            used once training starts).
        betas: AdamW's (beta1, beta2).
        eps: AdamW's numerical-stability epsilon.

    Returns:
        A configured `torch.optim.AdamW`.
    """
    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=peak_lr, betas=betas, eps=eps)
