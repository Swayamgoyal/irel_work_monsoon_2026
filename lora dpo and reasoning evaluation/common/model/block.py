"""
TransformerBlock — one pre-norm decoder block: causal self-attention
sublayer + position-wise feed-forward sublayer, each wrapped in a residual
connection (Phase 2 spec section 2.1, stage 3).
=============================================================================
"""

import torch
import torch.nn as nn

from common.model.attention import CausalSelfAttention
from common.model.config import GPTConfig


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network: Linear(d_model -> d_ff) -> GELU ->
    Linear(d_ff -> d_model) -> Dropout. Applied independently to every
    position (hence "position-wise") — there is no mixing across the
    sequence dimension here, that only happens in attention.

    GELU (rather than SwiGLU) is used for simplicity: SwiGLU needs a third
    weight matrix, which would need to be re-accounted for in the ~25M
    parameter budget for no clear benefit at this model scale, and GELU is
    simpler to explain in evaluation.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc_in = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.gelu = nn.GELU(approximate="tanh")
        self.fc_out = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x, shape (B, T, d_model). Returns: same shape."""
        x = self.fc_in(x)
        x = self.gelu(x)
        x = self.fc_out(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """
    One decoder block, using PRE-norm (LayerNorm applied before each
    sublayer, not after):
        x = x + Attention(LayerNorm(x))
        x = x + FeedForward(LayerNorm(x))

    Pre-norm is used rather than post-norm because it keeps an unbroken
    residual path from the input straight through to the output of the
    stack: gradients can flow through the `+` additions without passing
    through any LayerNorm, which is known to make deep stacks (here, 12
    blocks) train more stably than post-norm, where every sublayer's
    output is normalized and the clean residual path is lost.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x, shape (B, T, d_model). Returns: same shape."""
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
