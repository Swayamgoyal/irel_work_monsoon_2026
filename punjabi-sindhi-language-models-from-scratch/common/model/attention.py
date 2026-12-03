"""
CausalSelfAttention — multi-head causal self-attention implemented from
first principles (Phase 2 spec section 2.1, stage 2).
=============================================================================
No `nn.MultiheadAttention`, no `F.scaled_dot_product_attention`, no
pre-built attention block of any kind — only `nn.Linear`/`nn.Dropout` and
plain tensor ops, so every shape transformation and every step of the
attention formula is explicit and explainable.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.model.config import GPTConfig


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.

    For an input sequence X in R^(T x d), this computes:
        Q = X W_Q,  K = X W_K,  V = X W_V
        Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V
    per head, where M is an additive causal mask (0 on allowed positions,
    -inf on future positions), then concatenates the per-head outputs and
    applies an output projection W_O.

    Why the 1/sqrt(d_k) scale: the dot product of two random d_k-dimensional
    vectors has variance that grows linearly with d_k. Without rescaling,
    larger d_k would push the pre-softmax logits to larger magnitudes,
    saturating softmax into a near-one-hot distribution and killing
    gradients through it. Dividing by sqrt(d_k) keeps the logits' variance
    approximately 1 regardless of head dimension.

    After each forward pass, `self.last_attn_weights` holds the
    post-softmax attention probabilities (B, n_head, T, T), detached from
    the autograd graph. This is a plain side-channel (no forward hooks
    needed) that `common/eval/attention_analysis.py` reads for the
    required attention heatmap / entropy / mean-distance analysis — it has
    no effect on the module's return value or on training.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.d_model = cfg.d_model
        self.d_k = cfg.d_k

        # Separate projections for Q, K, V, and the output — kept as four
        # distinct nn.Linear layers (rather than one fused matrix) so the
        # role of each is unambiguous when explaining the code.
        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)

        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # Additive causal mask, built once for the max context length and
        # sliced down to the actual sequence length at forward time.
        # 0 where a position may be attended to, -inf where it may not
        # (strictly future positions relative to the query).
        causal_mask = torch.triu(
            torch.full((cfg.context_length, cfg.context_length), float("-inf")),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

        self.last_attn_weights = None  # populated by forward(), read by attention_analysis.py

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input of shape (B, T, d_model).

        Returns:
            Tensor of shape (B, T, d_model) — the attention sublayer's
            output, ready to be added back to the residual stream by the
            caller (TransformerBlock).
        """
        B, T, d = x.shape

        # 1) Project to queries, keys, values. Each is (B, T, d_model).
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        # 2) Split d_model into n_head heads of dimension d_k each, and
        #    move the head dimension next to the batch dimension so matmul
        #    below operates independently per head:
        #    (B, T, d_model) -> (B, T, n_head, d_k) -> (B, n_head, T, d_k)
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_k).transpose(1, 2)

        # 3) Scaled dot-product attention scores: (B, n_head, T, T).
        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 4) Apply the causal mask (broadcasts over batch and head dims),
        #    then softmax over the key dimension so each query position's
        #    attention weights sum to 1 across the positions it may see.
        attn_scores = attn_scores + self.causal_mask[:T, :T]
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        # Side-channel for attention analysis (heatmaps/entropy/distance).
        # Detached: this must never be part of the autograd graph.
        self.last_attn_weights = attn_probs.detach()

        # 5) Weighted sum over values: (B, n_head, T, d_k).
        out = attn_probs @ v

        # 6) Merge heads back into d_model:
        #    (B, n_head, T, d_k) -> (B, T, n_head, d_k) -> (B, T, d_model)
        #    .contiguous() is required because .transpose() returns a
        #    non-contiguous view, and .view() below needs a contiguous
        #    tensor to reinterpret the last two dims as one.
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)

        # 7) Output projection + residual-path dropout.
        out = self.w_o(out)
        out = self.resid_dropout(out)
        return out
