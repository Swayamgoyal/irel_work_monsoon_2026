"""
GPTLanguageModel — the full decoder-only Transformer (Phase 2 spec section
2.1, stages 1 and 4).
=============================================================================
Forward pass: token embedding + learned positional embedding -> N stacked
`TransformerBlock`s -> final LayerNorm -> linear output head (tied to the
input embedding) -> next-token logits. Trained with the causal language
modeling objective (cross-entropy between the logits at position t and the
token at position t+1).
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.model.block import TransformerBlock
from common.model.config import GPTConfig
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)


class GPTLanguageModel(nn.Module):
    """
    Decoder-only (GPT-style) Transformer language model, built entirely
    from `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, and `nn.Dropout` —
    no `nn.Transformer*`, no HuggingFace model classes, no pre-built
    attention block anywhere in this file or in `attention.py`/`block.py`.

    Positional embeddings are LEARNED and ABSOLUTE: a trainable
    (context_length x d_model) embedding table, added to the token
    embedding. This is the simplest scheme to implement and explain
    correctly, at the cost of a hard ceiling on sequence length — there is
    no positional representation for any position >= context_length, so
    `forward()` asserts T <= context_length rather than silently reading
    out of bounds. (Contrast with sinusoidal or RoPE, which can in
    principle be evaluated at positions beyond the training length.)

    Setting `cfg.use_positional_embeddings=False` removes that table
    entirely — the optional bonus ablation. The `forward()` length assert
    still applies in that case, because the causal mask buffer in
    `CausalSelfAttention` is itself sized to `context_length`.

    The output head is TIED to the input token embedding
    (`lm_head.weight is token_embedding.weight`, the same nn.Parameter
    object, not just equal values) when `cfg.tie_embeddings` is True. This
    saves `vocab_size * d_model` parameters and is standard GPT-2 practice;
    it also means `count_parameters()` must be careful not to double-count
    the shared matrix — `nn.Module.parameters()` already deduplicates
    shared parameters by default, so a plain `sum(p.numel() for p in
    model.parameters())` is correct as-is.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # The BONUS ablation removes the table entirely rather than zeroing
        # it, so the parameter count honestly reflects the ablation
        # (-81,920 params) instead of carrying dead weights.
        self.pos_embedding = (
            nn.Embedding(cfg.context_length, cfg.d_model)
            if cfg.use_positional_embeddings
            else None
        )
        self.emb_dropout = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.final_norm = nn.LayerNorm(cfg.d_model)

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            # Identity assignment: lm_head.weight and token_embedding.weight
            # become the SAME nn.Parameter object (verified in
            # verify_weight_tying() below), not merely equal in value.
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        self._scale_residual_projections()

        if cfg.tie_embeddings:
            self.verify_weight_tying()

    def _init_weights(self, module: nn.Module) -> None:
        """GPT-2-style initialization: small Gaussian for weights, zero bias."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # nn.LayerNorm is left at its PyTorch default (weight=1, bias=0).

    def _scale_residual_projections(self) -> None:
        """
        Scale the weights of layers that write directly onto the residual
        stream (attention's output projection W_O, and the FFN's second
        linear) by 1/sqrt(2 * n_layer), following GPT-2. Without this, the
        residual stream's variance grows with depth (each of the 12 blocks
        adds another unscaled contribution), which makes deep stacks
        harder to train; this keeps the accumulated variance roughly
        constant regardless of n_layer.
        """
        scale = 1.0 / math.sqrt(2 * self.cfg.n_layer)
        for block in self.blocks:
            with torch.no_grad():
                block.attn.w_o.weight.mul_(scale)
                block.ffn.fc_out.weight.mul_(scale)

    def verify_weight_tying(self) -> None:
        """
        Sanity check that embedding tying is real object identity (the
        same nn.Parameter, sharing storage and gradients) rather than
        merely two tensors that happen to hold equal values. Run once at
        model construction; raises if tying is somehow broken.
        """
        assert self.lm_head.weight is self.token_embedding.weight, (
            "Expected lm_head.weight and token_embedding.weight to be the "
            "same nn.Parameter object (true weight tying), but they are not."
        )

    def count_parameters(self) -> int:
        """
        Total trainable parameter count. Tied weights are stored once as a
        single nn.Parameter shared by two modules, so `model.parameters()`
        already yields it only once — no manual de-duplication needed.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            idx: Token ids, shape (B, T), dtype long.
            targets: Optional next-token ids, shape (B, T), dtype long. When
                given, the causal LM loss is computed and returned.

        Returns:
            (logits, loss): logits has shape (B, T, vocab_size); loss is a
            scalar tensor if `targets` was given, else None.
        """
        B, T = idx.shape
        assert T <= self.cfg.context_length, (
            f"sequence length {T} exceeds this model's trained context_length "
            f"{self.cfg.context_length} — learned absolute positional embeddings "
            "have no representation beyond this length."
        )

        tok_emb = self.token_embedding(idx)          # (B, T, d_model)
        if self.pos_embedding is not None:
            positions = torch.arange(T, device=idx.device)
            pos_emb = self.pos_embedding(positions)   # (T, d_model), broadcasts over B
            x = self.emb_dropout(tok_emb + pos_emb)
        else:
            # Ablation: nothing positional is added, so the model has no
            # EXPLICIT position signal.
            #
            # It is not, however, fully permutation-invariant — a common
            # misconception worth stating precisely, since the bonus report
            # rests on it. Measured on this code: a SINGLE causal attention
            # layer's output at the final position is invariant to permuting
            # the preceding tokens (max |diff| 1.0e-07, i.e. numerical
            # noise), because that output is a weighted sum over the same
            # set of values. But the output at a MIDDLE position is not
            # (5.4e-01), because causal masking gives position t a different
            # visible prefix than position t'. Stacking 12 such layers
            # therefore lets order information leak back in through the
            # prefix structure — the "NoPE" effect.
            #
            # So this ablation does not delete all order information; it
            # deletes the explicit signal and leaves only what the causal
            # mask implicitly provides. That is what the results measure.
            x = self.emb_dropout(tok_emb)

        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)

        logits = self.lm_head(x)                      # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # ignore_index=-100 lets Phase 3 mask the prompt out of the
            # supervised-finetuning loss (see common/synth/encode.py). It is
            # inert for Phase 2 pretraining, whose targets are always real
            # token ids, so the pretraining behaviour is unchanged.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
        return logits, loss
