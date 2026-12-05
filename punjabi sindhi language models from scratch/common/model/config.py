"""
GPTConfig — architecture hyperparameters for the Phase 2 decoder-only model.
=============================================================================
Punjabi (Model H) and Sindhi (Model L) both use the same architecture
hyperparameters below (they happen to share a 32,000-token vocabulary from
Phase 1), but each language builds and trains its own independent
`GPTLanguageModel` instance from its own `GPTConfig` — no weights, data, or
optimizer state are shared. See punjabi/configs/phase2_config.yaml and
sindhi/configs/phase2_config.yaml for the per-language config files this
dataclass is loaded from.

Parameter budget (target: ~25M trainable parameters, verified at build time
via GPTLanguageModel.count_parameters(), not just estimated here):
    d_model=320, n_layer=12, n_head=8 (d_k=40), d_ff=1280 (4x d_model),
    context_length=256, tied embeddings, vocab_size=32000
    -> tied embedding: 32000*320 = 10,240,000
    -> learned positional embedding: 256*320 = 81,920
    -> 12 blocks * (attention 4*320^2 + FFN 2*320*1280) = 12 * 1,228,800 = 14,745,600
    -> total (weights only) ~= 25,067,520; + biases/LayerNorm affine params
       brings the exact count to ~25.12M (printed at model build time).
"""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    """
    Architecture hyperparameters for `GPTLanguageModel`.

    Attributes:
        vocab_size: Size of this language's SentencePiece vocabulary
            (Punjabi and Sindhi both use 32000, selected in Phase 1, but
            this is read per-language so the two never have to match).
        d_model: Residual stream / embedding dimension.
        n_layer: Number of stacked `TransformerBlock`s.
        n_head: Number of attention heads. Must divide `d_model` evenly
            (d_model // n_head = d_k, the per-head dimension).
        d_ff: Inner (hidden) dimension of the position-wise feed-forward
            network inside each block. Conventionally > d_model (here 4x).
        context_length: Maximum sequence length the model was trained on.
            Because positional embeddings are LEARNED and ABSOLUTE (not
            sinusoidal or relative/RoPE), the model has a hard, physical
            ceiling at this length: there is simply no positional-embedding
            row for any position >= context_length. `GPTLanguageModel`
            asserts this at forward time rather than silently indexing out
            of range.
        dropout: Dropout probability applied to embeddings, attention
            probabilities, and sublayer outputs.
        bias: Whether Linear/LayerNorm layers use a bias term.
        tie_embeddings: If True, the output projection (`lm_head`) shares
            its weight matrix with the input token embedding, saving
            `vocab_size * d_model` parameters (10.24M here) — standard
            GPT-2-style practice, and necessary to stay within the ~25M
            parameter budget at this vocabulary size.
        use_positional_embeddings: If False, the positional embedding table
            is not created at all and nothing positional is added to the
            token embeddings — the optional BONUS ablation. This removes the
            model's EXPLICIT position signal but not all order information:
            causal masking still gives each position a distinct visible
            prefix, from which a deep stack can partially recover order (see
            the detailed note in GPTLanguageModel.forward). Removing the
            table also drops `context_length * d_model` = 81,920 parameters,
            reported alongside the ablated model's results. Always True for
            the two main models; see
            punjabi/configs/ablation_nopos_config.yaml.
    """

    vocab_size: int
    d_model: int = 320
    n_layer: int = 12
    n_head: int = 8
    d_ff: int = 1280
    context_length: int = 256
    dropout: float = 0.1
    bias: bool = True
    tie_embeddings: bool = True
    use_positional_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )

    @property
    def d_k(self) -> int:
        """Per-head dimension: d_model split evenly across n_head heads."""
        return self.d_model // self.n_head

    def to_dict(self) -> dict:
        """Plain-dict form, used when embedding this config into a checkpoint."""
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "d_ff": self.d_ff,
            "context_length": self.context_length,
            "dropout": self.dropout,
            "bias": self.bias,
            "tie_embeddings": self.tie_embeddings,
            "use_positional_embeddings": self.use_positional_embeddings,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GPTConfig":
        """
        Inverse of `to_dict` — rebuilds a `GPTConfig` from a checkpoint's
        saved dict.

        Unknown keys are dropped and missing ones fall back to the dataclass
        defaults, so checkpoints written before `use_positional_embeddings`
        existed (every Phase 2 and Phase 3 checkpoint) still load and
        correctly default to True.
        """
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})
