"""
Attention analysis: heatmaps, per-head entropy, and mean attention distance
(Phase 2 spec section 2.3, "Attention analysis") — "because you implemented
multi-head attention yourself, evaluate what it learned."
=============================================================================
Reads `CausalSelfAttention.last_attn_weights` (a plain side-channel
populated by every forward pass, see common/model/attention.py) rather than
using forward hooks — no change to the model's forward signature is needed.

    - Attention entropy per (layer, head): higher entropy means the head
      spreads its attention diffusely over many positions; lower entropy
      means it concentrates on a few.
    - Mean attention distance per (layer, head): the attention-weighted
      average of |query_position - key_position| — small values indicate
      local/positional heads, large values indicate long-range/content-based
      heads.

Both are averaged over query positions t >= 4 (the first few positions have
almost no valid causal keys to attend to, so their entropy/distance is
trivially near-zero and would bias the average) and over a small set of
example sentences.
"""

import os
from typing import List

import torch

from common.model.gpt import GPTLanguageModel


def compute_entropy_per_head(attn_probs: torch.Tensor, skip_positions: int = 4) -> torch.Tensor:
    """
    Args:
        attn_probs: (n_head, T, T) post-softmax attention weights for one
            example (batch dim already squeezed out).
        skip_positions: Query positions before this index are excluded
            from the average (too few causally-valid keys to be meaningful).

    Returns:
        (n_head,) tensor of mean entropy (nats) per head.
    """
    eps = 1e-12
    log_p = attn_probs.clamp(min=eps).log()
    # attn_probs (not the clamped version) multiplies the log, so entries
    # that are truly 0 (masked-out future positions) contribute exactly 0
    # regardless of what log(eps) evaluates to.
    entropy_per_query = -(attn_probs * log_p).sum(dim=-1)  # (n_head, T)
    return entropy_per_query[:, skip_positions:].mean(dim=-1)


def compute_mean_distance_per_head(attn_probs: torch.Tensor, skip_positions: int = 4) -> torch.Tensor:
    """
    Args: same as `compute_entropy_per_head`.

    Returns:
        (n_head,) tensor of mean |query_pos - key_pos|, attention-weighted,
        per head.
    """
    n_head, T, _ = attn_probs.shape
    positions = torch.arange(T, device=attn_probs.device, dtype=torch.float32)
    distance = (positions.unsqueeze(0) - positions.unsqueeze(1)).abs()  # (T, T): |query - key|
    weighted = (attn_probs * distance.unsqueeze(0)).sum(dim=-1)  # (n_head, T)
    return weighted[:, skip_positions:].mean(dim=-1)


@torch.no_grad()
def analyze_attention(
    model: GPTLanguageModel,
    example_token_id_lists: List[List[int]],
    device: torch.device,
) -> dict:
    """
    Run a forward pass on each example sentence and collect per-(layer,
    head) entropy/mean-distance, averaged across examples, plus the raw
    per-layer attention tensors for the first example (used for heatmaps).

    Args:
        model: A trained `GPTLanguageModel`, already in eval mode.
        example_token_id_lists: A handful of short (~10-20 token) example
            sentences, as SentencePiece token id lists.
        device: Device to run inference on.

    Returns:
        dict with `entropy_matrix` and `distance_matrix` (each a
        (n_layer, n_head) nested list, JSON-serializable), plus
        `raw_attention_first_example`: {layer_idx: (n_head, T, T) tensor}
        for heatmap plotting of the first example sentence.
    """
    model.eval()
    n_layer = model.cfg.n_layer
    n_head = model.cfg.n_head
    entropy_sum = torch.zeros(n_layer, n_head)
    distance_sum = torch.zeros(n_layer, n_head)
    raw_attention_first_example = None

    for i, ids in enumerate(example_token_id_lists):
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        model(idx)  # forward pass populates last_attn_weights on every block

        for layer_idx, block in enumerate(model.blocks):
            attn = block.attn.last_attn_weights[0]  # (n_head, T, T), squeeze batch dim
            entropy_sum[layer_idx] += compute_entropy_per_head(attn).cpu()
            distance_sum[layer_idx] += compute_mean_distance_per_head(attn).cpu()

        if i == 0:
            raw_attention_first_example = {
                layer_idx: block.attn.last_attn_weights[0].cpu()
                for layer_idx, block in enumerate(model.blocks)
            }

    n = len(example_token_id_lists)
    return {
        "entropy_matrix": (entropy_sum / n).tolist(),
        "distance_matrix": (distance_sum / n).tolist(),
        "raw_attention_first_example": raw_attention_first_example,
    }


def plot_attention_heatmap(
    attn_2d,
    token_strs: List[str],
    title: str,
    output_path: str,
    font_name: str = None,
) -> None:
    """
    Render one head's (T, T) attention matrix as a labeled heatmap: query
    position on the y-axis, key position on the x-axis, a colorbar as the
    weight scale, and tokenizer piece strings as tick labels.

    Args:
        font_name: A matplotlib-registered font family that can render the
            token pieces' script (e.g. "Nirmala UI" for Gurmukhi, "Segoe
            UI" for Perso-Arabic on Windows — matplotlib's default DejaVu
            Sans has no glyphs for either and would render empty boxes).
            If None, the matplotlib default is used as-is.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(attn_2d, cmap="viridis", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Key position")
    ax.set_ylabel("Query position")
    ax.set_xticks(range(len(token_strs)))
    ax.set_xticklabels(token_strs, rotation=90, fontsize=8, fontname=font_name)
    ax.set_yticks(range(len(token_strs)))
    ax.set_yticklabels(token_strs, fontsize=8, fontname=font_name)
    fig.colorbar(im, ax=ax, label="Attention weight")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_layer_head_summary(
    matrix: List[List[float]],
    title: str,
    colorbar_label: str,
    output_path: str,
) -> None:
    """
    Render a (n_layer, n_head) summary matrix (entropy or mean distance) as
    a labeled heatmap — layer on the y-axis, head on the x-axis.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="magma", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    fig.colorbar(im, ax=ax, label=colorbar_label)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
