"""
Punjabi (Model H) — attention analysis: heatmaps for an early and a late
layer, per-(layer, head) entropy and mean attention distance summaries, and
a re-run of the empirical causal-mask verification against this trained
checkpoint (Phase 2 spec section 2.3, "Attention analysis").

Usage:
    python -m punjabi.eval.run_attention_eval
"""

import argparse
import json
import os
import random

import sentencepiece as spm
import torch

from common.eval.attention_analysis import (
    analyze_attention,
    plot_attention_heatmap,
    plot_layer_head_summary,
)
from common.tests.test_causal_mask import run_verification
from common.train.checkpoint import load_model_from_checkpoint
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

N_EXAMPLES = 3
MIN_TOKENS, MAX_TOKENS = 10, 20
HEADS_TO_PLOT = 4


def sample_short_examples(txt_path: str, sp, n: int, min_tok: int, max_tok: int, seed: int) -> list:
    """Seeded sample of `n` short documents (min_tok..max_tok SentencePiece tokens) for legible heatmaps."""
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    rng = random.Random(seed)
    indices = list(range(len(lines)))
    rng.shuffle(indices)

    examples = []
    for idx in indices:
        ids = sp.encode(lines[idx], out_type=int)
        if min_tok <= len(ids) <= max_tok:
            examples.append(ids)
        if len(examples) >= n:
            break
    return examples


def main():
    parser = argparse.ArgumentParser(description="Punjabi attention analysis")
    parser.add_argument("--checkpoint", type=str, default="punjabi/model/checkpoints/best.pt")
    parser.add_argument("--sp_model", type=str, default="punjabi/tokenizer/vocab/punjabi_sp_32000.model")
    parser.add_argument("--val_txt", type=str, default="punjabi/data/final/val.txt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figures_dir", type=str, default="report/figures/punjabi")
    parser.add_argument("--output", type=str, default="punjabi/eval/results/attention_summary.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(args.checkpoint, device)
    sp = spm.SentencePieceProcessor(model_file=args.sp_model)
    logger.info(f"[punjabi] Loaded checkpoint (step {ckpt['step']:,}) and tokenizer.")

    # Re-verify the empirical causal-mask property against this trained
    # checkpoint (not just a random-init model), so the report can cite
    # evidence from the actually-submitted weights.
    mask_result = run_verification(model, device, seq_len=64, split_point=32)

    examples = sample_short_examples(args.val_txt, sp, N_EXAMPLES, MIN_TOKENS, MAX_TOKENS, args.seed)
    logger.info(f"[punjabi] Sampled {len(examples)} short example sentences for attention analysis.")

    result = analyze_attention(model, examples, device)
    entropy_matrix = result["entropy_matrix"]
    distance_matrix = result["distance_matrix"]
    raw_attn = result["raw_attention_first_example"]  # {layer_idx: (n_head, T, T)}

    # SentencePiece's "▁" (lower one-eighth block) word-boundary marker
    # isn't in most fonts' glyph sets (it's a Unicode block-drawing char,
    # unrelated to Gurmukhi/Arabic coverage) - swapped for a plain
    # underscore purely for figure legibility.
    token_strs = [sp.id_to_piece(t).replace("▁", "_") for t in examples[0]]
    example_text = sp.decode(examples[0])

    os.makedirs(args.figures_dir, exist_ok=True)
    early_layer, late_layer = 0, model.cfg.n_layer - 1
    for layer_idx in [early_layer, late_layer]:
        attn = raw_attn[layer_idx]  # (n_head, T, T)
        for head_idx in range(min(HEADS_TO_PLOT, model.cfg.n_head)):
            title = f"Punjabi Model H — Layer {layer_idx}, Head {head_idx} — Attention Weights"
            out_path = os.path.join(args.figures_dir, f"attn_L{layer_idx}_H{head_idx}.png")
            # "Nirmala UI" is Windows' pan-Indic Unicode font (covers
            # Gurmukhi); matplotlib's default DejaVu Sans has no Gurmukhi
            # glyphs at all and would render empty boxes for the tick labels.
            plot_attention_heatmap(attn[head_idx].numpy(), token_strs, title, out_path, font_name="Nirmala UI")
    logger.info(f"[punjabi] Saved attention heatmaps to {args.figures_dir}")

    plot_layer_head_summary(
        entropy_matrix, "Punjabi Model H — Attention Entropy by Layer/Head",
        "Entropy (nats)", os.path.join(args.figures_dir, "entropy_summary.png"),
    )
    plot_layer_head_summary(
        distance_matrix, "Punjabi Model H — Mean Attention Distance by Layer/Head",
        "Mean |query - key| position", os.path.join(args.figures_dir, "distance_summary.png"),
    )

    summary = {
        "language": "punjabi",
        "checkpoint_step": ckpt["step"],
        "example_sentence": example_text,
        "example_token_pieces": token_strs,
        "early_layer": early_layer,
        "late_layer": late_layer,
        "entropy_matrix": entropy_matrix,   # [layer][head]
        "distance_matrix": distance_matrix,  # [layer][head]
        "causal_mask_verification": mask_result,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"[punjabi] Saved attention summary to {args.output}")


if __name__ == "__main__":
    main()
