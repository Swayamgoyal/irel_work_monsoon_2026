"""
Punjabi (Model H) — Tokenizer Analysis
=========================================
Analyzes trained SentencePiece tokenizers: computes fertility, unknown-token
rate, token frequency distribution, average characters per token, and
generates tokenization examples. Helps select the best vocabulary size.

Usage:
    python analyze_tokenizer.py --model_dir punjabi/tokenizer/vocab \
                                --val_data punjabi/data/final/val.txt \
                                --output_dir punjabi/tokenizer/analysis
"""

import os
import sys
import json
import argparse
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path

import sentencepiece as spm
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Setup logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------

def compute_fertility(sp_model: spm.SentencePieceProcessor, texts: list) -> float:
    """
    Compute fertility: average number of tokens per whitespace-delimited word.
    Lower fertility = more efficient tokenization.

    Args:
        sp_model: Loaded SentencePiece model.
        texts: List of text strings.

    Returns:
        Average fertility.
    """
    total_tokens = 0
    total_words = 0

    for text in texts:
        words = text.split()
        total_words += len(words)
        tokens = sp_model.encode(text, out_type=str)
        total_tokens += len(tokens)

    return total_tokens / total_words if total_words > 0 else 0


def compute_unk_rate(sp_model: spm.SentencePieceProcessor, texts: list) -> float:
    """
    Compute the unknown token rate on given texts.

    Args:
        sp_model: Loaded SentencePiece model.
        texts: List of text strings.

    Returns:
        Fraction of tokens that are <unk>.
    """
    total_tokens = 0
    unk_tokens = 0
    unk_id = sp_model.piece_to_id("<unk>")

    for text in texts:
        ids = sp_model.encode(text, out_type=int)
        total_tokens += len(ids)
        unk_tokens += sum(1 for t in ids if t == unk_id)

    return unk_tokens / total_tokens if total_tokens > 0 else 0


def compute_avg_chars_per_token(sp_model: spm.SentencePieceProcessor, texts: list) -> float:
    """
    Compute average characters per token.

    Args:
        sp_model: Loaded SentencePiece model.
        texts: List of text strings.

    Returns:
        Average characters per token.
    """
    total_chars = 0
    total_tokens = 0

    for text in texts:
        total_chars += len(text)
        tokens = sp_model.encode(text, out_type=str)
        total_tokens += len(tokens)

    return total_chars / total_tokens if total_tokens > 0 else 0


def get_token_frequency_distribution(
    sp_model: spm.SentencePieceProcessor, texts: list
) -> Counter:
    """
    Get frequency distribution of tokens across the given texts.

    Args:
        sp_model: Loaded SentencePiece model.
        texts: List of text strings.

    Returns:
        Counter mapping token strings to counts.
    """
    freq = Counter()
    for text in texts:
        tokens = sp_model.encode(text, out_type=str)
        freq.update(tokens)
    return freq


def get_tokenization_examples(
    sp_model: spm.SentencePieceProcessor, texts: list, num_examples: int = 15
) -> list:
    """
    Generate tokenization examples showing original text and its tokenized form.

    Args:
        sp_model: Loaded SentencePiece model.
        texts: List of text strings.
        num_examples: Number of examples to generate.

    Returns:
        List of dicts with 'original', 'tokens', and 'ids'.
    """
    examples = []
    for text in texts[:num_examples]:
        text_short = text[:150]  # Limit length for readability
        tokens = sp_model.encode(text_short, out_type=str)
        ids = sp_model.encode(text_short, out_type=int)
        examples.append({
            "original": text_short,
            "tokens": tokens,
            "ids": ids,
            "num_tokens": len(tokens),
        })
    return examples


def plot_token_frequency(
    freq: Counter, output_path: str, title: str, top_n: int = 50
):
    """
    Plot token frequency distribution (top-N most frequent tokens).

    Args:
        freq: Counter mapping tokens to counts.
        output_path: Path to save the plot.
        title: Plot title.
        top_n: Number of top tokens to plot.
    """
    most_common = freq.most_common(top_n)
    tokens = [t for t, c in most_common]
    counts = [c for t, c in most_common]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(range(len(tokens)), counts, color='steelblue')
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=90, fontsize=7)
    ax.set_xlabel("Token")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved token frequency plot to {output_path}")


def plot_token_length_distribution(
    sp_model: spm.SentencePieceProcessor, output_path: str, title: str
):
    """
    Plot the distribution of token lengths (in characters) in the vocabulary.

    Args:
        sp_model: Loaded SentencePiece model.
        output_path: Path to save the plot.
        title: Plot title.
    """
    lengths = []
    for i in range(sp_model.get_piece_size()):
        piece = sp_model.id_to_piece(i)
        # Remove the leading ▁ (sentence piece marker) for length calculation
        clean_piece = piece.lstrip('▁')
        if clean_piece and not piece.startswith('<'):
            lengths.append(len(clean_piece))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(lengths, bins=range(1, max(lengths) + 2), color='coral',
            edgecolor='black', alpha=0.7)
    ax.set_xlabel("Token Length (characters)")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.axvline(x=np.mean(lengths), color='red', linestyle='--',
               label=f'Mean: {np.mean(lengths):.1f}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved token length distribution to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """
    Main entry point. Analyzes all trained tokenizer models for Punjabi
    and generates a comparison report.
    """
    parser = argparse.ArgumentParser(
        description="Analyze Punjabi (Model H) tokenizers"
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="punjabi/tokenizer/vocab",
        help="Directory containing trained .model files",
    )
    parser.add_argument(
        "--val_data",
        type=str,
        default="punjabi/data/final/val.txt",
        help="Validation data for analysis",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="punjabi/tokenizer/analysis",
        help="Directory to save analysis results",
    )
    parser.add_argument(
        "--max_lines",
        type=int,
        default=10000,
        help="Max lines to use for analysis",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load validation data
    logger.info(f"Loading validation data from {args.val_data}...")
    texts = []
    if os.path.exists(args.val_data):
        with open(args.val_data, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= args.max_lines:
                    break
                line = line.strip()
                if line:
                    texts.append(line)
    else:
        logger.error(f"Validation file not found: {args.val_data}")
        sys.exit(1)

    logger.info(f"Loaded {len(texts):,} validation lines")

    # Find all .model files
    model_dir = Path(args.model_dir)
    model_files = sorted(model_dir.glob("*.model"))
    logger.info(f"Found {len(model_files)} model(s) to analyze")

    if not model_files:
        logger.error("No .model files found! Run train_tokenizer.py first.")
        sys.exit(1)

    # Analyze each model
    results = {}
    for model_path in model_files:
        logger.info(f"\nAnalyzing {model_path.name}...")

        sp = spm.SentencePieceProcessor()
        sp.load(str(model_path))

        vocab_size = sp.get_piece_size()
        fertility = compute_fertility(sp, texts)
        unk_rate = compute_unk_rate(sp, texts)
        avg_chars = compute_avg_chars_per_token(sp, texts)
        freq = get_token_frequency_distribution(sp, texts[:2000])
        examples = get_tokenization_examples(sp, texts, num_examples=15)

        result = {
            "model_file": str(model_path),
            "vocab_size": vocab_size,
            "fertility": round(fertility, 4),
            "unk_rate": round(unk_rate, 6),
            "avg_chars_per_token": round(avg_chars, 3),
            "top_50_tokens": freq.most_common(50),
            "tokenization_examples": examples,
        }
        results[model_path.stem] = result

        logger.info(f"  Vocab size:          {vocab_size}")
        logger.info(f"  Fertility:           {fertility:.4f}")
        logger.info(f"  Unknown rate:        {unk_rate:.6f}")
        logger.info(f"  Avg chars/token:     {avg_chars:.3f}")

        # Generate plots
        plot_token_frequency(
            freq,
            os.path.join(args.output_dir, f"{model_path.stem}_token_freq.png"),
            f"Top-50 Token Frequencies — Punjabi ({model_path.stem})",
        )
        plot_token_length_distribution(
            sp,
            os.path.join(args.output_dir, f"{model_path.stem}_token_lengths.png"),
            f"Token Length Distribution — Punjabi ({model_path.stem})",
        )

    # Save analysis report
    report = {
        "timestamp": datetime.now().isoformat(),
        "language": "punjabi",
        "validation_lines_used": len(texts),
        "models": results,
    }

    report_path = os.path.join(args.output_dir, "tokenizer_analysis.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"\nAnalysis report saved to {report_path}")

    # Print comparison table
    logger.info(f"\n{'='*70}")
    logger.info(f"  TOKENIZER COMPARISON — Punjabi (Model H)")
    logger.info(f"{'='*70}")
    logger.info(f"  {'Model':<25s} {'Vocab':>8s} {'Fertility':>10s} {'UNK Rate':>10s} {'Chars/Tok':>10s}")
    logger.info(f"  {'-'*63}")
    for name, r in results.items():
        logger.info(
            f"  {name:<25s} {r['vocab_size']:>8,} {r['fertility']:>10.4f} "
            f"{r['unk_rate']:>10.6f} {r['avg_chars_per_token']:>10.3f}"
        )
    logger.info(f"{'='*70}")
    logger.info("Select the model with the best fertility/UNK trade-off.")


if __name__ == "__main__":
    main()
