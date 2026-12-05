"""
Punjabi (Model H) — Tokenizer Training
=========================================
Trains a SentencePiece tokenizer (Unigram model) from scratch on the
Punjabi training corpus. Experiments with multiple vocabulary sizes to
find the best trade-off between fertility and unknown-token rate.

Usage:
    python train_tokenizer.py --input punjabi/data/final/train.txt \
                              --output_dir punjabi/tokenizer/vocab
    python train_tokenizer.py --input punjabi/data/final/train.txt \
                              --output_dir punjabi/tokenizer/vocab \
                              --vocab_size 32000
"""

import os
import sys
import json
import argparse
import logging
import tempfile
from datetime import datetime

import sentencepiece as spm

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
# Tokenizer Training
# ---------------------------------------------------------------------------

def prepare_training_data(
    input_path: str, output_path: str, max_sentences: int = 5_000_000
) -> int:
    """
    Prepare a subsample of the training data for tokenizer training.
    SentencePiece works best with a manageable subset rather than the
    full corpus for vocabulary learning.

    Args:
        input_path: Path to the full training corpus.
        output_path: Path to write the subsampled data.
        max_sentences: Maximum number of sentences to include.

    Returns:
        Number of sentences written.
    """
    logger.info(f"Preparing training data (max {max_sentences:,} sentences)...")
    count = 0
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if line:
                fout.write(line + "\n")
                count += 1
                if count >= max_sentences:
                    break
    logger.info(f"Prepared {count:,} sentences for tokenizer training")
    return count


def train_sentencepiece(
    input_path: str,
    model_prefix: str,
    vocab_size: int = 32000,
    model_type: str = "unigram",
    character_coverage: float = 0.9995,
    num_threads: int = 4,
) -> str:
    """
    Train a SentencePiece tokenizer from scratch.

    Args:
        input_path: Path to training text file.
        model_prefix: Prefix for output model files (.model, .vocab).
        vocab_size: Target vocabulary size.
        model_type: 'unigram' or 'bpe'.
        character_coverage: Fraction of characters to cover in the vocab.
        num_threads: Number of threads for training.

    Returns:
        Path to the trained .model file.
    """
    logger.info(f"Training SentencePiece ({model_type}) tokenizer...")
    logger.info(f"  Vocab size: {vocab_size}")
    logger.info(f"  Character coverage: {character_coverage}")
    logger.info(f"  Model prefix: {model_prefix}")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(model_prefix), exist_ok=True)

    spm.SentencePieceTrainer.train(
        input=input_path,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        num_threads=num_threads,
        # Special tokens
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<bos>",
        eos_piece="<eos>",
        # Training parameters
        input_sentence_size=5_000_000,
        shuffle_input_sentence=True,
        max_sentence_length=8192,
        # Normalization — keep minimal to preserve script
        normalization_rule_name="identity",
        remove_extra_whitespaces=True,
        # Byte fallback for handling rare characters
        byte_fallback=True,
        # Split digits into individual tokens for efficiency
        split_digits=True,
        # Reserve symbols for Phase 3 reasoning finetuning
        user_defined_symbols=["<sep>", "<mask>", "<ans>"],
    )

    model_path = f"{model_prefix}.model"
    vocab_path = f"{model_prefix}.vocab"
    logger.info(f"Model saved to {model_path}")
    logger.info(f"Vocab saved to {vocab_path}")

    return model_path


def train_multiple_sizes(
    input_path: str,
    output_dir: str,
    vocab_sizes: list,
    model_type: str = "unigram",
    character_coverage: float = 0.9995,
) -> dict:
    """
    Train tokenizers with multiple vocabulary sizes for comparison.

    Args:
        input_path: Path to training text file.
        output_dir: Directory for output models.
        vocab_sizes: List of vocabulary sizes to try.
        model_type: 'unigram' or 'bpe'.
        character_coverage: Character coverage.

    Returns:
        Dictionary mapping vocab_size -> model_path.
    """
    models = {}
    for vs in vocab_sizes:
        prefix = os.path.join(output_dir, f"punjabi_sp_{vs}")
        try:
            model_path = train_sentencepiece(
                input_path=input_path,
                model_prefix=prefix,
                vocab_size=vs,
                model_type=model_type,
                character_coverage=character_coverage,
            )
            models[vs] = model_path
            logger.info(f"✓ Trained vocab_size={vs}")
        except Exception as e:
            logger.error(f"✗ Failed vocab_size={vs}: {e}")
    return models


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """
    Main entry point. Trains SentencePiece tokenizer(s) for Punjabi.
    """
    parser = argparse.ArgumentParser(
        description="Train SentencePiece tokenizer for Punjabi (Model H)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="punjabi/data/final/train.txt",
        help="Path to training corpus",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="punjabi/tokenizer/vocab",
        help="Directory to save tokenizer models",
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=None,
        help="Single vocab size to train (if set, skips multi-size experiment)",
    )
    parser.add_argument(
        "--vocab_sizes",
        type=str,
        default="16000,32000,48000",
        help="Comma-separated list of vocab sizes to try",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="unigram",
        choices=["unigram", "bpe"],
        help="SentencePiece model type",
    )
    parser.add_argument(
        "--character_coverage",
        type=float,
        default=0.9995,
        help="Character coverage for tokenizer",
    )
    parser.add_argument(
        "--max_sentences",
        type=int,
        default=5_000_000,
        help="Max sentences for tokenizer training",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        logger.error("Run the data pipeline first (collect -> preprocess -> split)")
        sys.exit(1)

    # Prepare subsampled training data
    train_data_path = os.path.join(args.output_dir, "tokenizer_train_data.txt")
    num_sentences = prepare_training_data(args.input, train_data_path, args.max_sentences)

    if args.vocab_size:
        # Single vocab size
        prefix = os.path.join(args.output_dir, f"punjabi_sp_{args.vocab_size}")
        model_path = train_sentencepiece(
            input_path=train_data_path,
            model_prefix=prefix,
            vocab_size=args.vocab_size,
            model_type=args.model_type,
            character_coverage=args.character_coverage,
        )
        models = {args.vocab_size: model_path}
    else:
        # Multiple vocab sizes
        sizes = [int(s.strip()) for s in args.vocab_sizes.split(",")]
        models = train_multiple_sizes(
            input_path=train_data_path,
            output_dir=args.output_dir,
            vocab_sizes=sizes,
            model_type=args.model_type,
            character_coverage=args.character_coverage,
        )

    # Save training metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "language": "punjabi",
        "model_type": args.model_type,
        "character_coverage": args.character_coverage,
        "training_sentences": num_sentences,
        "trained_models": {str(k): v for k, v in models.items()},
    }

    metadata_path = os.path.join(args.output_dir, "training_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info(f"Tokenizer Training Summary — Punjabi (Model H)")
    logger.info(f"{'='*60}")
    logger.info(f"  Model type: {args.model_type}")
    logger.info(f"  Character coverage: {args.character_coverage}")
    logger.info(f"  Training sentences: {num_sentences:,}")
    for vs, path in models.items():
        logger.info(f"  Vocab {vs}: {path}")
    logger.info(f"Metadata saved to {metadata_path}")
    logger.info("Run analyze_tokenizer.py to compare models and select the best.")


if __name__ == "__main__":
    main()
