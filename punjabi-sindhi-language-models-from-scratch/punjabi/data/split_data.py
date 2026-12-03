"""
Punjabi (Model H) — Train/Validation/Test Split
==================================================
Splits the cleaned corpus into train, validation, and test sets
using deterministic hash-based assignment for reproducibility.

Default split ratios: 80% train / 10% validation / 10% test
Splitting is done at the document (line) level to avoid data leakage.

Usage:
    python split_data.py [--input FILE] [--output_dir DIR] [--train_ratio 0.80]

Example:
    python split_data.py --input punjabi/data/processed/corpus_cleaned.txt \\
                         --output_dir punjabi/data/final
"""

import os
import sys
import json
import hashlib
import argparse
import logging
from datetime import datetime

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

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
# Splitting logic
# ---------------------------------------------------------------------------

def deterministic_split(line: str, train_ratio: float = 0.80, val_ratio: float = 0.10) -> str:
    """
    Deterministically assign a line to train/val/test based on its SHA-256 hash.
    This ensures the same line always goes to the same split, regardless
    of input ordering, making splits fully reproducible.

    Args:
        line: Text line to assign.
        train_ratio: Fraction of data for training (default: 0.80).
        val_ratio: Fraction of data for validation (default: 0.10).

    Returns:
        Split name: 'train', 'val', or 'test'.
    """
    h = int(hashlib.sha256(line.encode('utf-8')).hexdigest(), 16)
    bucket = (h % 10000) / 10000.0  # value in [0, 1)

    if bucket < train_ratio:
        return "train"
    elif bucket < train_ratio + val_ratio:
        return "val"
    else:
        return "test"


def main():
    """
    Main entry point. Reads the cleaned corpus, splits into train/val/test,
    and saves each split as a separate file along with split statistics.
    """
    parser = argparse.ArgumentParser(
        description="Split Punjabi cleaned corpus into train/val/test"
    )
    parser.add_argument(
        "--input", type=str,
        default="punjabi/data/processed/corpus_cleaned.txt",
        help="Path to the cleaned corpus file",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="punjabi/data/final",
        help="Directory to save split files",
    )
    parser.add_argument(
        "--train_ratio", type=float, default=0.80,
        help="Fraction of data for training (default: 0.80)",
    )
    parser.add_argument(
        "--val_ratio", type=float, default=0.10,
        help="Fraction of data for validation (default: 0.10)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        logger.error("Run preprocess.py first!")
        sys.exit(1)

    # Count total lines first for progress bar
    logger.info(f"Counting lines in {args.input}...")
    with open(args.input, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)
    logger.info(f"Total lines: {total_lines:,}")

    # Open output files
    split_files = {}
    split_counts = {"train": 0, "val": 0, "test": 0}
    split_chars = {"train": 0, "val": 0, "test": 0}

    for split_name in ["train", "val", "test"]:
        path = os.path.join(args.output_dir, f"{split_name}.txt")
        split_files[split_name] = open(path, "w", encoding="utf-8")

    # Split the data
    with open(args.input, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total_lines, desc="Splitting"):
            line = line.strip()
            if not line:
                continue

            split = deterministic_split(line, args.train_ratio, args.val_ratio)
            split_files[split].write(line + "\n")
            split_counts[split] += 1
            split_chars[split] += len(line)

    # Close files
    for fh in split_files.values():
        fh.close()

    # Compute statistics
    total_docs = sum(split_counts.values())
    total_chars_all = sum(split_chars.values())
    test_ratio = round(1.0 - args.train_ratio - args.val_ratio, 4)

    # Save split metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "language": "punjabi",
        "script": "gurmukhi",
        "model_designation": "H (Higher-resource)",
        "input_file": args.input,
        "split_ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": test_ratio,
        },
        "split_counts": split_counts,
        "split_characters": split_chars,
        "split_fractions": {
            k: round(v / total_docs, 4) if total_docs > 0 else 0
            for k, v in split_counts.items()
        },
        "total_documents": total_docs,
        "total_characters": total_chars_all,
        "output_files": {
            split: os.path.join(args.output_dir, f"{split}.txt")
            for split in ["train", "val", "test"]
        },
    }

    metadata_path = os.path.join(args.output_dir, "split_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Print summary
    logger.info(f"\n{'=' * 60}")
    logger.info(f"  SPLIT SUMMARY — Punjabi (Model H)")
    logger.info(f"{'=' * 60}")
    for split in ["train", "val", "test"]:
        frac = split_counts[split] / total_docs * 100 if total_docs > 0 else 0
        est_tokens = int(split_chars[split] / 4.296)
        logger.info(
            f"  {split:5s}: {split_counts[split]:>12,} docs "
            f"({frac:5.1f}%) — {split_chars[split]:>14,} chars — ~{est_tokens:>12,} tokens"
        )
    logger.info(f"  {'TOTAL':5s}: {total_docs:>12,} docs")
    logger.info(f"  Metadata saved to {metadata_path}")
    logger.info(f"{'=' * 60}")


if __name__ == "__main__":
    main()
