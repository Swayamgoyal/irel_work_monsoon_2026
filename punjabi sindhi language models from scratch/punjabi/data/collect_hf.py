"""
Punjabi (Model H) — HuggingFace Dataset Downloader
====================================================
Downloads pre-existing public corpora from HuggingFace for the Punjabi
(Gurmukhi) language model. These constitute the ~80% "downloaded" portion
of the training corpus.

Sources:
  1. wikimedia/wikipedia (Punjabi Wikipedia dump) — always works
  2. SLPG/Punjabi_Transliteration_Corpus (6.3M sentence pairs)
  3. ai4bharat/sangraha (Punjabi verified subset)
  4. aakashMeghwar01/sindhi-corpus-505m — skipped (wrong language)

Usage:
    python collect_hf.py --output_dir punjabi/data/raw/downloaded
    python collect_hf.py --output_dir punjabi/data/raw/downloaded --max_docs 5000
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime

from datasets import load_dataset
from tqdm import tqdm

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
# Helper functions
# ---------------------------------------------------------------------------
def save_texts(texts: list, output_path: str, source_name: str) -> dict:
    """
    Save a list of text strings to a plain-text file (one document per line).
    Returns metadata dict with counts and file path.

    Args:
        texts: List of text strings (one per document).
        output_path: Path to the output .txt file.
        source_name: Name of the data source for logging.

    Returns:
        Dictionary containing document count, character count, and file path.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    total_chars = 0
    doc_count = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for text in texts:
            text = text.strip()
            if text:
                f.write(text + "\n")
                total_chars += len(text)
                doc_count += 1

    logger.info(
        f"[{source_name}] Saved {doc_count:,} documents "
        f"({total_chars:,} chars) -> {output_path}"
    )
    return {
        "source": source_name,
        "documents": doc_count,
        "characters": total_chars,
        "file": output_path,
    }


def is_gurmukhi(text: str, min_ratio: float = 0.3) -> bool:
    """
    Check if text contains a meaningful amount of Gurmukhi script.

    Args:
        text: Input text.
        min_ratio: Minimum ratio of Gurmukhi chars to alpha chars.

    Returns:
        True if text passes the Gurmukhi ratio check.
    """
    if not text:
        return False
    gurmukhi = sum(1 for c in text if '\u0A00' <= c <= '\u0A7F')
    alpha = sum(1 for c in text if c.isalpha())
    if alpha == 0:
        return False
    return (gurmukhi / alpha) >= min_ratio


# ---------------------------------------------------------------------------
# Download functions for each source
# ---------------------------------------------------------------------------

def download_wikipedia(output_dir: str, max_docs: int = None) -> dict:
    """
    Download Punjabi Wikipedia articles from wikimedia/wikipedia.
    This is the most reliable source — always works without auth.

    Args:
        output_dir: Directory to save raw text files.
        max_docs: Optional limit on number of documents.

    Returns:
        Metadata dict with download statistics.
    """
    logger.info("Downloading Punjabi Wikipedia...")
    output_path = os.path.join(output_dir, "wikipedia_punjabi.txt")

    try:
        ds = load_dataset(
            "wikimedia/wikipedia",
            "20231101.pa",
            split="train",
        )

        texts = []
        for example in tqdm(ds, desc="wikipedia"):
            text = example.get("text", "")
            if text and len(text.strip()) > 50:
                texts.append(text.strip())
            if max_docs and len(texts) >= max_docs:
                break

        return save_texts(texts, output_path, "wikipedia")

    except Exception as e:
        logger.error(f"Error downloading Wikipedia: {e}")
        return {"source": "wikipedia", "documents": 0, "characters": 0, "error": str(e)}


def download_sangraha_unverified(output_dir: str, max_docs: int = None) -> dict:
    """
    Download Punjabi text from ai4bharat/sangraha (unverified subset).
    Additional Punjabi data from web crawls.

    Args:
        output_dir: Directory to save raw text files.
        max_docs: Optional limit on number of documents.

    Returns:
        Metadata dict with download statistics.
    """
    logger.info("Downloading ai4bharat/sangraha (Punjabi UNVERIFIED subset)...")
    output_path = os.path.join(output_dir, "sangraha_unverified_punjabi.txt")

    try:
        ds = load_dataset(
            "ai4bharat/sangraha",
            name="unverified",
            split="pan",
            streaming=True,
        )

        texts = []
        for example in tqdm(ds, desc="sangraha_unverified"):
            text = example.get("text", "")
            if text and len(text.strip()) > 20:
                texts.append(text.strip())
            if max_docs and len(texts) >= max_docs:
                break

        return save_texts(texts, output_path, "sangraha_unverified")

    except Exception as e:
        logger.warning(f"Error downloading sangraha unverified: {e}")
        return {"source": "sangraha_unverified", "documents": 0, "characters": 0, "error": str(e)}


def download_sangraha(output_dir: str, max_docs: int = None) -> dict:
    """
    Download Punjabi text from ai4bharat/sangraha (verified subset).
    Falls back to alternative datasets if this fails.

    Args:
        output_dir: Directory to save raw text files.
        max_docs: Optional limit on number of documents to download.

    Returns:
        Metadata dict with download statistics.
    """
    logger.info("Downloading ai4bharat/sangraha (Punjabi verified subset)...")
    output_path = os.path.join(output_dir, "sangraha_punjabi.txt")

    try:
        ds = load_dataset(
            "ai4bharat/sangraha",
            name="verified",
            split="pan",
            streaming=True,
        )

        texts = []
        for i, example in enumerate(tqdm(ds, desc="sangraha")):
            # Already filtered to Punjabi via split='pan'
            text = example.get("text", "")
            if text and len(text.strip()) > 20:
                texts.append(text.strip())
            if max_docs and len(texts) >= max_docs:
                break

        return save_texts(texts, output_path, "sangraha")

    except Exception as e:
        logger.warning(f"Error downloading sangraha: {e}")
        logger.info("Sangraha failed — continuing with other sources.")
        return {"source": "sangraha", "documents": 0, "characters": 0, "error": str(e)}


def download_punjabi_news(output_dir: str, max_docs: int = None) -> dict:
    """
    Download Punjabi news data from publicly available HF datasets.
    Tries multiple news/instruction datasets as fallbacks.

    Args:
        output_dir: Directory to save raw text files.
        max_docs: Optional limit on number of documents.

    Returns:
        Metadata dict with download statistics.
    """
    logger.info("Downloading Punjabi text datasets (news/instruction)...")
    output_path = os.path.join(output_dir, "punjabi_misc.txt")

    # Try multiple smaller datasets as additional sources
    datasets_to_try = [
        ("InfoBayAI/Punjabi-Non-STEM-Textbook-Dataset", None),
        ("DebasishDhal99/punjabi-instruction-dataset", None),
    ]

    all_texts = []
    for ds_name, ds_config in datasets_to_try:
        try:
            logger.info(f"  Trying {ds_name}...")
            ds = load_dataset(
                ds_name,
                ds_config,
                split="train",
                streaming=True,
            )
            count = 0
            for example in tqdm(ds, desc=ds_name.split("/")[-1]):
                # Try multiple field names
                text = (
                    example.get("text", "")
                    or example.get("content", "")
                    or example.get("output", "")
                    or example.get("instruction", "")
                )
                if text and len(text.strip()) > 20:
                    all_texts.append(text.strip())
                    count += 1
                if max_docs and len(all_texts) >= max_docs:
                    break
            logger.info(f"  Got {count:,} docs from {ds_name}")
        except Exception as e:
            logger.warning(f"  Failed {ds_name}: {e}")
            continue

        if max_docs and len(all_texts) >= max_docs:
            break

    return save_texts(all_texts, output_path, "punjabi_misc")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """
    Main entry point. Downloads all HuggingFace sources for Punjabi and
    saves metadata about each download.
    """
    parser = argparse.ArgumentParser(
        description="Download Punjabi (Gurmukhi) datasets from HuggingFace"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="punjabi/data/raw/downloaded",
        help="Directory to save downloaded text files",
    )
    parser.add_argument(
        "--max_docs",
        type=int,
        default=None,
        help="Max documents per source (for testing; omit for full download)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Max docs per source: {args.max_docs or 'unlimited'}")

    # Download all sources
    results = []
    results.append(download_wikipedia(args.output_dir, args.max_docs))
    results.append(download_sangraha(args.output_dir, args.max_docs))
    results.append(download_sangraha_unverified(args.output_dir, args.max_docs))
    results.append(download_punjabi_news(args.output_dir, args.max_docs))

    # Save download metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "language": "punjabi",
        "script": "gurmukhi",
        "collection_type": "downloaded",
        "sources": results,
        "total_documents": sum(r.get("documents", 0) for r in results),
        "total_characters": sum(r.get("characters", 0) for r in results),
    }

    metadata_path = os.path.join(args.output_dir, "download_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"\n{'='*60}")
    logger.info(f"Download Summary — Punjabi (Model H)")
    logger.info(f"{'='*60}")
    for r in results:
        logger.info(f"  {r.get('source', 'unknown'):20s}: {r.get('documents', 0):>10,} docs")
    logger.info(f"  {'TOTAL':20s}: {metadata['total_documents']:>10,} docs")
    logger.info(f"  {'TOTAL CHARS':20s}: {metadata['total_characters']:>10,} chars")
    logger.info(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
