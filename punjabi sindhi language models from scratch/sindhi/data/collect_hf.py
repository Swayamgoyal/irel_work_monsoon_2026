"""
Sindhi (Model L) — HuggingFace Dataset Downloader
====================================================
Downloads pre-existing public corpora from HuggingFace for the Sindhi
(Arabic-script) language model. These constitute the ~80% "downloaded"
portion of the training corpus.

Sources:
  1. aakashMeghwar01/sindhi-corpus-505m (505M token corpus)
  2. sherrycodes911/Sindhi-NLP-Corpus
  3. ambile-official/Sindhi_Mega_Corpus_118_Million_Tokens
  4. shaikhsalman/sindhi-llm-corpus

Usage:
    python collect_hf.py --output_dir sindhi/data/raw/downloaded
    python collect_hf.py --output_dir sindhi/data/raw/downloaded --max_docs 5000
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


def is_arabic_script(text: str, min_ratio: float = 0.3) -> bool:
    """
    Check if text contains a meaningful amount of Arabic-script characters.

    Args:
        text: Input text.
        min_ratio: Minimum ratio of Arabic chars to alpha chars.

    Returns:
        True if text passes the Arabic-script ratio check.
    """
    if not text:
        return False
    arabic = sum(
        1 for c in text
        if ('\u0600' <= c <= '\u06FF')
        or ('\u0750' <= c <= '\u077F')
        or ('\u08A0' <= c <= '\u08FF')
        or ('\uFB50' <= c <= '\uFDFF')
        or ('\uFE70' <= c <= '\uFEFF')
    )
    alpha = sum(1 for c in text if c.isalpha())
    if alpha == 0:
        return False
    return (arabic / alpha) >= min_ratio


# ---------------------------------------------------------------------------
# Download functions for each source
# ---------------------------------------------------------------------------

def download_sindhi_corpus_505m(output_dir: str, max_docs: int = None) -> dict:
    """
    Download from aakashMeghwar01/sindhi-corpus-505m.
    A large 505M token Sindhi corpus — primary source.

    Args:
        output_dir: Directory to save raw text files.
        max_docs: Optional limit on number of documents.

    Returns:
        Metadata dict with download statistics.
    """
    logger.info("Downloading aakashMeghwar01/sindhi-corpus-505m...")
    output_path = os.path.join(output_dir, "sindhi_corpus_505m.txt")

    try:
        ds = load_dataset(
            "aakashMeghwar01/sindhi-corpus-505m",
            split="train",
            streaming=True,
        )

        texts = []
        for example in tqdm(ds, desc="sindhi-505m"):
            text = (
                example.get("text", "")
                or example.get("content", "")
                or example.get("sentence", "")
            )
            if text and len(text.strip()) > 20:
                texts.append(text.strip())
            if max_docs and len(texts) >= max_docs:
                break

        return save_texts(texts, output_path, "sindhi_505m")

    except Exception as e:
        logger.error(f"Error downloading sindhi-corpus-505m: {e}")
        return {"source": "sindhi_505m", "documents": 0, "characters": 0, "error": str(e)}


def download_sindhi_nlp_corpus(output_dir: str, max_docs: int = None) -> dict:
    """
    Download from sherrycodes911/Sindhi-NLP-Corpus.
    A curated Sindhi NLP corpus for LLM fine-tuning.

    Args:
        output_dir: Directory to save raw text files.
        max_docs: Optional limit on number of documents.

    Returns:
        Metadata dict with download statistics.
    """
    logger.info("Downloading sherrycodes911/Sindhi-NLP-Corpus...")
    output_path = os.path.join(output_dir, "sindhi_nlp_corpus.txt")

    try:
        ds = load_dataset(
            "sherrycodes911/Sindhi-NLP-Corpus",
            split="train",
            streaming=True,
        )

        texts = []
        for example in tqdm(ds, desc="sindhi-nlp"):
            text = (
                example.get("text", "")
                or example.get("content", "")
                or example.get("sentence", "")
            )
            if text and len(text.strip()) > 20:
                texts.append(text.strip())
            if max_docs and len(texts) >= max_docs:
                break

        return save_texts(texts, output_path, "sindhi_nlp")

    except Exception as e:
        logger.error(f"Error downloading Sindhi-NLP-Corpus: {e}")
        return {"source": "sindhi_nlp", "documents": 0, "characters": 0, "error": str(e)}


def download_sindhi_mega_corpus(output_dir: str, max_docs: int = None) -> dict:
    """
    Download from ambile-official/Sindhi_Mega_Corpus_118_Million_Tokens.
    A 118M token corpus from newspapers, Wikipedia, and literary works.

    Args:
        output_dir: Directory to save raw text files.
        max_docs: Optional limit on number of documents.

    Returns:
        Metadata dict with download statistics.
    """
    logger.info("Downloading ambile-official/Sindhi_Mega_Corpus_118_Million_Tokens...")
    output_path = os.path.join(output_dir, "sindhi_mega_corpus.txt")

    try:
        ds = load_dataset(
            "ambile-official/Sindhi_Mega_Corpus_118_Million_Tokens",
            split="train",
            streaming=True,
        )

        texts = []
        for example in tqdm(ds, desc="sindhi-mega"):
            text = (
                example.get("text", "")
                or example.get("content", "")
                or example.get("sentence", "")
            )
            if text and len(text.strip()) > 20:
                texts.append(text.strip())
            if max_docs and len(texts) >= max_docs:
                break

        return save_texts(texts, output_path, "sindhi_mega")

    except Exception as e:
        logger.error(f"Error downloading Sindhi Mega Corpus: {e}")
        return {"source": "sindhi_mega", "documents": 0, "characters": 0, "error": str(e)}


def download_sindhi_llm_corpus(output_dir: str, max_docs: int = None) -> dict:
    """
    Download from shaikhsalman/sindhi-llm-corpus.
    Another Sindhi text collection for LLM pretraining.

    Args:
        output_dir: Directory to save raw text files.
        max_docs: Optional limit on number of documents.

    Returns:
        Metadata dict with download statistics.
    """
    logger.info("Downloading shaikhsalman/sindhi-llm-corpus...")
    output_path = os.path.join(output_dir, "sindhi_llm_corpus.txt")

    try:
        ds = load_dataset(
            "shaikhsalman/sindhi-llm-corpus",
            split="train",
            streaming=True,
        )

        texts = []
        for example in tqdm(ds, desc="sindhi-llm"):
            text = (
                example.get("text", "")
                or example.get("content", "")
                or example.get("sentence", "")
            )
            if text and len(text.strip()) > 20:
                texts.append(text.strip())
            if max_docs and len(texts) >= max_docs:
                break

        return save_texts(texts, output_path, "sindhi_llm")

    except Exception as e:
        logger.error(f"Error downloading sindhi-llm-corpus: {e}")
        return {"source": "sindhi_llm", "documents": 0, "characters": 0, "error": str(e)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """
    Main entry point. Downloads all HuggingFace sources for Sindhi and
    saves metadata about each download.
    """
    parser = argparse.ArgumentParser(
        description="Download Sindhi (Arabic-script) datasets from HuggingFace"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="sindhi/data/raw/downloaded",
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
    results.append(download_sindhi_corpus_505m(args.output_dir, args.max_docs))
    results.append(download_sindhi_nlp_corpus(args.output_dir, args.max_docs))
    results.append(download_sindhi_mega_corpus(args.output_dir, args.max_docs))
    results.append(download_sindhi_llm_corpus(args.output_dir, args.max_docs))

    # Save download metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "language": "sindhi",
        "script": "arabic",
        "collection_type": "downloaded",
        "sources": results,
        "total_documents": sum(r.get("documents", 0) for r in results),
        "total_characters": sum(r.get("characters", 0) for r in results),
    }

    metadata_path = os.path.join(args.output_dir, "download_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"\n{'='*60}")
    logger.info(f"Download Summary — Sindhi (Model L)")
    logger.info(f"{'='*60}")
    for r in results:
        logger.info(f"  {r.get('source', 'unknown'):20s}: {r.get('documents', 0):>10,} docs")
    logger.info(f"  {'TOTAL':20s}: {metadata['total_documents']:>10,} docs")
    logger.info(f"  {'TOTAL CHARS':20s}: {metadata['total_characters']:>10,} chars")
    logger.info(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
