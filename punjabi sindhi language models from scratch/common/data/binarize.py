"""
Binarize a language's train/val/test corpora into flat token-id memmap
files, so the training loop never has to load raw text (or the full
tokenized corpus) into RAM.
=============================================================================
Each cleaned corpus (one document per line, from Phase 1's split_data.py) is
streamed through its language's SentencePiece model, an <eos> token is
appended after every document (marking document boundaries inside the
concatenated token stream), and the resulting token ids are written as
uint16 (Phase 1 selected a 32,000-token vocabulary for both languages,
comfortably under 65,536, so 2 bytes/token is sufficient and halves the
on-disk footprint versus int32). A small `*_bin_meta.json` is written
alongside each `.bin` file recording exactly what was used to build it
(tokenizer path, token/doc counts, total UTF-8 byte count of the source
text — the byte count is needed later for bits-per-byte evaluation).

Usage:
    python -m common.data.binarize --language punjabi
    python -m common.data.binarize --language sindhi

Example (custom paths):
    python -m common.data.binarize --language punjabi \\
        --sp_model punjabi/tokenizer/vocab/punjabi_sp_32000.model \\
        --final_dir punjabi/data/final
"""

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import sentencepiece as spm

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

SPLITS = ["train", "val", "test"]


def binarize_split(
    txt_path: str,
    bin_path: str,
    sp: "spm.SentencePieceProcessor",
    eos_id: int,
) -> dict:
    """
    Stream one split's cleaned corpus through the tokenizer and write it
    out as a flat uint16 token-id file.

    Args:
        txt_path: Path to the cleaned corpus (one document per line).
        bin_path: Output path for the flat uint16 `.bin` file.
        sp: A loaded `SentencePieceProcessor` for this language.
        eos_id: The tokenizer's end-of-sequence id, appended after every
            document to mark document boundaries in the token stream.

    Returns:
        A dict of metadata (token/doc/byte counts) about the split.
    """
    if not os.path.exists(txt_path):
        logger.error(f"Input file not found: {txt_path}")
        sys.exit(1)

    logger.info(f"Counting lines in {txt_path}...")
    with open(txt_path, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)

    total_tokens = 0
    total_docs = 0
    total_utf8_bytes = 0

    with open(txt_path, "r", encoding="utf-8") as fin, open(bin_path, "wb") as fout:
        for line in tqdm(fin, total=total_lines, desc=f"Binarizing {os.path.basename(txt_path)}"):
            line = line.strip()
            if not line:
                continue
            ids = sp.encode(line, out_type=int)
            ids.append(eos_id)
            arr = np.array(ids, dtype=np.uint16)
            fout.write(arr.tobytes())
            total_tokens += len(ids)
            total_docs += 1
            total_utf8_bytes += len(line.encode("utf-8"))

    return {
        "total_tokens": total_tokens,
        "total_docs": total_docs,
        "total_utf8_bytes": total_utf8_bytes,
    }


def binarize_language(
    language: str,
    sp_model_path: str,
    final_dir: str,
) -> None:
    """
    Binarize all three splits (train/val/test) for one language.

    Args:
        language: Language name, used only for logging/metadata.
        sp_model_path: Path to the language's SentencePiece `.model` file.
        final_dir: Directory containing `{train,val,test}.txt` (Phase 1's
            split_data.py output); `.bin` files and metadata are written
            into the same directory.
    """
    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    eos_id = sp.eos_id()
    logger.info(f"Loaded tokenizer {sp_model_path} (vocab_size={sp.vocab_size()}, eos_id={eos_id})")

    all_meta = {
        "timestamp": datetime.now().isoformat(),
        "language": language,
        "sp_model_path": sp_model_path,
        "vocab_size": sp.vocab_size(),
        "eos_id": eos_id,
        "dtype": "uint16",
        "splits": {},
    }

    for split in SPLITS:
        txt_path = os.path.join(final_dir, f"{split}.txt")
        bin_path = os.path.join(final_dir, f"{split}.bin")
        logger.info(f"--- Binarizing {language}/{split} ---")
        split_meta = binarize_split(txt_path, bin_path, sp, eos_id)
        split_meta["bin_path"] = bin_path
        all_meta["splits"][split] = split_meta
        logger.info(
            f"{split}: {split_meta['total_docs']:,} docs, {split_meta['total_tokens']:,} tokens, "
            f"{split_meta['total_utf8_bytes']:,} UTF-8 bytes -> {bin_path}"
        )

    meta_path = os.path.join(final_dir, "bin_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(all_meta, f, indent=2, ensure_ascii=False)
    logger.info(f"Metadata saved to {meta_path}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Binarize a language's train/val/test corpora into uint16 token-id .bin files"
    )
    parser.add_argument("--language", type=str, required=True, choices=["punjabi", "sindhi"])
    parser.add_argument(
        "--sp_model", type=str, default=None,
        help="Path to the SentencePiece .model file (default: <language>/tokenizer/vocab/<language>_sp_32000.model)",
    )
    parser.add_argument(
        "--final_dir", type=str, default=None,
        help="Directory with {train,val,test}.txt (default: <language>/data/final)",
    )
    args = parser.parse_args()

    sp_model_path = args.sp_model or f"{args.language}/tokenizer/vocab/{args.language}_sp_32000.model"
    final_dir = args.final_dir or f"{args.language}/data/final"

    binarize_language(args.language, sp_model_path, final_dir)


if __name__ == "__main__":
    main()
