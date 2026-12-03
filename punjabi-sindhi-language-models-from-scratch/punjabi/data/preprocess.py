"""
Punjabi (Model H) — Data Preprocessing Pipeline
==================================================
Cleans, normalizes, deduplicates, and filters the collected Punjabi corpus.
Memory-efficient streaming architecture with multi-stage cleaning.

Cleaning Stages:
  1.  Unicode NFC normalization
  2.  HTML tag and entity removal
  3.  URL and email removal
  4.  Wiki markup removal (links, templates, headings, refs, categories)
  5.  Boilerplate pattern removal (navigation, footers, ads, cookie banners)
  6.  Gurmukhi-specific normalization (nukta, ZWJ/ZWNJ, soft-hyphens, BOM)
  7.  Foreign script removal (Latin, Devanagari, Arabic chars)
  8.  Number removal (standalone digit sequences, dates, phone numbers)
  9.  Punctuation normalization (danda, repeated punctuation)
  10. Whitespace normalization
  11. Length filtering (min 15, max 10000 characters)
  12. Script ratio filtering (≥70% Gurmukhi among alphabetic characters)
  13. Exact deduplication (64-bit MD5 hash, streaming)

Usage:
    python preprocess.py [--raw_dir DIR] [--output_dir DIR] [options]

Example:
    python preprocess.py --raw_dir punjabi/data/raw --output_dir punjabi/data/processed
"""

import os
import sys
import json
import hashlib
import unicodedata
import argparse
import logging
import re
from pathlib import Path
from datetime import datetime

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        """Fallback no-op tqdm if not installed."""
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
# Stage 1: Unicode NFC normalization
# ---------------------------------------------------------------------------
def unicode_normalize(text: str) -> str:
    """Apply Unicode NFC normalization to canonical composed form."""
    return unicodedata.normalize("NFC", text)


# ---------------------------------------------------------------------------
# Stage 2: HTML tag and entity removal
# ---------------------------------------------------------------------------
def remove_html(text: str) -> str:
    """Remove HTML/XML tags, named entities (&amp;), and numeric entities (&#123;)."""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'&[a-zA-Z]+;', ' ', text)
    text = re.sub(r'&#\d+;', ' ', text)
    text = re.sub(r'&#x[0-9a-fA-F]+;', ' ', text)
    return text


# ---------------------------------------------------------------------------
# Stage 3: URL and email removal
# ---------------------------------------------------------------------------
def remove_urls(text: str) -> str:
    """Remove web URLs and email addresses."""
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'www\.\S+', ' ', text)
    text = re.sub(r'\S+@\S+\.\S+', ' ', text)
    return text


# ---------------------------------------------------------------------------
# Stage 4: Wiki markup removal
# ---------------------------------------------------------------------------
def remove_wiki_markup(text: str) -> str:
    """
    Remove MediaWiki markup artifacts that survive XML extraction:
    - [[Link|Display]] → Display
    - [[Link]] → Link
    - {{Template:...}} → removed
    - == Headings == → removed
    - <ref>...</ref> → removed
    - [[Category:...]] → removed
    - {| ... |} table markup → removed
    - File/Image links → removed
    """
    # Remove <ref>...</ref> and <ref ... />
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^>]*/>', '', text)

    # Remove category links [[ਸ਼੍ਰੇਣੀ:...]] or [[Category:...]]
    text = re.sub(r'\[\[(ਸ਼੍ਰੇਣੀ|Category|श्रेणी):[^\]]*\]\]', '', text, flags=re.IGNORECASE)

    # Remove File/Image links [[File:...]] [[ਤਸਵੀਰ:...]]
    text = re.sub(r'\[\[(File|Image|ਤਸਵੀਰ|ਫ਼ਾਈਲ):[^\]]*\]\]', '', text, flags=re.IGNORECASE)

    # Convert [[Link|Display]] → Display
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)

    # Remove templates {{...}} (including nested up to 2 levels)
    text = re.sub(r'\{\{[^{}]*\}\}', '', text)
    text = re.sub(r'\{\{[^{}]*\}\}', '', text)  # second pass for nesting

    # Remove heading markup == ... ==
    text = re.sub(r'={2,}[^=]+={2,}', '', text)

    # Remove table markup {| ... |}
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)

    # Remove remaining | separators from table rows
    text = re.sub(r'^\|[\-\+].*$', '', text, flags=re.MULTILINE)

    # Remove bold/italic wiki markup
    text = re.sub(r"'{2,5}", '', text)

    return text


# ---------------------------------------------------------------------------
# Stage 5: Boilerplate pattern removal
# ---------------------------------------------------------------------------

# Common Punjabi web boilerplate patterns
_BOILERPLATE_PATTERNS_PA = [
    # Navigation / UI elements
    r'ਹੋਰ\s*ਲੋਡ\s*ਕਰੋ',
    r'Subscribers\s*Only\s*Category',
    r'Login\s*to\s*Continue',
    r'ਪੂਰੀ\s*ਖ਼?ਬਰ\s*ਪੜ੍ਹੋ',
    r'ਚਰਚਿਤ\s*ਖ਼?ਬਰਾਂ\s*(ਚਰਚਿਤ\s*ਖ਼?ਬਰਾਂ)?\s*(ਜਲਦ\s*ਹੀ\s*ਉਪਲਬਧ\s*ਹੋਣਗੀਆਂ)?',
    r'ਤਾਜ਼ਾ\s*ਫੀਡ',
    r'ਤਾਜ਼ਾ\s*ਖ਼?ਬਰਾਂ',
    r'ਸਬਸਕ੍ਰਾਈਬਰ\s*ਲਾਗਇਨ\s*ਕਰੋ',
    r'ਇਸ\s*ਸ਼੍ਰੇਣੀ\s*(ਦੀਆਂ|ਵਿੱਚ)',
    # Web footers
    r'©\s*\d{4}',
    r'©\s*Copy\s*Right',
    r'All\s*Rights?\s*Reserved',
    r'Email\s*:\s*\S+@\S+',
    r'Ph\s*:\s*[\d\-\s]+',
    r'Cookie\s*(Policy|Notice)',
    r'Privacy\s*Policy',
    r'Terms\s*(of|and)\s*(Use|Service|Conditions)',
    # Social media
    r'(Facebook|Twitter|Instagram|YouTube|WhatsApp)\s*(Share|Follow|Like)',
    r'Share\s*(on|this)',
]

_BOILERPLATE_RE_PA = re.compile('|'.join(_BOILERPLATE_PATTERNS_PA), re.IGNORECASE)


def remove_boilerplate_pa(text: str) -> str:
    """Remove common Punjabi web boilerplate patterns."""
    return _BOILERPLATE_RE_PA.sub(' ', text)


# ---------------------------------------------------------------------------
# Stage 6: Gurmukhi-specific normalization
# ---------------------------------------------------------------------------
def normalize_gurmukhi(text: str) -> str:
    """
    Gurmukhi-specific text normalization:
    - Remove zero-width characters (ZWNJ U+200C, ZWJ U+200D, etc.)
    - Remove byte-order mark (BOM U+FEFF)
    - Remove soft hyphens (U+00AD)
    - Remove directional formatting (LRM, RLM, etc.)
    - Normalize NFC again after modifications
    """
    # Remove zero-width and invisible formatting characters
    text = re.sub(r'[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]', '', text)

    # Remove soft hyphens
    text = text.replace('\u00AD', '')

    # Re-normalize after modifications
    text = unicodedata.normalize('NFC', text)

    return text


# ---------------------------------------------------------------------------
# Stage 7: Foreign script removal
# ---------------------------------------------------------------------------

# Precompiled regex for non-Gurmukhi alphabetic characters
# Keeps: Gurmukhi (U+0A00-U+0A7F), spaces, punctuation, Gurmukhi digits
# Removes: Latin (a-zA-Z), Devanagari (U+0900-U+097F), Arabic (U+0600-U+06FF), etc.
_FOREIGN_ALPHA_RE = re.compile(
    r'[a-zA-Z'
    r'\u0900-\u097F'   # Devanagari
    r'\u0600-\u06FF'   # Arabic
    r'\u0750-\u077F'   # Arabic Supplement
    r'\u0980-\u09FF'   # Bengali
    r'\u0B00-\u0B7F'   # Oriya
    r'\u0C00-\u0C7F'   # Telugu
    r'\u0C80-\u0CFF'   # Kannada
    r'\u0D00-\u0D7F'   # Malayalam
    r'\u0D80-\u0DFF'   # Sinhala
    r'\u0E00-\u0E7F'   # Thai
    r']+'
)


def remove_foreign_scripts(text: str) -> str:
    """Remove characters from non-Gurmukhi scripts (Latin, Devanagari, Arabic, etc.)."""
    return _FOREIGN_ALPHA_RE.sub(' ', text)


# ---------------------------------------------------------------------------
# Stage 8: Number removal
# ---------------------------------------------------------------------------
_DIGITS_RE = re.compile(
    r'(?<!\S)'          # preceded by whitespace or start
    r'['
    r'0-9'              # ASCII digits
    r'\u0A66-\u0A6F'    # Gurmukhi digits ੦-੯
    r'\u0660-\u0669'    # Arabic-Indic digits
    r'\u06F0-\u06F9'    # Extended Arabic-Indic digits
    r'\.\,\-\/\:\;'     # separators within numbers
    r']+'
    r'(?!\S)',          # followed by whitespace or end
    re.UNICODE
)

# Date patterns (DD-MM-YYYY, DD/MM/YYYY, etc.)
_DATE_RE = re.compile(
    r'\b\d{1,2}[\-/\.]\d{1,2}[\-/\.]\d{2,4}\b'
    r'|\b\d{2,4}[\-/\.]\d{1,2}[\-/\.]\d{1,2}\b'
)

# Phone number patterns
_PHONE_RE = re.compile(r'[\+]?\d[\d\-\s]{7,15}\d')

# Standalone numbers (including those with commas like 1,419.05)
_STANDALONE_NUM_RE = re.compile(
    r'(?<![^\s।,\.\?\!])'  # preceded by whitespace or sentence-end punct
    r'[\d,]+\.?\d*'
    r'(?![^\s।,\.\?\!])'   # followed by whitespace or sentence-end punct
)


def remove_numbers(text: str) -> str:
    """
    Remove standalone digit sequences, dates, and phone numbers.
    Keeps digits that are embedded within Gurmukhi words (rare).
    """
    text = _DATE_RE.sub(' ', text)
    text = _PHONE_RE.sub(' ', text)
    text = _STANDALONE_NUM_RE.sub(' ', text)
    # Remove any remaining isolated digit clusters
    text = re.sub(r'\b[\d੦-੯۰-۹٠-٩]+\b', ' ', text)
    return text


# ---------------------------------------------------------------------------
# Stage 9: Punctuation normalization
# ---------------------------------------------------------------------------
def normalize_punctuation(text: str) -> str:
    """
    Normalize punctuation:
    - Collapse repeated punctuation (... → ..)
    - Normalize various dash types to standard hyphen
    - Keep Gurmukhi danda (।) and double danda (॥)
    """
    # Collapse repeated punctuation marks
    text = re.sub(r'([.?!।॥,;:\-]){3,}', r'\1\1', text)

    # Normalize various dash characters to standard hyphen
    text = re.sub(r'[–—―]', '-', text)

    # Remove bullet points and list markers
    text = re.sub(r'^[\s]*[•●○◦▪▸▹►■□★☆→⇒]\s*', '', text, flags=re.MULTILINE)

    return text


# ---------------------------------------------------------------------------
# Stage 10: Whitespace normalization
# ---------------------------------------------------------------------------
def normalize_whitespace(text: str) -> str:
    """Collapse consecutive whitespaces, normalize newlines, and strip."""
    text = re.sub(r'[ \t\r\f\v]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ---------------------------------------------------------------------------
# Stage 11: Script ratio filtering
# ---------------------------------------------------------------------------
def gurmukhi_script_ratio(text: str) -> float:
    """
    Calculate the fraction of alphabetic characters that are Gurmukhi.
    Returns 0.0 if no alphabetic characters found.
    """
    if not text:
        return 0.0
    gurmukhi_count = sum(1 for c in text if '\u0A00' <= c <= '\u0A7F')
    alpha_count = sum(1 for c in text if c.isalpha())
    if alpha_count == 0:
        return 0.0
    return gurmukhi_count / alpha_count


# ---------------------------------------------------------------------------
# Full cleaning pipeline
# ---------------------------------------------------------------------------
def clean_line(line: str) -> str:
    """
    Apply the full multi-stage cleaning pipeline to a single line of text.

    Stages applied in order:
    1. Unicode NFC → 2. HTML → 3. URLs → 4. Wiki markup → 5. Boilerplate →
    6. Gurmukhi norm → 7. Foreign scripts → 8. Numbers → 9. Punctuation →
    10. Whitespace
    """
    line = unicode_normalize(line)          # Stage 1
    line = remove_html(line)                # Stage 2
    line = remove_urls(line)                # Stage 3
    line = remove_wiki_markup(line)         # Stage 4
    line = remove_boilerplate_pa(line)      # Stage 5
    line = normalize_gurmukhi(line)         # Stage 6
    line = remove_foreign_scripts(line)     # Stage 7
    line = remove_numbers(line)             # Stage 8
    line = normalize_punctuation(line)      # Stage 9
    line = normalize_whitespace(line)       # Stage 10
    return line


# ---------------------------------------------------------------------------
# Main preprocessing pipeline
# ---------------------------------------------------------------------------
def main():
    """
    Main entry point. Reads all raw .txt files under --raw_dir,
    applies the 13-stage cleaning pipeline, deduplicates, and writes
    the cleaned corpus to --output_dir/corpus_cleaned.txt.
    """
    parser = argparse.ArgumentParser(
        description="Preprocess Punjabi (Gurmukhi) text data — 13-stage cleaning pipeline"
    )
    parser.add_argument("--raw_dir", type=str, default="punjabi/data/raw",
                        help="Root directory containing raw text files")
    parser.add_argument("--output_dir", type=str, default="punjabi/data/processed",
                        help="Output directory for cleaned corpus")
    parser.add_argument("--min_length", type=int, default=15,
                        help="Minimum line length in characters (default: 15)")
    parser.add_argument("--max_length", type=int, default=10000,
                        help="Maximum line length in characters (default: 10000)")
    parser.add_argument("--min_script_ratio", type=float, default=0.70,
                        help="Minimum fraction of Gurmukhi chars among alpha (default: 0.70)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    raw_dir = Path(args.raw_dir)

    # Collect all .txt files (skip metadata JSON files)
    txt_files = sorted([f for f in raw_dir.rglob("*.txt")])
    logger.info(f"Found {len(txt_files)} raw text files in {args.raw_dir}")

    if not txt_files:
        logger.error("No .txt files found! Check your --raw_dir path.")
        sys.exit(1)

    output_path = os.path.join(args.output_dir, "corpus_cleaned.txt")

    # Deduplication set (64-bit hashes for memory efficiency)
    seen_hashes = set()

    # Statistics tracking
    all_stats = {}
    source_breakdown = {"downloaded": 0, "manual": 0}
    total_lines_before = 0
    total_empty_removed = 0
    total_too_short = 0
    total_too_long = 0
    total_low_script = 0
    total_duplicates = 0
    total_unique = 0
    total_chars = 0

    with open(output_path, "w", encoding="utf-8") as out_f:
        for txt_file in txt_files:
            logger.info(f"Processing: {txt_file.relative_to(raw_dir)}")

            is_manual = "manual" in str(txt_file)
            file_stats = {
                "input_lines": 0,
                "empty_after_clean": 0,
                "too_short": 0,
                "too_long": 0,
                "low_script_ratio": 0,
                "duplicates": 0,
                "kept": 0,
                "chars_kept": 0,
            }

            with open(txt_file, "r", encoding="utf-8", errors="ignore") as in_f:
                for line in tqdm(in_f, desc=str(txt_file.name)[:30], leave=False):
                    file_stats["input_lines"] += 1
                    total_lines_before += 1

                    # --- Stages 1-10: Cleaning ---
                    line = clean_line(line)

                    # --- Stage 11: Length filter ---
                    if not line:
                        file_stats["empty_after_clean"] += 1
                        total_empty_removed += 1
                        continue
                    if len(line) < args.min_length:
                        file_stats["too_short"] += 1
                        total_too_short += 1
                        continue
                    if len(line) > args.max_length:
                        file_stats["too_long"] += 1
                        total_too_long += 1
                        continue

                    # --- Stage 12: Script ratio filter ---
                    if gurmukhi_script_ratio(line) < args.min_script_ratio:
                        file_stats["low_script_ratio"] += 1
                        total_low_script += 1
                        continue

                    # --- Stage 13: Exact deduplication ---
                    # Use first 16 hex chars of MD5 → 64-bit integer (8 bytes per entry)
                    h = int(hashlib.md5(line.encode('utf-8')).hexdigest()[:16], 16)
                    if h in seen_hashes:
                        file_stats["duplicates"] += 1
                        total_duplicates += 1
                        continue

                    seen_hashes.add(h)
                    out_f.write(line + "\n")
                    total_chars += len(line)
                    file_stats["kept"] += 1
                    file_stats["chars_kept"] += len(line)
                    total_unique += 1

                    if is_manual:
                        source_breakdown["manual"] += 1
                    else:
                        source_breakdown["downloaded"] += 1

            all_stats[str(txt_file.relative_to(raw_dir))] = file_stats
            logger.info(
                f"  → {file_stats['input_lines']:,} input → {file_stats['kept']:,} kept "
                f"(empty: {file_stats['empty_after_clean']:,}, short: {file_stats['too_short']:,}, "
                f"script: {file_stats['low_script_ratio']:,}, dup: {file_stats['duplicates']:,})"
            )

    # Compute manual fraction
    total_lines = source_breakdown["downloaded"] + source_breakdown["manual"]
    manual_fraction = source_breakdown["manual"] / total_lines if total_lines > 0 else 0

    # Estimated token counts
    est_tokens = int(total_chars / 4.296)  # Gurmukhi avg chars per token

    # Save preprocessing metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "language": "punjabi",
        "script": "gurmukhi",
        "model_designation": "H (Higher-resource)",
        "preprocessing_config": {
            "min_length": args.min_length,
            "max_length": args.max_length,
            "min_script_ratio": args.min_script_ratio,
            "unicode_normalization": "NFC",
            "cleaning_stages": [
                "1. Unicode NFC normalization",
                "2. HTML tag/entity removal",
                "3. URL/email removal",
                "4. Wiki markup removal",
                "5. Boilerplate pattern removal",
                "6. Gurmukhi-specific normalization",
                "7. Foreign script removal (Latin, Devanagari, Arabic, etc.)",
                "8. Number removal (standalone digits, dates, phones)",
                "9. Punctuation normalization",
                "10. Whitespace normalization",
                "11. Length filtering",
                "12. Script ratio filtering (≥70% Gurmukhi)",
                "13. Exact hash deduplication (64-bit MD5)",
            ],
        },
        "summary": {
            "total_raw_lines": total_lines_before,
            "removed_empty": total_empty_removed,
            "removed_too_short": total_too_short,
            "removed_too_long": total_too_long,
            "removed_low_script": total_low_script,
            "removed_duplicates": total_duplicates,
            "total_unique_lines": total_unique,
            "total_characters": total_chars,
            "estimated_tokens": est_tokens,
        },
        "source_breakdown": source_breakdown,
        "manual_fraction": round(manual_fraction, 4),
        "per_file_stats": all_stats,
        "output_file": output_path,
    }

    metadata_path = os.path.join(args.output_dir, "preprocessing_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Print summary
    logger.info(f"\n{'=' * 70}")
    logger.info(f"  PREPROCESSING COMPLETE — Punjabi (Model H)")
    logger.info(f"{'=' * 70}")
    logger.info(f"  Raw lines:           {total_lines_before:>14,}")
    logger.info(f"  Removed (empty):     {total_empty_removed:>14,}")
    logger.info(f"  Removed (too short): {total_too_short:>14,}")
    logger.info(f"  Removed (too long):  {total_too_long:>14,}")
    logger.info(f"  Removed (script):    {total_low_script:>14,}")
    logger.info(f"  Removed (duplicate): {total_duplicates:>14,}")
    logger.info(f"  ─────────────────────────────────────")
    logger.info(f"  Unique lines kept:   {total_unique:>14,}")
    logger.info(f"  Total characters:    {total_chars:>14,}")
    logger.info(f"  Est. tokens (~4.3c): {est_tokens:>14,}")
    logger.info(f"  ─────────────────────────────────────")
    logger.info(f"  Downloaded lines:    {source_breakdown['downloaded']:>14,}")
    logger.info(f"  Manual lines:        {source_breakdown['manual']:>14,}")
    logger.info(f"  Manual fraction:     {manual_fraction:>13.2%}")
    logger.info(f"  ─────────────────────────────────────")
    logger.info(f"  Output: {output_path}")
    logger.info(f"  Metadata: {metadata_path}")
    logger.info(f"  Dedup hash memory: ~{len(seen_hashes) * 8 / 1024 / 1024:.1f} MB")
    logger.info(f"{'=' * 70}")


if __name__ == "__main__":
    main()
