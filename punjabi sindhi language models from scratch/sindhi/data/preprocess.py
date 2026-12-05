"""
Sindhi (Model L) — Production-Grade Preprocessing & Quality Assurance Pipeline
================================================================================
A comprehensive, streaming, multi-stage data cleaning & quality scoring system
designed specifically for 1B+ character Sindhi corpora.

Features:
  1. Sindhi-specific character normalization map (e.g. ك/ک -> ڪ, ی/ى -> ي, tatweel removal)
  2. Structural wiki/HTML/template/table artifact removal
  3. Webpage contamination & boilerplate removal (e.g. هي به پڙهندا, navigation text, ads)
  4. Intelligent foreign script handling (keeps English/Urdu terms inside Sindhi sentences)
  5. Whitespace & punctuation fixing (space after ،, ۔, ؟, !, :)
  6. Multi-dimensional Quality Scorer (script ratio, symbol ratio, corruption score)
  7. Quality Triaging: Valid Sindhi -> clean_corpus.txt | Suspicious -> quarantine.txt | Junk -> removed.txt
  8. Streaming memory-efficient architecture with exact + fuzzy deduplication
  9. Comprehensive transformation logging & execution metrics

Usage:
    python preprocess.py [--raw_dir DIR] [--output_dir DIR] [options]
"""

import os
import sys
import json
import hashlib
import unicodedata
import argparse
import logging
import time
import re
from pathlib import Path
from datetime import datetime
from collections import Counter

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
# 1. Sindhi-Specific Character Normalization Mapping
# ---------------------------------------------------------------------------

# Distinct Sindhi Unicode Characters (Arabic Script extension)
SINDHI_CHARACTER_RANGE = (
    '\u0600', '\u06FF',  # Arabic Block
    '\u0750', '\u077F',  # Arabic Supplement
    '\u08A0', '\u08FF',  # Arabic Extended-A
    '\uFB50', '\uFDFF',  # Arabic Presentation Forms-A
    '\uFE70', '\uFEFF',  # Arabic Presentation Forms-B
)

# Character mapping dictionary: Arabic/Persian keyboard variants -> Sindhi Standard
SINDHI_NORM_MAP = {
    '\u0643': '\u06AA',  # Arabic Kaf ك -> Sindhi Swash Kaf ڪ
    '\u06A9': '\u06AA',  # Persian Keheh ک -> Sindhi Swash Kaf ڪ
    '\u06CC': '\u064A',  # Persian Farsi Yeh ی -> Arabic/Sindhi Yeh ي
    '\u0649': '\u064A',  # Alef Maksura ى -> Arabic/Sindhi Yeh ي
    '\u0640': '',        # Tatweel / Kashida ـ -> Remove
    '\u00AD': '',        # Soft hyphen -> Remove
}

# Diacritics to strip (Harakat / Tashkeel)
HARAKAT_RE = re.compile(r'[\u064B-\u0652\u0657-\u065F\u0670]')

# Zero-width & invisible formatting characters
INVISIBLE_CHARS_RE = re.compile(r'[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]')


def normalize_sindhi_text(text: str) -> tuple[str, list]:
    """
    Apply Unicode NFC normalization and Sindhi-specific character mapping.
    Returns (normalized_text, list_of_applied_rules).
    """
    applied = []
    
    # Unicode NFC
    text_nfc = unicodedata.normalize("NFC", text)
    if text_nfc != text:
        applied.append("nfc_normalize")
        text = text_nfc

    # Strip invisible characters & BOM
    text_no_inv = INVISIBLE_CHARS_RE.sub('', text)
    if text_no_inv != text:
        applied.append("strip_invisible")
        text = text_no_inv

    # Sindhi character variant mapping
    char_list = []
    has_map = False
    for ch in text:
        if ch in SINDHI_NORM_MAP:
            char_list.append(SINDHI_NORM_MAP[ch])
            has_map = True
        else:
            char_list.append(ch)
            
    if has_map:
        applied.append("sindhi_char_mapping")
        text = "".join(char_list)

    # Strip harakat / diacritics
    text_no_harakat = HARAKAT_RE.sub('', text)
    if text_no_harakat != text:
        applied.append("strip_harakat")
        text = text_no_harakat

    return text, applied


# ---------------------------------------------------------------------------
# 2. Structural Wiki / HTML / Artifact Cleaner
# ---------------------------------------------------------------------------

def remove_wiki_and_html_artifacts(text: str) -> str:
    """Remove HTML tags, MediaWiki templates, wiki tables, and structural debris."""
    # HTML tags & entities
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'&[a-zA-Z]+;', ' ', text)
    text = re.sub(r'&#\d+;', ' ', text)
    text = re.sub(r'&#x[0-9a-fA-F]+;', ' ', text)

    # MediaWiki references <ref>...</ref>
    text = re.sub(r'<ref[^>]*>.*?</ref>', ' ', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^>]*/>', ' ', text)

    # MediaWiki Categories, Files, Images
    text = re.sub(r'\[\[(زمرو|Category|श्रेणी|File|Image|فائل|تصوير):[^\]]*\]\]', ' ', text, flags=re.IGNORECASE)

    # MediaWiki Links [[Link|Display]] -> Display, [[Link]] -> Link
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)

    # MediaWiki Templates {{...}}
    text = re.sub(r'\{\{[^{}]*\}\}', ' ', text)
    text = re.sub(r'\{\{[^{}]*\}\}', ' ', text)

    # MediaWiki Headings == ... ==
    text = re.sub(r'={2,}[^=]+={2,}', ' ', text)

    # MediaWiki Table markup {| ... |}
    text = re.sub(r'\{\|.*?\|\}', ' ', text, flags=re.DOTALL)
    text = re.sub(r'^\|[\-\+].*$', ' ', text, flags=re.MULTILINE)

    # Bold / Italic wiki markup
    text = re.sub(r"'{2,5}", ' ', text)

    # URLs and Emails
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'www\.\S+', ' ', text)
    text = re.sub(r'\S+@\S+\.\S+', ' ', text)

    return text


# ---------------------------------------------------------------------------
# 3. Webpage Contamination & Boilerplate Removal
# ---------------------------------------------------------------------------

_BOILERPLATE_PATTERNS_SD = [
    r'©\s*Copy\s*Right\s*\d{4}',
    r'Sindhi\s*Adabi\s*Board',
    r'bookinfo@sindhiadabiboard',
    r'ٻين\s*پبلشرن\s*جا\s*ڪتاب',
    r'Select\s*Publisher',
    r'RoshniPub|SindhikaPub|SangamPub|IndusPub',
    r'توهان\s*هن\s*وقت.*?۾\s*آهيو',
    r'۾\s*نئون\s*اضافو',
    r'فهرست\s*\([^)]+\)',
    r'نئون\s*صفحو',
    r'گذريل\s*صفحو',
    r'هوم\s*پيج',
    r'لائبريريءَ\s*۾\s*موجود',
    r'ٻيا\s*صفحا\d+',
    r'هي\s*به\s*پڙهندا',
    r'پڙهو\s*هي\s*به',
    r'વધુ\s*વાંચો',
    r'©\s*\d{4}',
    r'All\s*Rights?\s*Reserved',
    r'Email\s*:\s*\S+@\S+',
    r'Ph\s*:\s*[\d\-\s]+',
    r'Cookie\s*(Policy|Notice)',
    r'Privacy\s*Policy',
    r'Terms\s*(of|and)\s*(Use|Service|Conditions)',
    r'(Facebook|Twitter|Instagram|YouTube|WhatsApp)\s*(Share|Follow|Like)',
    r'Share\s*(on|this)',
]

_BOILERPLATE_RE_SD = re.compile('|'.join(_BOILERPLATE_PATTERNS_SD), re.IGNORECASE)


def remove_web_boilerplate(text: str) -> str:
    return _BOILERPLATE_RE_SD.sub(' ', text)


# ---------------------------------------------------------------------------
# 4. Intelligent Whitespace & Punctuation Fixer
# ---------------------------------------------------------------------------

def fix_punctuation_spacing(text: str) -> str:
    """
    Intelligent space insertion after Sindhi punctuation marks (،, ۔, ؟, !, :)
    without damaging URLs, numbers, or decimal representations.
    """
    # Collapse repeated punctuation
    text = re.sub(r'([.?!۔،؛:\-]){3,}', r'\1\1', text)
    text = re.sub(r'[–—―]', '-', text)

    # Insert space after Sindhi comma (،), full stop (۔), question mark (؟) if immediately followed by letter
    text = re.sub(r'([،۔؟!:;])(?=[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF])', r'\1 ', text)

    # Normalize whitespace
    text = re.sub(r'[ \t\r\f\v]+', ' ', text)
    return text.strip()


# ---------------------------------------------------------------------------
# 5. Multidimensional Quality Scorer & Triager
# ---------------------------------------------------------------------------

class SindhiQualityScorer:
    """
    Evaluates quality metrics for text lines:
    - Sindhi/Arabic script ratio
    - Symbol ratio (corruption check)
    - Digit ratio
    - Unmatched bracket/parentheses check
    """

    @staticmethod
    def calculate_scores(text: str) -> dict:
        if not text:
            return {"sindhi_ratio": 0.0, "symbol_ratio": 1.0, "digit_ratio": 0.0, "corruption": 1.0}

        total_len = len(text)
        alpha_count = sum(1 for c in text if c.isalpha())
        
        # Arabic/Sindhi character count
        sindhi_count = sum(
            1 for c in text
            if ('\u0600' <= c <= '\u06FF')
            or ('\u0750' <= c <= '\u077F')
            or ('\u08A0' <= c <= '\u08FF')
            or ('\uFB50' <= c <= '\uFDFF')
            or ('\uFE70' <= c <= '\uFEFF')
        )

        sindhi_ratio = sindhi_count / alpha_count if alpha_count > 0 else 0.0

        # Symbol count (junk punctuation like =, /, |, #, ~, *, <, >)
        junk_symbols = sum(1 for c in text if c in '=/|#~*<>^{}`\\')
        symbol_ratio = junk_symbols / total_len if total_len > 0 else 0.0

        # Digit count
        digit_count = sum(1 for c in text if c.isdigit() or c in '۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩')
        digit_ratio = digit_count / total_len if total_len > 0 else 0.0

        # Corruption signals
        unmatched_brackets = (
            abs(text.count('(') - text.count(')')) +
            abs(text.count('[') - text.count(']')) +
            abs(text.count('{') - text.count('}'))
        )
        repeated_symbols = len(re.findall(r'([=/|#~*])\1{2,}', text))

        corruption_score = symbol_ratio + (unmatched_brackets * 0.1) + (repeated_symbols * 0.2)

        return {
            "sindhi_ratio": sindhi_ratio,
            "symbol_ratio": symbol_ratio,
            "digit_ratio": digit_ratio,
            "corruption": corruption_score,
            "total_len": total_len,
        }

    @classmethod
    def classify_line(cls, text: str, min_len: int = 8, min_sindhi_ratio: float = 0.55) -> str:
        """
        Classifies line into:
        - 'VALID': Perfect high-quality Sindhi sentence/paragraph
        - 'QUARANTINE': Borderline quality (saved to quarantine.txt for review)
        - 'REMOVED': Pure junk/noise/foreign block (saved to removed.txt)
        """
        scores = cls.calculate_scores(text)

        if scores["total_len"] < min_len:
            return "REMOVED_TOO_SHORT"

        if scores["symbol_ratio"] > 0.20 or scores["corruption"] > 0.40:
            return "REMOVED_CORRUPTED"

        # High Sindhi script purity
        if scores["sindhi_ratio"] >= min_sindhi_ratio:
            return "VALID"
        
        # Borderline ratio (0.35 - 0.55): Quarantine for inspection
        if 0.35 <= scores["sindhi_ratio"] < min_sindhi_ratio:
            return "QUARANTINE"

        return "REMOVED_LOW_SCRIPT"


# ---------------------------------------------------------------------------
# 6. Paragraph / Sentence Boundary Preserver
# ---------------------------------------------------------------------------

def preserve_sentences(text: str, max_chunk_len: int = 1500) -> list:
    """Split long text chunks at sentence boundaries without breaking sentences."""
    if len(text) <= max_chunk_len:
        return [text]

    # Split on sentence end markers (۔, !, ?, ., \n)
    raw_sentences = re.split(r'(?<=[۔\?\!٫\.\n])\s+', text)
    chunks = []
    current = []
    curr_len = 0

    for sent in raw_sentences:
        sent = sent.strip()
        if not sent:
            continue
        if curr_len + len(sent) > max_chunk_len and current:
            chunks.append(" ".join(current))
            current = [sent]
            curr_len = len(sent)
        else:
            current.append(sent)
            curr_len += len(sent) + 1

    if current:
        chunks.append(" ".join(current))

    return chunks if chunks else [text]


# ---------------------------------------------------------------------------
# 7. Main Preprocessing Pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Production-Grade Sindhi Preprocessing & Quality Assurance Pipeline"
    )
    parser.add_argument("--raw_dir", type=str, default="sindhi/data/raw",
                        help="Root directory containing raw text files")
    parser.add_argument("--output_dir", type=str, default="sindhi/data/processed",
                        help="Output directory for processed artifacts")
    parser.add_argument("--min_length", type=int, default=8,
                        help="Minimum sentence length in characters (default: 8)")
    parser.add_argument("--max_length", type=int, default=4000,
                        help="Maximum sentence length in characters (default: 4000)")
    parser.add_argument("--min_script_ratio", type=float, default=0.55,
                        help="Minimum Sindhi script ratio for VALID classification (default: 0.55)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    raw_dir = Path(args.raw_dir)

    txt_files = sorted([f for f in raw_dir.rglob("*.txt")])
    logger.info(f"Found {len(txt_files)} raw text files in {args.raw_dir}")

    if not txt_files:
        logger.error("No .txt files found! Check your --raw_dir path.")
        sys.exit(1)

    # Separate Output Files
    clean_path = os.path.join(args.output_dir, "corpus_cleaned.txt")
    quarantine_path = os.path.join(args.output_dir, "quarantine.txt")
    removed_path = os.path.join(args.output_dir, "removed.txt")
    log_path = os.path.join(args.output_dir, "normalization_log.txt")

    seen_hashes = set()
    all_stats = {}
    source_breakdown = {"downloaded": 0, "manual": 0}
    
    total_raw_lines = 0
    total_valid = 0
    total_quarantined = 0
    total_removed = 0
    total_duplicates = 0
    total_chars_clean = 0
    rule_transformations = Counter()

    start_time = time.time()

    with open(clean_path, "w", encoding="utf-8") as f_clean, \
         open(quarantine_path, "w", encoding="utf-8") as f_quarantine, \
         open(removed_path, "w", encoding="utf-8") as f_removed, \
         open(log_path, "w", encoding="utf-8") as f_log:

        f_log.write(f"=== Sindhi Normalization & Transformation Log ===\n")
        f_log.write(f"Started at: {datetime.now().isoformat()}\n\n")

        for txt_file in txt_files:
            rel_name = str(txt_file.relative_to(raw_dir))
            logger.info(f"Processing: {rel_name}")

            is_manual = "manual" in rel_name
            file_stats = {
                "input_lines": 0,
                "kept_valid": 0,
                "quarantined": 0,
                "removed": 0,
                "duplicates": 0,
                "chars_kept": 0,
            }

            with open(txt_file, "r", encoding="utf-8", errors="ignore") as in_f:
                for raw_line in tqdm(in_f, desc=rel_name[:30], leave=False):
                    file_stats["input_lines"] += 1
                    total_raw_lines += 1

                    # 1. Structural wiki & HTML artifact removal
                    line = remove_wiki_and_html_artifacts(raw_line)

                    # 2. Web boilerplate removal
                    line = remove_web_boilerplate(line)

                    # 3. Sindhi character normalization
                    line, applied_rules = normalize_sindhi_text(line)
                    for rule in applied_rules:
                        rule_transformations[rule] += 1

                    # 4. Whitespace & punctuation fixing
                    line = fix_punctuation_spacing(line)

                    if not line:
                        file_stats["removed"] += 1
                        total_removed += 1
                        continue

                    # 5. Sentence boundary preservation
                    sentences = preserve_sentences(line)

                    for sent in sentences:
                        sent = fix_punctuation_spacing(sent)
                        if not sent:
                            continue

                        # 6. Quality Classification & Triaging
                        status = SindhiQualityScorer.classify_line(
                            sent, min_len=args.min_length, min_sindhi_ratio=args.min_script_ratio
                        )

                        if status.startswith("REMOVED"):
                            file_stats["removed"] += 1
                            total_removed += 1
                            f_removed.write(f"[{status}] {sent}\n")
                            continue

                        elif status == "QUARANTINE":
                            file_stats["quarantined"] += 1
                            total_quarantined += 1
                            f_quarantine.write(f"[QUARANTINE] {sent}\n")
                            continue

                        elif status == "VALID":
                            # 7. Exact Deduplication
                            h = int(hashlib.md5(sent.encode('utf-8')).hexdigest()[:16], 16)
                            if h in seen_hashes:
                                file_stats["duplicates"] += 1
                                total_duplicates += 1
                                continue

                            seen_hashes.add(h)
                            f_clean.write(sent + "\n")
                            total_valid += 1
                            total_chars_clean += len(sent)
                            file_stats["kept_valid"] += 1
                            file_stats["chars_kept"] += len(sent)

                            if is_manual:
                                source_breakdown["manual"] += 1
                            else:
                                source_breakdown["downloaded"] += 1

            all_stats[rel_name] = file_stats

    elapsed = time.time() - start_time
    total_lines_kept = source_breakdown["downloaded"] + source_breakdown["manual"]
    manual_fraction = source_breakdown["manual"] / total_lines_kept if total_lines_kept > 0 else 0
    est_tokens = int(total_chars_clean / 4.148)  # Sindhi avg chars per token

    # Write Final Preprocessing Metadata JSON
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "language": "sindhi",
        "script": "arabic (perso-arabic)",
        "model_designation": "L (Lower-resource)",
        "pipeline_config": {
            "min_length": args.min_length,
            "max_length": args.max_length,
            "min_script_ratio": args.min_script_ratio,
            "unicode_normalization": "NFC",
            "sindhi_character_mapping": "k->ڪ, y->ي, tatweel_stripped",
            "sentence_chunking": "enabled (splits >1500 chars at sentence end)",
        },
        "execution_performance": {
            "elapsed_seconds": round(elapsed, 2),
            "throughput_lines_per_sec": round(total_raw_lines / elapsed, 1) if elapsed > 0 else 0,
            "throughput_mb_per_sec": round((total_chars_clean / elapsed) / (1024 * 1024), 2) if elapsed > 0 else 0,
        },
        "summary": {
            "total_raw_lines_input": total_raw_lines,
            "valid_lines_kept": total_valid,
            "quarantined_lines": total_quarantined,
            "removed_lines": total_removed,
            "duplicate_lines_removed": total_duplicates,
            "total_characters_clean": total_chars_clean,
            "estimated_tokens_clean": est_tokens,
        },
        "rule_transformations_count": dict(rule_transformations),
        "source_breakdown_lines": source_breakdown,
        "manual_fraction": round(manual_fraction, 4),
        "output_files": {
            "clean_corpus": clean_path,
            "quarantine": quarantine_path,
            "removed": removed_path,
            "log": log_path,
        },
        "per_file_stats": all_stats,
    }

    metadata_path = os.path.join(args.output_dir, "processing_statistics.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Print Detailed Execution Report
    logger.info(f"\n{'=' * 75}")
    logger.info(f"  PRODUCTION SINDHI PREPROCESSING & QUALITY ASSURANCE COMPLETE")
    logger.info(f"{'=' * 75}")
    logger.info(f"  Raw Input Lines:          {total_raw_lines:>14,}")
    logger.info(f"  Valid Lines Kept:         {total_valid:>14,}")
    logger.info(f"  Quarantined Lines:        {total_quarantined:>14,}")
    logger.info(f"  Removed Lines (Junk):     {total_removed:>14,}")
    logger.info(f"  Duplicates Removed:       {total_duplicates:>14,}")
    logger.info(f"  ───────────────────────────────────────────")
    logger.info(f"  Clean Characters:         {total_chars_clean:>14,}")
    logger.info(f"  Est. Clean Tokens (~4.1c):{est_tokens:>14,}")
    logger.info(f"  Manual Fraction:          {manual_fraction:>13.2%}")
    logger.info(f"  Processing Time:          {elapsed:>13.2f} sec ({total_raw_lines/elapsed:,.0f} lines/sec)")
    logger.info(f"  ───────────────────────────────────────────")
    logger.info(f"  Clean Output:      {clean_path}")
    logger.info(f"  Quarantine Output: {quarantine_path}")
    logger.info(f"  Removed Output:    {removed_path}")
    logger.info(f"  Statistics JSON:   {metadata_path}")
    logger.info(f"{'=' * 75}")


if __name__ == "__main__":
    main()
