"""
Sindhi (Model L) — Corpus Statistics
=======================================
Computes and reports detailed statistics about the Sindhi corpus,
including document counts, character/word/token estimates, source breakdown,
script purity, length distributions, and sample texts.

Usage:
    python stats.py [--processed_dir DIR] [--final_dir DIR] [--raw_dir DIR]
                    [--output_dir DIR]

Example:
    python stats.py --processed_dir sindhi/data/processed \\
                    --final_dir sindhi/data/final \\
                    --raw_dir sindhi/data/raw \\
                    --output_dir sindhi/data/stats
"""

import os
import sys
import json
import argparse
import logging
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
# Statistics functions
# ---------------------------------------------------------------------------

def count_file_stats(filepath: str) -> dict:
    """
    Compute detailed statistics for a single text file (one document per line).

    Args:
        filepath: Path to the text file.

    Returns:
        Dictionary with line count, character count, word count,
        and length distribution statistics.
    """
    line_count = 0
    char_count = 0
    word_count = 0
    line_lengths = []

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in tqdm(f, desc=f"Stats: {os.path.basename(filepath)[:25]}", leave=False):
            line = line.strip()
            if line:
                line_count += 1
                char_count += len(line)
                words = line.split()
                word_count += len(words)
                line_lengths.append(len(line))

    avg_length = sum(line_lengths) / len(line_lengths) if line_lengths else 0
    sorted_lengths = sorted(line_lengths)
    median_length = sorted_lengths[len(sorted_lengths) // 2] if sorted_lengths else 0

    # Compute percentiles
    p10 = sorted_lengths[int(len(sorted_lengths) * 0.10)] if len(sorted_lengths) > 10 else 0
    p25 = sorted_lengths[int(len(sorted_lengths) * 0.25)] if len(sorted_lengths) > 4 else 0
    p75 = sorted_lengths[int(len(sorted_lengths) * 0.75)] if len(sorted_lengths) > 4 else 0
    p90 = sorted_lengths[int(len(sorted_lengths) * 0.90)] if len(sorted_lengths) > 10 else 0
    p99 = sorted_lengths[int(len(sorted_lengths) * 0.99)] if len(sorted_lengths) > 100 else 0

    return {
        "file": filepath,
        "documents": line_count,
        "characters": char_count,
        "words": word_count,
        "avg_doc_length_chars": round(avg_length, 1),
        "median_doc_length_chars": median_length,
        "min_doc_length_chars": min(line_lengths) if line_lengths else 0,
        "max_doc_length_chars": max(line_lengths) if line_lengths else 0,
        "percentiles": {
            "p10": p10, "p25": p25, "p50": median_length,
            "p75": p75, "p90": p90, "p99": p99,
        },
        "size_mb": round(os.path.getsize(filepath) / (1024 * 1024), 2),
    }


def script_purity_check(filepath: str, sample_size: int = 50000) -> dict:
    """
    Check script purity by sampling lines and computing the average
    Arabic-script character ratio.

    Args:
        filepath: Path to the text file.
        sample_size: Number of lines to sample.

    Returns:
        Dictionary with script purity statistics.
    """
    ratios = []
    arabic_total = 0
    alpha_total = 0

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= sample_size:
                break
            line = line.strip()
            if not line:
                continue

            arabic = sum(
                1 for c in line
                if ('\u0600' <= c <= '\u06FF')
                or ('\u0750' <= c <= '\u077F')
                or ('\u08A0' <= c <= '\u08FF')
                or ('\uFB50' <= c <= '\uFDFF')
                or ('\uFE70' <= c <= '\uFEFF')
            )
            alpha = sum(1 for c in line if c.isalpha())
            arabic_total += arabic
            alpha_total += alpha

            if alpha > 0:
                ratios.append(arabic / alpha)

    avg_ratio = sum(ratios) / len(ratios) if ratios else 0
    overall_ratio = arabic_total / alpha_total if alpha_total > 0 else 0

    return {
        "sampled_lines": len(ratios),
        "avg_arabic_script_ratio": round(avg_ratio, 4),
        "overall_arabic_script_ratio": round(overall_ratio, 4),
        "lines_above_95pct": sum(1 for r in ratios if r > 0.95),
        "lines_above_90pct": sum(1 for r in ratios if r > 0.90),
        "lines_above_80pct": sum(1 for r in ratios if r > 0.80),
        "lines_above_70pct": sum(1 for r in ratios if r > 0.70),
    }


def get_sample_texts(filepath: str, num_samples: int = 15) -> list:
    """
    Extract sample text snippets from the corpus for quality inspection.

    Args:
        filepath: Path to the text file.
        num_samples: Number of samples to extract.

    Returns:
        List of sample text strings (truncated to 200 chars).
    """
    samples = []
    import random
    random.seed(42)

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        total = sum(1 for _ in f)

    if total == 0:
        return []

    indices = sorted(random.sample(range(total), min(num_samples, total)))

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        idx_ptr = 0
        for i, line in enumerate(f):
            if idx_ptr >= len(indices):
                break
            if i == indices[idx_ptr]:
                line = line.strip()
                if line:
                    samples.append(line[:200] + ("..." if len(line) > 200 else ""))
                idx_ptr += 1

    return samples


def estimate_token_count(char_count: int, avg_chars_per_token: float = 4.148) -> int:
    """
    Estimate token count from character count using Sindhi tokenizer average.

    Args:
        char_count: Total character count.
        avg_chars_per_token: Average characters per SentencePiece token.

    Returns:
        Estimated token count.
    """
    return int(char_count / avg_chars_per_token)


def compute_raw_stats(raw_dir: str) -> dict:
    """
    Compute statistics for the raw data directory, broken down by manual vs downloaded.

    Args:
        raw_dir: Path to the raw data directory.

    Returns:
        Dictionary with raw data statistics.
    """
    raw_stats = {"manual": {}, "downloaded": {}}
    raw_path = Path(raw_dir)

    for subdir in ["manual", "downloaded"]:
        subdir_path = raw_path / subdir
        if not subdir_path.exists():
            continue

        total_files = 0
        total_size = 0
        files_info = []

        for txt_file in sorted(subdir_path.glob("*.txt")):
            size = txt_file.stat().st_size
            total_files += 1
            total_size += size
            files_info.append({
                "name": txt_file.name,
                "size_mb": round(size / (1024 * 1024), 2),
            })

        raw_stats[subdir] = {
            "total_files": total_files,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "total_size_gb": round(total_size / (1024 * 1024 * 1024), 3),
            "files": files_info,
        }

    return raw_stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """
    Main entry point. Computes corpus statistics for the Sindhi dataset
    and generates a comprehensive JSON report and human-readable summary.
    """
    parser = argparse.ArgumentParser(
        description="Compute corpus statistics for Sindhi (Model L)"
    )
    parser.add_argument("--processed_dir", type=str, default="sindhi/data/processed",
                        help="Directory with processed corpus")
    parser.add_argument("--final_dir", type=str, default="sindhi/data/final",
                        help="Directory with train/val/test splits")
    parser.add_argument("--raw_dir", type=str, default="sindhi/data/raw",
                        help="Directory with raw data")
    parser.add_argument("--output_dir", type=str, default="sindhi/data/stats",
                        help="Directory to save statistics")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    report = {
        "timestamp": datetime.now().isoformat(),
        "language": "sindhi",
        "script": "arabic (perso-arabic)",
        "model_designation": "L (Lower-resource)",
    }

    # --- Raw data stats ---
    logger.info("Computing raw data statistics...")
    report["raw_data"] = compute_raw_stats(args.raw_dir)

    # --- Full corpus stats ---
    corpus_path = os.path.join(args.processed_dir, "corpus_cleaned.txt")
    if os.path.exists(corpus_path):
        logger.info("Computing cleaned corpus statistics...")
        corpus_stats = count_file_stats(corpus_path)
        corpus_stats["estimated_tokens"] = estimate_token_count(corpus_stats["characters"])
        report["cleaned_corpus"] = corpus_stats

        logger.info("Checking script purity...")
        report["script_purity"] = script_purity_check(corpus_path)

        logger.info("Extracting sample texts...")
        report["sample_texts"] = get_sample_texts(corpus_path, num_samples=15)
    else:
        logger.warning(f"Corpus file not found: {corpus_path}")
        logger.warning("Run preprocess.py first to generate the cleaned corpus.")

    # --- Per-split stats ---
    split_stats = {}
    for split_name in ["train", "val", "test"]:
        split_path = os.path.join(args.final_dir, f"{split_name}.txt")
        if os.path.exists(split_path):
            logger.info(f"Computing {split_name} split statistics...")
            stats = count_file_stats(split_path)
            stats["estimated_tokens"] = estimate_token_count(stats["characters"])
            split_stats[split_name] = stats
        else:
            logger.warning(f"Split file not found: {split_path}")
    report["splits"] = split_stats

    # --- Load preprocessing metadata ---
    preproc_meta_path = os.path.join(args.processed_dir, "preprocessing_metadata.json")
    if os.path.exists(preproc_meta_path):
        with open(preproc_meta_path, "r", encoding="utf-8") as f:
            preproc_meta = json.load(f)
        report["source_breakdown"] = preproc_meta.get("source_breakdown", {})
        report["manual_fraction"] = preproc_meta.get("manual_fraction", "N/A")
        report["preprocessing_summary"] = preproc_meta.get("summary", {})
        report["cleaning_stages"] = preproc_meta.get("preprocessing_config", {}).get("cleaning_stages", [])
    else:
        logger.warning("Preprocessing metadata not found.")

    # --- Save JSON report ---
    report_path = os.path.join(args.output_dir, "corpus_statistics.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"JSON report saved to {report_path}")

    # --- Print summary ---
    logger.info(f"\n{'=' * 70}")
    logger.info(f"  CORPUS STATISTICS — Sindhi (Model L)")
    logger.info(f"{'=' * 70}")

    if "raw_data" in report:
        rd = report["raw_data"]
        manual_size = rd.get("manual", {}).get("total_size_gb", 0)
        downloaded_size = rd.get("downloaded", {}).get("total_size_gb", 0)
        manual_files = rd.get("manual", {}).get("total_files", 0)
        downloaded_files = rd.get("downloaded", {}).get("total_files", 0)
        logger.info(f"\n  Raw Data:")
        logger.info(f"    Manual:     {manual_files} files, {manual_size:.3f} GB")
        logger.info(f"    Downloaded: {downloaded_files} files, {downloaded_size:.3f} GB")

    if "cleaned_corpus" in report:
        cc = report["cleaned_corpus"]
        logger.info(f"\n  Cleaned Corpus:")
        logger.info(f"    Documents:         {cc['documents']:>14,}")
        logger.info(f"    Characters:        {cc['characters']:>14,}")
        logger.info(f"    Words:             {cc['words']:>14,}")
        logger.info(f"    Est. Tokens:       {cc['estimated_tokens']:>14,}")
        logger.info(f"    Avg doc length:    {cc['avg_doc_length_chars']:>14} chars")
        logger.info(f"    File size:         {cc['size_mb']:>14} MB")

    if "script_purity" in report:
        sp = report["script_purity"]
        logger.info(f"\n  Script Purity (sampled {sp['sampled_lines']:,} lines):")
        logger.info(f"    Avg Arabic-script ratio:  {sp['avg_arabic_script_ratio']:.2%}")
        logger.info(f"    Overall ratio:            {sp['overall_arabic_script_ratio']:.2%}")
        logger.info(f"    Lines >95% Arabic-script: {sp['lines_above_95pct']:,}")
        logger.info(f"    Lines >90% Arabic-script: {sp['lines_above_90pct']:,}")
        logger.info(f"    Lines >70% Arabic-script: {sp['lines_above_70pct']:,}")

    if "manual_fraction" in report:
        mf = report.get("manual_fraction", 0)
        logger.info(f"\n  Manual fraction: {mf}")
        if isinstance(mf, (int, float)) and mf < 0.20:
            logger.warning("  ⚠ Manual fraction is below 20%!")
        elif isinstance(mf, (int, float)):
            logger.info("  ✓ Manual fraction meets ≥20% requirement")

    if split_stats:
        logger.info(f"\n  Per-split statistics:")
        for split, stats in split_stats.items():
            logger.info(
                f"    {split:5s}: {stats['documents']:>12,} docs, "
                f"{stats['estimated_tokens']:>14,} est. tokens"
            )

    if "sample_texts" in report:
        logger.info(f"\n  Sample texts (random):")
        for i, sample in enumerate(report["sample_texts"][:5]):
            logger.info(f"    [{i+1}] {sample[:100]}...")

    logger.info(f"\n{'=' * 70}")


if __name__ == "__main__":
    main()
