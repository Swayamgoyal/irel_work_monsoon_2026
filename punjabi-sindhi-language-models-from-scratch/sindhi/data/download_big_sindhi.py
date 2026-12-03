"""
Sindhi (Model L) — Big Dataset Downloader (Resumable + Timeout handling)
========================================================================
Downloads additional high-quality, large-scale Sindhi datasets from HuggingFace
to boost the Sindhi raw corpus by 1.64+ GB (~400M+ tokens).
Uses `requests` streaming with HTTP Range resume and automatic retries.

Sources:
  1. arnizamani/Sindhi-texts-big-dataset -> fineweb2/fineweb2_snd.jsonl (~1.24 GB)
  2. arnizamani/Sindhi-texts-big-dataset -> CC100-Sindhi/sd.txt (~400 MB)

Usage:
    python sindhi/data/download_big_sindhi.py
"""

import os
import sys
import json
import logging
import time
import requests
from datetime import datetime

# ---------------------------------------------------------------------------
# Setup logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

URL_FINEWEB = "https://huggingface.co/datasets/arnizamani/Sindhi-texts-big-dataset/resolve/main/fineweb2/fineweb2_snd.jsonl"
URL_CC100 = "https://huggingface.co/datasets/arnizamani/Sindhi-texts-big-dataset/resolve/main/CC100-Sindhi/sd.txt"

OUTPUT_DIR = "sindhi/data/raw/downloaded"


def download_file_resumable(url: str, output_path: str, description: str, max_retries: int = 20):
    """Download a file with HTTP Range resume support, 30s timeout, and auto-retry."""
    logger.info(f"Downloading {description} from {url}...")
    
    for attempt in range(1, max_retries + 1):
        downloaded = 0
        mode = "wb"
        if os.path.exists(output_path):
            downloaded = os.path.getsize(output_path)
            mode = "ab"

        headers = {"User-Agent": "Mozilla/5.0"}
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"

        try:
            with requests.get(url, headers=headers, stream=True, timeout=30) as r:
                if r.status_code == 416:
                    # Requested range not satisfiable -> file complete
                    logger.info(f"{description} already fully downloaded ({downloaded / (1024*1024):.1f} MB).")
                    return
                r.raise_for_status()
                
                content_range = r.headers.get("Content-Range")
                if content_range:
                    total_size = int(content_range.split("/")[-1])
                else:
                    total_size = int(r.headers.get("Content-Length", 0)) + downloaded

                if downloaded >= total_size and total_size > 0:
                    logger.info(f"{description} already fully downloaded ({downloaded / (1024*1024):.1f} MB).")
                    return

                with open(output_path, mode) as out_file:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
                        if chunk:
                            out_file.write(chunk)
                            downloaded += len(chunk)
                            if total_size > 0:
                                percent = (downloaded / total_size) * 100
                                print(f"\rDownloading {description}: {downloaded / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB ({percent:.1f}%)", end="")
                            else:
                                print(f"\rDownloading {description}: {downloaded / (1024*1024):.1f} MB", end="")
                    print()
                logger.info(f"Finished downloading {description} -> {output_path}")
                return

        except Exception as e:
            logger.warning(f"\nDownload attempt {attempt}/{max_retries} interrupted: {e}. Retrying in 3 seconds...")
            time.sleep(3)

    logger.error(f"Failed to download {description} after {max_retries} attempts.")


def process_fineweb_jsonl(jsonl_path: str, output_txt_path: str):
    """Extract clean text lines from fineweb jsonl."""
    logger.info(f"Extracting text from {jsonl_path}...")
    doc_count = 0
    char_count = 0
    with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as fin, \
         open(output_txt_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                text = data.get("text", "").strip()
                if text:
                    fout.write(text.replace("\n", " ") + "\n")
                    doc_count += 1
                    char_count += len(text)
            except Exception:
                continue
    logger.info(f"Extracted {doc_count:,} documents ({char_count:,} chars) -> {output_txt_path}")
    if os.path.exists(jsonl_path):
        os.remove(jsonl_path)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Download CC100 Sindhi
    cc100_out = os.path.join(OUTPUT_DIR, "sindhi_cc100.txt")
    if not os.path.exists(cc100_out):
        download_file_resumable(URL_CC100, cc100_out, "CC100-Sindhi (~400 MB)")
    else:
        logger.info(f"CC100 file already exists at {cc100_out}")
        
    # 2. Download FineWeb-2 Sindhi
    fineweb_out = os.path.join(OUTPUT_DIR, "sindhi_fineweb2.txt")
    fineweb_jsonl = os.path.join(OUTPUT_DIR, "fineweb2_snd.jsonl")
    if not os.path.exists(fineweb_out):
        download_file_resumable(URL_FINEWEB, fineweb_jsonl, "FineWeb2-Sindhi (~1.24 GB)")
        process_fineweb_jsonl(fineweb_jsonl, fineweb_out)
    else:
        logger.info(f"FineWeb2 file already exists at {fineweb_out}")

    logger.info("\nDownload complete! New Sindhi raw files added to sindhi/data/raw/downloaded/")


if __name__ == "__main__":
    main()
